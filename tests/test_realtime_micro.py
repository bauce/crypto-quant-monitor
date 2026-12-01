"""Tests for the BTC/ETH realtime microstructure feed, triple-barrier labeling,
persistence, and the dashboard signal-ledger wiring."""

from __future__ import annotations

import time

import pandas as pd

from quant.realtime.labeling import atr_1m, label_triple_barrier
from quant.realtime.micro_feed import MicroStructureFeed
from quant.web.database import Database

# ------------------------------------------------------------------ micro feed


def _feed() -> MicroStructureFeed:
    return MicroStructureFeed(["BTC/USDT", "ETH/USDT"])


def test_aggtrade_cvd_and_big_flow() -> None:
    f = _feed()
    assert f.ingest_message(
        {"stream": "btcusdt@aggTrade",
         "data": {"e": "aggTrade", "s": "BTCUSDT", "p": "100", "q": "2", "m": False}}
    )
    assert f.ingest_message(
        {"stream": "btcusdt@aggTrade",
         "data": {"e": "aggTrade", "s": "BTCUSDT", "p": "100", "q": "1", "m": True}}
    )
    snap = f.snapshot()["BTC/USDT"]
    # buy 200, sell 100 -> net +100
    assert snap.cvd_usd_60s == 100.0
    assert snap.trade_count_60s == 2
    assert snap.price == 100.0


def test_bookticker_spread_and_microprice() -> None:
    f = _feed()
    assert f.ingest_message(
        {"stream": "btcusdt@bookTicker",
         "data": {"e": "bookTicker", "s": "BTCUSDT",
                  "b": "100.0", "B": "3", "a": "100.2", "A": "1"}}
    )
    s = f.snapshot()["BTC/USDT"]
    assert s.spread_bps > 0.0
    # bid heavier than ask -> microprice pulled above mid -> positive deviation
    assert s.microprice_dev_bps > 0.0


def test_depth_ofi_and_imbalance() -> None:
    f = _feed()
    f.ingest_message(
        {"stream": "btcusdt@depth20@100ms",
         "data": {"s": "BTCUSDT", "b": [["100", "5"]], "a": [["101", "2"]]}}
    )
    f.ingest_message(
        {"stream": "btcusdt@depth20@100ms",
         "data": {"s": "BTCUSDT", "b": [["100", "8"]], "a": [["101", "2"]]}}
    )
    s = f.snapshot()["BTC/USDT"]
    assert s.queue_imbalance > 0.5  # bid size dominates
    assert s.depth_imbalance > 0.0


def test_forceorder_liquidation_flow() -> None:
    f = _feed()
    assert f.ingest_message(
        {"stream": "btcusdt@forceOrder",
         "data": {"e": "forceOrder", "E": 1,
                  "o": {"s": "BTCUSDT", "S": "SELL", "ap": "100", "q": "3"}}}
    )
    s = f.snapshot()["BTC/USDT"]
    assert s.liq_sell_usd_300s == 300.0
    assert s.liq_buy_usd_300s == 0.0


def test_kline_close_fires_callback_and_ema() -> None:
    closed: list[tuple[str, dict]] = []
    f = MicroStructureFeed(["BTC/USDT"], on_bar_close=lambda s, b: closed.append((s, b)))
    base = int(time.time() * 1000) // 60_000 * 60_000
    for i in range(30):
        px = 100.0 + i
        f.ingest_message(
            {"stream": "btcusdt@kline_1m",
             "data": {"e": "kline", "s": "BTCUSDT",
                      "k": {"t": base + i * 60_000, "o": px, "h": px + 1,
                            "l": px - 1, "c": px, "v": "10", "q": "1000",
                            "V": "6", "Q": "600", "x": True}}}
        )
    assert len(closed) == 30
    assert closed[0][0] == "BTC/USDT"
    assert "cvd_usd" in closed[-1][1]  # enriched on close
    s = f.snapshot()["BTC/USDT"]
    assert s.bars_closed == 30
    assert s.ema_trend_1m == 1  # rising closes -> fast above slow
    assert f.last_closed_bar("BTC/USDT")["close"] == 129.0


# -------------------------------------------------------------------- labeling


def _bars(closes: list[float], highs: list[float] | None = None,
          lows: list[float] | None = None) -> pd.DataFrame:
    n = len(closes)
    highs = highs or [c + 0.1 for c in closes]
    lows = lows or [c - 0.1 for c in closes]
    idx = [i * 60_000 for i in range(n)]
    return pd.DataFrame(
        {"high": highs, "low": lows, "close": closes}, index=pd.Index(idx, name="ts_ms")
    )


def test_label_up_barrier() -> None:
    closes = [100.0] * 20
    highs = [100.1] * 20
    highs[3] = 105.0  # touches +1.5 barrier at offset 3
    df = _bars(closes, highs=highs)
    lbl = label_triple_barrier(df, 0, atr=1.0, k_atr=1.5, horizon_min=15)
    assert lbl is not None and lbl.label == 1 and lbl.touched == "up"
    assert lbl.exit_offset_min == 3


def test_label_down_barrier() -> None:
    closes = [100.0] * 20
    lows = [99.9] * 20
    lows[2] = 95.0
    df = _bars(closes, lows=lows)
    lbl = label_triple_barrier(df, 0, atr=1.0, k_atr=1.5, horizon_min=15)
    assert lbl is not None and lbl.label == -1 and lbl.touched == "down"


def test_label_same_bar_ambiguous_is_zero() -> None:
    closes = [100.0] * 20
    highs = [100.1] * 20
    lows = [99.9] * 20
    highs[4] = 105.0
    lows[4] = 95.0
    df = _bars(closes, highs=highs, lows=lows)
    lbl = label_triple_barrier(df, 0, atr=1.0, k_atr=1.5, horizon_min=15)
    assert lbl is not None and lbl.label == 0 and lbl.touched == "both_same_bar"


def test_label_vertical_timeout() -> None:
    closes = [100.0] + [100.5] * 19  # drifts up, never hits barrier
    df = _bars(closes)
    lbl = label_triple_barrier(df, 0, atr=10.0, k_atr=1.5, horizon_min=15)
    assert lbl is not None and lbl.touched == "vertical" and lbl.label == 1
    assert lbl.exit_offset_min == 15


def test_label_insufficient_future_returns_none() -> None:
    df = _bars([100.0] * 5)
    lbl = label_triple_barrier(df, 0, atr=10.0, k_atr=1.5, horizon_min=15)
    assert lbl is None


def test_atr_positive() -> None:
    df = _bars([100.0 + i for i in range(40)])
    assert atr_1m(df, 14) > 0.0


# -------------------------------------------------------------------- database


def test_micro_bars_and_ledger_roundtrip() -> None:
    db = Database("sqlite://")
    bar = {
        "symbol": "BTC/USDT", "ts_ms": 60_000, "open": 100, "high": 101, "low": 99,
        "close": 100.5, "volume": 10, "quote_volume": 1000, "taker_buy_base": 6,
        "taker_buy_quote": 600, "cvd_usd": 120, "big_buy_usd": 50, "big_sell_usd": 10,
        "ofi": 3.5, "liq_buy_usd": 0, "liq_sell_usd": 200,
    }
    assert db.upsert_micro_bars([bar]) == 1
    # idempotent upsert
    bar["close"] = 100.75
    db.upsert_micro_bars([bar])
    rows = db.get_micro_bars("BTC/USDT")
    assert len(rows) == 1 and rows[0]["close"] == 100.75

    db.record_signal(
        ts_ms=60_000, symbol="BTC/USDT", source="micro-snapshot", direction=1,
        score=None, features={"a": 1}, atr=1.2, k_atr=1.5, horizon_min=15,
    )
    unl = db.get_unlabeled_signals(int(time.time() * 1000))
    assert len(unl) == 1 and unl[0]["direction"] == 1
    db.update_signal_labels(unl[0]["id"], {"label": 1, "label_touched": "up",
                                           "ret_15m": 0.01})
    assert db.get_unlabeled_signals(int(time.time() * 1000)) == []
    led = db.get_signal_ledger(labeled_only=True)
    assert len(led) == 1 and led[0]["features"] == {"a": 1} and led[0]["label"] == 1


# --------------------------------------------------------- state ledger labeler


def _demo_state():
    from quant.web.state import DashboardState

    return DashboardState(
        seed=1,
        enable_public_market_fetch=False,
        database_url="sqlite://",
        auto_load_saved=False,
        enable_background_worker=False,
    )


def test_state_labeling_job_end_to_end() -> None:
    st = _demo_state()
    base = int(time.time() * 1000) // 60_000 * 60_000 - 3 * 3600_000  # 3h ago, minute-aligned
    closes = [100.0 + i * 0.5 for i in range(90)]
    bars = []
    for i, c in enumerate(closes):
        bars.append({
            "symbol": "BTC/USDT", "ts_ms": base + i * 60_000, "open": c,
            "high": c + 0.2, "low": c - 0.2, "close": c, "volume": 10,
            "quote_volume": 1000, "taker_buy_base": 6, "taker_buy_quote": 600,
            "cvd_usd": 0, "big_buy_usd": 0, "big_sell_usd": 0, "ofi": 0,
            "liq_buy_usd": 0, "liq_sell_usd": 0,
        })
    st._db.upsert_micro_bars(bars)
    entry_ts = base + 20 * 60_000
    st._db.record_signal(
        ts_ms=entry_ts, symbol="BTC/USDT", source="micro-snapshot", direction=1,
        score=None, features={}, atr=1.0, k_atr=1.5, horizon_min=15,
    )
    st._label_signal_ledger()
    rows = st._db.get_signal_ledger(labeled_only=True)
    assert len(rows) == 1
    assert rows[0]["label"] in (-1, 0, 1)
    assert rows[0]["label_touched"] is not None


def test_enriched_bar_old_trades_do_not_zero_cvd() -> None:
    """A trade older than the 60s window must not zero the bar's CVD aggregate.

    Regression: forward iteration with `break` stopped at the first (oldest)
    trade, so any stale trade at the deque head zeroed the whole bar."""
    closed: list[dict] = []
    f = MicroStructureFeed(["BTC/USDT"], on_bar_close=lambda s, b: closed.append(b))
    f.ingest_message(
        {"stream": "btcusdt@aggTrade",
         "data": {"e": "aggTrade", "s": "BTCUSDT", "p": "100", "q": "2", "m": False}}
    )
    with f._lock:
        st = f._states["BTC/USDT"]
        t, b, s = st.trades[0]
        st.trades[0] = (time.monotonic() - 120.0, b, s)  # pretend it's 2 min old
    f.ingest_message(
        {"stream": "btcusdt@aggTrade",
         "data": {"e": "aggTrade", "s": "BTCUSDT", "p": "100", "q": "1", "m": True}}
    )
    base = int(time.time() * 1000) // 60_000 * 60_000
    f.ingest_message(
        {"stream": "btcusdt@kline_1m",
         "data": {"e": "kline", "s": "BTCUSDT",
                  "k": {"t": base, "o": 100, "h": 101, "l": 99, "c": 100,
                        "v": "10", "q": "1000", "V": "6", "Q": "600", "x": True}}}
    )
    assert closed, "bar close callback must fire"
    # Only the fresh sell (100) counts; the stale buy (200) is out of window.
    assert closed[0]["cvd_usd"] == -100.0


# -------------------------------------------------------------- REST fallback


def test_agg_trade_dedup_across_channels() -> None:
    f = _feed()
    msg = {"stream": "btcusdt@aggTrade",
           "data": {"e": "aggTrade", "s": "BTCUSDT", "p": "100", "q": "1", "m": False, "a": 42}}
    assert f.ingest_message(msg)
    assert f.ingest_message(msg)  # same aggTrade id again (e.g. via REST)
    snap = f.snapshot()["BTC/USDT"]
    assert snap.trade_count_60s == 1  # counted once, not twice
    assert snap.cvd_usd_60s == 100.0


def test_closed_bar_dedup_across_channels() -> None:
    closed: list[dict] = []
    f = MicroStructureFeed(["BTC/USDT"], on_bar_close=lambda s, b: closed.append(b))
    base = int(time.time() * 1000) // 60_000 * 60_000
    msg = {"stream": "btcusdt@kline_1m",
           "data": {"e": "kline", "s": "BTCUSDT",
                    "k": {"t": base, "o": 100, "h": 101, "l": 99, "c": 100,
                          "v": "10", "q": "1000", "V": "6", "Q": "600", "x": True}}}
    assert f.ingest_message(msg)
    assert f.ingest_message(msg)  # same closed bar again
    assert len(closed) == 1
    assert f.snapshot()["BTC/USDT"].bars_closed == 1


class _FakeRestExchange:
    def fapiPublicGetAggTrades(self, params):  # noqa: N802 - ccxt naming
        return [
            {"a": 11, "p": "100", "q": "2", "m": False},
            {"a": 12, "p": "100", "q": "1", "m": True},
        ]

    def fapiPublicGetKlines(self, params):  # noqa: N802 - ccxt naming
        old = int(time.time() * 1000) // 60_000 * 60_000 - 120_000  # closed 2 min ago
        cur = int(time.time() * 1000) // 60_000 * 60_000
        return [
            [old, "100", "101", "99", "100.5", "10", 0, "1000", 0, "6", "600", 0],
            [cur, "100.5", "101", "100", "100.2", "5", 0, "500", 0, "3", "300", 0],
        ]


def test_rest_poll_ingests_trades_and_closed_klines() -> None:
    closed: list[dict] = []
    f = MicroStructureFeed(["BTC/USDT"], on_bar_close=lambda s, b: closed.append(b))
    ex = _FakeRestExchange()
    f._poll_rest_trades(ex, "BTC/USDT", "BTCUSDT")
    f._poll_rest_klines(ex, "BTC/USDT", "BTCUSDT")

    snap = f.snapshot()["BTC/USDT"]
    # buy 200, sell 100 -> net +100
    assert snap.cvd_usd_60s == 100.0
    assert snap.trade_count_60s == 2
    # only the already-closed bar is ingested; the forming bar is skipped
    assert len(closed) == 1
    assert closed[0]["quote_volume"] == 1000.0
    assert closed[0]["taker_buy_quote"] == 600.0

    # Second poll with the same data must not double-count (ids / ts dedup).
    f._poll_rest_trades(ex, "BTC/USDT", "BTCUSDT")
    f._poll_rest_klines(ex, "BTC/USDT", "BTCUSDT")
    assert f.snapshot()["BTC/USDT"].trade_count_60s == 2
    assert len(closed) == 1
    health = f.stream_health()
    assert health["restTrades"]["count"] > 0
    assert health["restKlines"]["count"] > 0
