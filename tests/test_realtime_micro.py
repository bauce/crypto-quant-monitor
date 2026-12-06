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


def test_dynamic_whale_scoring_adapts_to_market_activity() -> None:
    from quant.realtime.whale_scoring import score_whale_signal

    common = dict(
        symbol="BTC/USDT",
        cvd_15m=2_000_000.0,
        tot_usd_15m=10_000_000.0,
        tbr=0.62,
        vol_ratio=2.3,
        oi_chg_pct=0.35,
        ret_15m_pct=0.40,
        c_now=100.0,
        vwap_3h=99.0,
        top_ls_delta=0.02,
        obi=0.15,
    )
    quiet = score_whale_signal(
        **common, med_vol_15m=10_000_000.0, hist_cvd_abs_std=500_000.0, use_dynamic_threshold=True
    )
    booming = score_whale_signal(
        **common,
        med_vol_15m=120_000_000.0,
        hist_cvd_abs_std=5_000_000.0,
        use_dynamic_threshold=True,
    )
    assert quiet.confidence >= 85
    assert quiet.confidence > booming.confidence
    assert booming.dyn_min_cvd > quiet.dyn_min_cvd


def test_whale_radar_driven_by_micro_feed_and_fixed_clock_ema() -> None:
    st = _demo_state()
    feed = MicroStructureFeed(["BTC/USDT", "ETH/USDT"], rest_fallback=False)
    st._micro_feed = feed

    base_ms = (int(time.time() * 1000) // 60_000) * 60_000 - 35 * 60_000
    for i in range(30):
        c = 100.0 + i * 0.25
        qv = 1_000_000.0 if i < 20 else 3_000_000.0
        tbq = qv * (0.52 if i < 20 else 0.72)
        feed.ingest_message(
            {
                "stream": "btcusdt@kline_1m",
                "data": {
                    "e": "kline",
                    "s": "BTCUSDT",
                    "k": {
                        "t": base_ms + i * 60_000,
                        "o": c - 0.1,
                        "h": c + 0.15,
                        "l": c - 0.15,
                        "c": c,
                        "v": str(qv / c),
                        "q": str(qv),
                        "V": str(tbq / c),
                        "Q": str(tbq),
                        "x": True,
                    },
                },
            }
        )
    feed.ingest_message(
        {
            "stream": "btcusdt@depth20@100ms",
            "data": {"s": "BTCUSDT", "b": [["107.0", "10.0"]], "a": [["107.1", "2.0"]]},
        }
    )
    st._whale_oi_cache["BTC/USDT"] = (0.35, 0.02, time.monotonic())

    sig = st._build_whale_signal_from_micro("BTC/USDT")
    assert sig is not None
    assert "[WS微结构实时 · 动态阈值]" in sig.detail
    assert sig.tone == "bull"
    assert sig.trend_dir == 1

    closes_map = st._collect_micro_closes_1m()
    assert "BTC/USDT" in closes_map
    assert len(closes_map["BTC/USDT"]) == 30

    prices = {sym: 100.0 for sym in st._prices}
    chgs = {sym: 0.0 for sym in st._prices}
    st._engine.on_market_tick(prices, chgs, micro_closes_1m=closes_map)
    ema_strat = next(s for s in st._engine.strategies if s.id == "ema-cross-btc")
    assert "[1m时钟轴]" in ema_strat.signal_summary


def test_get_calibration_returns_score_buckets_and_net_of_cost_ev() -> None:
    st = _demo_state()
    base = int(time.time() * 1000) // 60_000 * 60_000 - 4 * 3600_000
    rows = [
        (55.0, 1, -1, -0.0010),
        (68.0, 1, 1, 0.0012),
        (78.0, 1, 1, 0.0020),
        (88.0, 1, 1, 0.0030),
        (90.0, -1, -1, -0.0020),
    ]
    for idx, (sc, direction, lbl, r15) in enumerate(rows):
        ts = base + idx * 60_000
        st._db.record_signal(
            ts_ms=ts,
            symbol="BTC/USDT",
            source="whale-radar",
            direction=direction,
            score=sc,
            features={"confidence": sc},
            atr=1.0,
            k_atr=1.5,
            horizon_min=15,
        )
        unlabeled = st._db.get_unlabeled_signals(ts + 1, limit=10)
        sig_id = next(u["id"] for u in unlabeled if u["ts_ms"] == ts)
        st._db.update_signal_labels(
            sig_id,
            {
                "label": lbl,
                "label_touched": "up" if lbl > 0 else "down",
                "label_offset_min": 5,
                "ret_5m": r15 * 0.5,
                "ret_15m": r15,
                "ret_30m": r15 * 1.1,
                "ret_60m": r15 * 1.2,
            },
        )

    cal = st.get_calibration(taker_rt_bps=16.0, maker_rt_bps=6.0)
    assert cal["ok"] is True
    assert cal["total_labeled"] == 5
    by_band = {b["score_band"]: b for b in cal["score_buckets"]}  # type: ignore[index]
    assert set(by_band.keys()) == {"<60", "60-74", "75-84", "85+"}
    assert by_band["85+"]["hit_rate"] == 1.0
    assert by_band["85+"]["positive_ev_taker"] is True
    assert by_band["85+"]["net_ret_15m_taker"] < by_band["85+"]["avg_dir_ret_15m"]
    assert by_band["<60"]["positive_ev_taker"] is False
    assert by_band["85+"]["verdict"] == "INSUFFICIENT_DATA"


# --------------------------------------------------------- lightweight ws feeds


def test_micro_feed_default_lightweight_streams_and_heavy_toggle(monkeypatch) -> None:
    monkeypatch.delenv("QUANT_MICRO_HEAVY_STREAMS", raising=False)
    light = MicroStructureFeed(["BTC/USDT", "ETH/USDT"])
    assert light.url.startswith("wss://fstream.binance.com/market/stream?streams=")
    assert light.public_url is None
    for sym in ("btcusdt", "ethusdt"):
        assert f"{sym}@kline_1m" in light.url
        assert f"{sym}@forceOrder" in light.url
        assert f"{sym}@depth20@100ms" not in light.url
        assert f"{sym}@aggTrade" not in light.url
        assert f"{sym}@bookTicker" not in light.url

    heavy = MicroStructureFeed(["BTC/USDT", "ETH/USDT"], enable_heavy_streams=True)
    assert heavy.url.startswith("wss://fstream.binance.com/market/stream?streams=")
    assert heavy.public_url is not None
    assert heavy.public_url.startswith("wss://fstream.binance.com/public/stream?streams=")
    for sym in ("btcusdt", "ethusdt"):
        for suffix in ("aggTrade", "forceOrder", "kline_1m"):
            assert f"{sym}@{suffix}" in heavy.url
        for suffix in ("bookTicker", "depth20@100ms"):
            assert f"{sym}@{suffix}" not in heavy.url
            assert f"{sym}@{suffix}" in heavy.public_url

    monkeypatch.setenv("QUANT_MICRO_HEAVY_STREAMS", "1")
    env_heavy = MicroStructureFeed(["BTC/USDT"])
    assert "btcusdt@aggTrade" in env_heavy.url
    assert env_heavy.public_url is not None
    assert "btcusdt@depth20@100ms" in env_heavy.public_url
    assert "btcusdt@bookTicker" in env_heavy.public_url


def test_micro_feed_routed_wrapped_payloads() -> None:
    f = MicroStructureFeed(["BTC/USDT"], enable_heavy_streams=True)
    base_ms = int(time.time() * 1000) // 60_000 * 60_000
    # /market/stream wrapped payloads
    assert f.ingest_message(
        {
            "stream": "btcusdt@kline_1m",
            "data": {
                "e": "kline",
                "s": "BTCUSDT",
                "k": {
                    "t": base_ms,
                    "o": 100,
                    "h": 101,
                    "l": 99,
                    "c": 100.5,
                    "v": "2",
                    "q": "201",
                    "V": "1",
                    "Q": "100.5",
                    "x": False,
                },
            },
        }
    )
    assert f.ingest_message(
        {
            "stream": "btcusdt@forceOrder",
            "data": {
                "e": "forceOrder",
                "E": base_ms + 1000,
                "o": {"s": "BTCUSDT", "S": "SELL", "ap": "100.2", "q": "1.5"},
            },
        }
    )
    # /public/stream wrapped payload
    assert f.ingest_message(
        {
            "stream": "btcusdt@bookTicker",
            "data": {
                "e": "bookTicker",
                "s": "BTCUSDT",
                "b": "100.0",
                "a": "100.2",
                "B": "5.0",
                "A": "3.0",
            },
        }
    )
    health = f.stream_health()
    assert health["kline"]["count"] == 1
    assert health["forceOrder"]["count"] == 1
    assert health["bookTicker"]["count"] == 1
    snaps = f.snapshot(max_age_sec=10.0)
    assert "BTC/USDT" in snaps
    assert snaps["BTC/USDT"].liq_sell_usd_300s > 0
    assert snaps["BTC/USDT"].price == 100.1


def test_lightweight_kline_close_computes_cvd_from_taker_buy_quote() -> None:
    closed: list[dict] = []
    f = MicroStructureFeed(
        ["BTC/USDT"],
        on_bar_close=lambda s, b: closed.append(b),
        enable_heavy_streams=False,
    )
    base = int(time.time() * 1000) // 60_000 * 60_000
    assert f.ingest_message(
        {
            "stream": "btcusdt@kline_1m",
            "data": {
                "e": "kline",
                "s": "BTCUSDT",
                "k": {
                    "t": base,
                    "o": 100,
                    "h": 102,
                    "l": 99,
                    "c": 101,
                    "v": "10",
                    "q": "1000.0",
                    "V": "6.5",
                    "Q": "650.0",
                    "x": True,
                },
            },
        }
    )
    assert len(closed) == 1
    # 2 * taker_buy_quote (650) - quote_volume (1000) = 300.0
    assert closed[0]["cvd_usd"] == 300.0


def test_lightweight_watchdog_ignores_missing_aggtrade_when_kline_fresh() -> None:
    from unittest.mock import patch

    class _FastWaitEvent:
        def __init__(self) -> None:
            self._calls = 0

        def wait(self, timeout: float) -> bool:
            self._calls += 1
            return self._calls > 2

        def is_set(self) -> bool:
            return self._calls > 1

    f = MicroStructureFeed(["BTC/USDT"], rest_fallback=True, enable_heavy_streams=False)
    with f._lock:
        f._connected = True
    base = int(time.time() * 1000) // 60_000 * 60_000
    f.ingest_message(
        {
            "stream": "btcusdt@kline_1m",
            "data": {
                "e": "kline",
                "s": "BTCUSDT",
                "k": {
                    "t": base,
                    "o": 100,
                    "h": 101,
                    "l": 99,
                    "c": 100,
                    "v": "1",
                    "q": "100",
                    "V": "0.5",
                    "Q": "50",
                    "x": False,
                },
            },
        }
    )
    assert "aggTrade" not in f.stream_health()

    started_calls: list[bool] = []
    with patch.object(f, "_start_rest_polling", side_effect=lambda *a: started_calls.append(True)):
        f._rest_watchdog(_FastWaitEvent())  # type: ignore[arg-type]
    assert started_calls == []

    # When disconnected, watchdog still triggers REST polling.
    with f._lock:
        f._connected = False
    with patch.object(f, "_start_rest_polling", side_effect=lambda *a: started_calls.append(True)):
        f._rest_watchdog(_FastWaitEvent())  # type: ignore[arg-type]
    assert len(started_calls) == 1


def test_lightweight_rest_main_skips_trade_polling() -> None:
    import threading
    from unittest.mock import patch

    f = MicroStructureFeed(
        ["BTC/USDT"],
        rest_exchange=_FakeRestExchange(),
        enable_heavy_streams=False,
    )
    stop_ev = threading.Event()
    rest_stop = threading.Event()
    trade_calls: list[str] = []
    kline_calls: list[str] = []

    def _kline_and_stop(ex: object, sym: str, market: str) -> None:
        kline_calls.append(sym)
        rest_stop.set()

    with (
        patch.object(f, "_poll_rest_trades", side_effect=lambda *a: trade_calls.append(a[1])),
        patch.object(f, "_poll_rest_klines", side_effect=_kline_and_stop),
    ):
        f._rest_main(stop_ev, rest_stop)

    assert trade_calls == []
    assert kline_calls == ["BTC/USDT"]


def test_ws_feed_uses_3s_mark_price_stream() -> None:
    from quant.web.ws_feed import BinanceWebSocketFeed

    feed = BinanceWebSocketFeed(["BTC/USDT"])
    assert feed.url.startswith("wss://fstream.binance.com/market/stream?streams=")
    assert "btcusdt@markPrice" in feed._url
    assert "@markPrice@1s" not in feed._url
    assert "btcusdt@ticker" in feed._url


def test_dashboard_default_micro_symbols_five_majors_and_env_override(
    tmp_path, monkeypatch
) -> None:
    from quant.web.state import DEFAULT_MICRO_SYMBOLS, DashboardState, _parse_micro_symbols

    assert DEFAULT_MICRO_SYMBOLS == [
        "BTC/USDT",
        "ETH/USDT",
        "SOL/USDT",
        "BNB/USDT",
        "XRP/USDT",
    ]

    monkeypatch.delenv("QUANT_MICRO_SYMBOLS", raising=False)
    st = DashboardState(
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        enable_public_market_fetch=False,
        auto_load_saved=False,
        enable_ws_feed=False,
        enable_background_worker=False,
    )
    assert st._micro_symbols == DEFAULT_MICRO_SYMBOLS

    monkeypatch.setenv("QUANT_MICRO_SYMBOLS", "BTC/USDT, solusdt , ETH/USDT")
    assert _parse_micro_symbols() == ["BTC/USDT", "SOL/USDT", "ETH/USDT"]
