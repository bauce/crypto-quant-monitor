"""Targeted regression tests for P0/P1/P2 audit fixes in labeling, scoring,
micro_feed, futures_engine, and audit_whale_radar."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from quant.backtest.futures_engine import (
    FuturesBacktestConfig,
    FuturesSymbolConstraints,
    _constrained_weight,
    run_futures_portfolio_backtest,
)
from quant.realtime.labeling import _index_to_ms, label_triple_barrier
from quant.realtime.micro_feed import MicroStructureFeed
from quant.realtime.whale_scoring import score_band, score_whale_signal
from quant.web.database import Database


def _load_audit_module():
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import audit_whale_radar

    return audit_whale_radar


# ------------------------------------------------------------------ labeling.py


def test_p0_12_labeling_pandas3_datetime_index_ms_conversion() -> None:
    """P0 #12: pandas 3.1.1 unit='ms' creates datetime64[us, UTC]; must convert to ms."""
    base_ms = 1_700_000_040_000  # non-zero sub-minute offset is fine; exact ms matters
    ts_list = [base_ms + i * 60_000 for i in range(25)]
    idx = pd.to_datetime(ts_list, unit="ms", utc=True)
    closes = [100.0] * 25
    highs = [100.1] * 25
    highs[3] = 105.0
    df = pd.DataFrame(
        {"high": highs, "low": [99.9] * 25, "close": closes},
        index=idx,
    )

    ms = _index_to_ms(df)
    assert ms is not None
    assert ms[0] == base_ms
    assert ms[1] == base_ms + 60_000

    lbl = label_triple_barrier(df, base_ms, atr=1.0, k_atr=1.5, horizon_min=15)
    assert lbl is not None
    assert lbl.label == 1
    assert lbl.touched == "up"
    assert lbl.exit_offset_min == 3


def test_p1_31_labeling_horizon_bounded_by_ms_and_non_finite_guards() -> None:
    """P1 #31: gaps must not leak future bars past horizon_min; NaNs return None."""
    # Entry at 0; gap from 3m..14m; bar at 15m is flat; bar at 20m spikes above barrier.
    ts_ms = [0, 60_000, 120_000, 180_000, 15 * 60_000, 20 * 60_000]
    closes = [100.0, 100.0, 100.0, 100.2, 100.5, 110.0]
    highs = [100.1, 100.1, 100.1, 100.3, 100.6, 112.0]
    lows = [99.9, 99.9, 99.9, 99.9, 100.0, 100.0]
    df = pd.DataFrame(
        {"high": highs, "low": lows, "close": closes},
        index=pd.Index(ts_ms, name="ts_ms"),
    )
    lbl = label_triple_barrier(df, 0, atr=1.0, k_atr=1.5, horizon_min=15)
    # Row-count iloc[1:16] included 20m spike -> "up". Timestamp-bounded stops at 15m -> "vertical".
    assert lbl is not None
    assert lbl.touched == "vertical"
    assert lbl.label == 1

    # Non-finite atr or final close must return None instead of bogus vertical label
    assert label_triple_barrier(df, 0, atr=float("nan"), k_atr=1.5, horizon_min=15) is None
    df_nan = df.copy()
    df_nan.iloc[4, df_nan.columns.get_loc("close")] = float("nan")
    assert label_triple_barrier(df_nan, 0, atr=1.0, k_atr=1.5, horizon_min=15) is None


# -------------------------------------------------------------- whale_scoring.py


def test_p1_30_whale_scoring_nan_guards_and_cap() -> None:
    """P1 #30: NaN inputs never bypass <=65 cap or poison cvd_z / score_band."""
    assert score_band(None) == "unscored"
    assert score_band(float("nan")) == "unscored"
    assert score_band(float("inf")) == "unscored"

    # NaN core input -> neutral 0
    res_nan = score_whale_signal(
        symbol="BTC/USDT",
        cvd_15m=2_000_000.0,
        tot_usd_15m=10_000_000.0,
        tbr=0.65,
        vol_ratio=2.5,
        oi_chg_pct=0.40,
        ret_15m_pct=float("nan"),
        c_now=100.0,
        vwap_3h=99.0,
        top_ls_delta=0.02,
        obi=0.15,
        med_vol_15m=10_000_000.0,
    )
    assert res_nan.tone == "neutral"
    assert res_nan.confidence == 0

    # NaN med_vol_15m / hist_cvd_abs_std must still produce finite cvd_z
    res_aux_nan = score_whale_signal(
        symbol="BTC/USDT",
        cvd_15m=2_000_000.0,
        tot_usd_15m=10_000_000.0,
        tbr=0.65,
        vol_ratio=2.5,
        oi_chg_pct=0.40,
        ret_15m_pct=0.35,
        c_now=100.0,
        vwap_3h=99.0,
        top_ls_delta=float("nan"),
        obi=float("nan"),
        med_vol_15m=float("nan"),
        hist_cvd_abs_std=float("nan"),
        use_dynamic_threshold=True,
    )
    assert np.isfinite(res_aux_nan.cvd_z)
    assert res_aux_nan.cvd_z > 0.0
    assert res_aux_nan.tone == "bull"


def test_p2_52_whale_scoring_tie_breaks_neutral() -> None:
    """P2 #52: bull_score == bear_score must yield neutral, never bull."""
    res = score_whale_signal(
        symbol="BTC/USDT",
        cvd_15m=0.0,
        tot_usd_15m=10_000_000.0,
        tbr=0.5,
        vol_ratio=2.5,
        oi_chg_pct=0.4,
        ret_15m_pct=0.0,
        c_now=100.0,
        vwap_3h=100.0,
        top_ls_delta=0.0,
        obi=0.0,
        med_vol_15m=10_000_000.0,
    )
    assert res.bull_score == res.bear_score
    assert res.tone == "neutral"


# ----------------------------------------------------------------- micro_feed.py


def test_p1_17_micro_feed_per_runner_stop_event_and_wd_join() -> None:
    """P1 #17: per-runner stop_ev remains set across restart; wd thread is tracked/joined."""
    f = MicroStructureFeed(["BTC/USDT"], rest_fallback=True)
    events: list[threading.Event] = []
    started = threading.Event()

    def fake_thread_main(stop_ev: threading.Event | None = None) -> None:
        assert stop_ev is not None
        events.append(stop_ev)
        started.set()
        stop_ev.wait(timeout=1.0)

    def fake_wd(stop_ev: threading.Event | None = None) -> None:
        assert stop_ev is not None
        stop_ev.wait(timeout=1.0)

    with (
        patch.object(f, "_thread_main", side_effect=fake_thread_main),
        patch.object(f, "_rest_watchdog", side_effect=fake_wd),
    ):
        f.start()
        assert started.wait(timeout=1.0)
        assert f._wd_thread is not None
        ev1 = events[0]
        f.stop()
        assert ev1.is_set()
        assert f._wd_thread is None

        started.clear()
        f.start()
        assert started.wait(timeout=1.0)
        ev2 = events[1]
        assert ev2 is not ev1
        assert ev1.is_set()  # old runner's stop event stays permanently set!
        assert not ev2.is_set()
        f.stop()


def test_p1_27_micro_feed_bar_enrichment_ts_ms_and_zero_ofi() -> None:
    """P1 #27: bar enrichment slices by event ts_ms and preserves ofi_start == 0.0."""
    closed: list[dict] = []
    f = MicroStructureFeed(["BTC/USDT"], on_bar_close=lambda s, b: closed.append(b))
    bar_ts = 1_700_000_040_000  # arbitrary historical minute

    # First depth snapshot sets prev_bid/prev_ask with ofi_cum == 0.0 inside bar window
    f.ingest_message(
        {
            "stream": "btcusdt@depth20@100ms",
            "data": {
                "s": "BTCUSDT",
                "E": bar_ts + 5_000,
                "b": [["100", "5"]],
                "a": [["101", "2"]],
            },
        }
    )
    # Second depth snapshot increases bid size by +3 -> ofi_cum == 3.0 (from ofi_start == 0.0!)
    f.ingest_message(
        {
            "stream": "btcusdt@depth20@100ms",
            "data": {
                "s": "BTCUSDT",
                "E": bar_ts + 25_000,
                "b": [["100", "8"]],
                "a": [["101", "2"]],
            },
        }
    )
    # Trade inside [bar_ts, bar_ts+60_000) and a trade in the NEXT bar
    f.ingest_message(
        {
            "stream": "btcusdt@aggTrade",
            "data": {
                "e": "aggTrade",
                "s": "BTCUSDT",
                "p": "100",
                "q": "2",
                "m": False,
                "a": 1,
                "T": bar_ts + 10_000,
            },
        }
    )
    f.ingest_message(
        {
            "stream": "btcusdt@aggTrade",
            "data": {
                "e": "aggTrade",
                "s": "BTCUSDT",
                "p": "100",
                "q": "5",
                "m": True,
                "a": 2,
                "T": bar_ts + 65_000,  # belongs to NEXT bar!
            },
        }
    )
    # Close the bar
    f.ingest_message(
        {
            "stream": "btcusdt@kline_1m",
            "data": {
                "e": "kline",
                "s": "BTCUSDT",
                "k": {
                    "t": bar_ts,
                    "o": 100,
                    "h": 101,
                    "l": 99,
                    "c": 100,
                    "v": "10",
                    "q": "1000",
                    "V": "6",
                    "Q": "600",
                    "x": True,
                },
            },
        }
    )
    assert len(closed) == 1
    assert closed[0]["cvd_usd"] == 200.0  # excludes the +65s sell trade
    assert closed[0]["ofi"] == 3.0  # must not be zeroed by ofi_start == 0.0


def test_p1_28_and_p2_51_rest_kline_clock_skew_and_outage_backfill() -> None:
    """P1 #28 & P2 #51: host clock ahead does not close forming bar; missed bars backfill."""
    closed: list[dict] = []
    f = MicroStructureFeed(["BTC/USDT"], on_bar_close=lambda s, b: closed.append(b))
    # Simulate host clock 5 minutes ahead of exchange bars
    now_ms = int(time.time() * 1000) // 60_000 * 60_000
    b1 = now_ms - 600_000
    b2 = now_ms - 540_000
    b3_forming = now_ms - 480_000

    class _AheadClockEx:
        def fapiPublicGetKlines(self, params):  # noqa: N802
            assert params["limit"] == 60
            return [
                [b1, "100", "101", "99", "100.5", "10", b1 + 59_999, "1000", 0, "6", "600", 0],
                [b2, "100.5", "102", "100", "101", "10", b2 + 59_999, "1000", 0, "6", "600", 0],
                # Latest bar on exchange is still forming even though b3_forming < local cur_min!
                [
                    b3_forming,
                    "101",
                    "102",
                    "100",
                    "101.5",
                    "5",
                    b3_forming + 59_999,
                    "500",
                    0,
                    "3",
                    "300",
                    0,
                ],
            ]

    # Pre-seed a newer WS bar b4 so b1/b2 arrive out-of-order after an outage
    b4 = b3_forming + 60_000
    f.ingest_message(
        {
            "stream": "btcusdt@kline_1m",
            "data": {
                "e": "kline",
                "s": "BTCUSDT",
                "k": {
                    "t": b4,
                    "o": 101,
                    "h": 102,
                    "l": 100,
                    "c": 102,
                    "v": "10",
                    "q": "1000",
                    "V": "6",
                    "Q": "600",
                    "x": True,
                },
            },
        }
    )
    f._poll_rest_klines(_AheadClockEx(), "BTC/USDT", "BTCUSDT")
    bars = f.get_closed_bars("BTC/USDT", limit=10)
    assert [b["ts_ms"] for b in bars] == [b1, b2, b4]


def test_p1_29_and_p2_51_per_stream_staleness_and_rest_trade_ts() -> None:
    """P1 #29 & P2 #51: stale book/depth fields expire; REST trades use exchange T."""
    f = MicroStructureFeed(["BTC/USDT"])
    f.ingest_message(
        {
            "stream": "btcusdt@bookTicker",
            "data": {"e": "bookTicker", "s": "BTCUSDT", "b": "100", "B": "2", "a": "101", "A": "2"},
        }
    )
    f.ingest_message(
        {
            "stream": "btcusdt@depth20@100ms",
            "data": {"s": "BTCUSDT", "b": [["100", "5"]], "a": [["101", "1"]]},
        }
    )
    # Age out bookTicker and depth, then ingest a fresh aggTrade
    with f._lock:
        st = f._states["BTC/USDT"]
        st.last_book_mono = time.monotonic() - 30.0
        st.last_depth_mono = time.monotonic() - 30.0

    # REST trade from 10 seconds ago must NOT count in cvd_usd_1s or cvd_usd_5s
    old_trade_ms = int(time.time() * 1000) - 10_000

    class _RestTradeEx:
        def fapiPublicGetAggTrades(self, params):  # noqa: N802
            return [{"a": 99, "p": "100", "q": "3", "m": False, "T": old_trade_ms}]

    f._poll_rest_trades(_RestTradeEx(), "BTC/USDT", "BTCUSDT")
    snap = f.snapshot(max_age_sec=10.0)["BTC/USDT"]
    assert snap.spread_bps == 0.0
    assert snap.depth_imbalance == 0.0
    assert snap.queue_imbalance == 0.0
    assert snap.cvd_usd_1s == 0.0
    assert snap.cvd_usd_5s == 0.0
    assert snap.cvd_usd_60s == 300.0


def test_p1_29_watchdog_starts_rest_when_disconnected() -> None:
    """P1 #29: _rest_watchdog triggers REST polling even if WS never connected."""
    f = MicroStructureFeed(["BTC/USDT"], rest_fallback=True)
    started_calls: list[bool] = []

    class _FastWaitEvent:
        def __init__(self) -> None:
            self._calls = 0

        def wait(self, timeout: float) -> bool:
            self._calls += 1
            return self._calls > 2

        def is_set(self) -> bool:
            return self._calls > 1

    with patch.object(f, "_start_rest_polling", side_effect=lambda *a: started_calls.append(True)):
        f._rest_watchdog(_FastWaitEvent())  # type: ignore[arg-type]
    assert len(started_calls) == 1


# -------------------------------------------------------------- futures_engine.py


def test_p1_32_subhourly_15m_funding_settles_once_per_8h() -> None:
    """P1 #32: 15m bars settle funding only at 00:00/08:00/16:00, not 4x per hour."""
    idx = pd.date_range("2026-01-01", periods=96, freq="15min", tz="UTC")
    cl = np.full(96, 100.0)
    ohlcv = {
        "BTC": pd.DataFrame(
            {"open": cl, "high": cl, "low": cl, "close": cl, "volume": 1.0}, index=idx
        )
    }
    weights = pd.DataFrame({"BTC": np.full(96, 1.0)}, index=idx)
    cfg = FuturesBacktestConfig(
        bars_per_day=96,
        taker_fee=0.0,
        slippage=0.0,
        vol_slippage_k=0.0,
        execution_delay_bps=0.0,
        dynamic_funding=False,
        funding_rate_8h=0.001,
    )
    res = run_futures_portfolio_backtest(ohlcv, weights, cfg)
    # 24h from 00:00: t=0 skipped (loop starts t=1), settlements at 08:00 & 16:00 -> 2.
    assert res.metrics.total_funding_pnl == pytest.approx(-2 * 0.001, abs=1e-9)


def test_p1_33_stop_exit_does_not_double_charge_slippage() -> None:
    """P1 #33: stop_fill_px embeds eff_slip; must not charge eff_slip again on exit."""
    idx = pd.date_range("2026-01-01", periods=6, freq="1h", tz="UTC")
    df = pd.DataFrame(
        {
            "open": [100.0] * 6,
            "high": [100.0] * 6,
            "low": [100.0, 100.0, 90.0, 100.0, 100.0, 100.0],
            "close": [100.0] * 6,
            "volume": [1.0] * 6,
        },
        index=idx,
    )
    # Long 1.0 at t=0,1; stop triggers at t=2; stay flat t=2..5
    weights = pd.DataFrame({"BTC": [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]}, index=idx)
    stops = {
        "BTC": pd.DataFrame(
            {"long": [np.nan, np.nan, 95.0, np.nan, np.nan, np.nan], "short": np.nan},
            index=idx,
        )
    }
    cfg = FuturesBacktestConfig(
        initial_capital=10_000.0,
        taker_fee=0.001,
        slippage=0.002,
        vol_slippage_k=0.0,
        execution_delay_bps=0.0,
        dynamic_funding=False,
        funding_rate_8h=0.0,
    )
    res = run_futures_portfolio_backtest({"BTC": df}, weights, cfg, stop_levels=stops)
    # t=0 entry fee+slip = 0.003; t=2 stop fill at 95*(1-0.002) = 94.81 -> ret = -0.0519;
    # exit fee (not slip again!) on drifted=1.0: 0.001.
    assert res.metrics.total_slippage_drag == pytest.approx(0.002, abs=1e-9)
    assert res.metrics.total_fee_drag == pytest.approx(0.002, abs=1e-9)
    expected_eq = 10_000.0 * (1.0 - 0.003) * (1.0 - 0.0519) * (1.0 - 0.001)
    assert res.metrics.final_equity == pytest.approx(expected_eq, rel=1e-6)
    assert len(res.trades) == 1
    assert res.trades[0].net_contrib == pytest.approx(-0.003 - 0.0519 - 0.001, abs=1e-6)


def test_p1_34_stop_prevents_false_liquidation_and_liq_flushes_trades() -> None:
    """P1 #34: protective stop bounds intrabar loss before margin check; liq closes trades."""
    idx = pd.date_range("2026-01-01", periods=5, freq="1h", tz="UTC")
    df = pd.DataFrame(
        {
            "open": [100.0] * 5,
            "high": [100.0] * 5,
            "low": [100.0, 100.0, 80.0, 100.0, 100.0],
            "close": [100.0] * 5,
            "volume": [1.0] * 5,
        },
        index=idx,
    )
    weights = pd.DataFrame({"BTC": [10.0, 10.0, 0.0, 0.0, 0.0]}, index=idx)
    cfg = FuturesBacktestConfig(
        max_gross_leverage=10.0,
        taker_fee=0.0,
        slippage=0.0,
        vol_slippage_k=0.0,
        execution_delay_bps=0.0,
        dynamic_funding=False,
        funding_rate_8h=0.0,
    )
    # Without stop: low=80 at 10x -> liquidated AND open trade flushed as closed=True
    res_liq = run_futures_portfolio_backtest({"BTC": df}, weights, cfg)
    assert res_liq.metrics.liquidated is True
    assert len(res_liq.trades) == 1
    assert res_liq.trades[0].closed is True

    # With 5% protective stop at 95: loss is -50% at 10x, above 5% maint floor -> survives!
    stops = {
        "BTC": pd.DataFrame(
            {"long": [np.nan, np.nan, 95.0, np.nan, np.nan], "short": np.nan},
            index=idx,
        )
    }
    res_saved = run_futures_portfolio_backtest({"BTC": df}, weights, cfg, stop_levels=stops)
    assert res_saved.metrics.liquidated is False
    assert res_saved.metrics.final_equity == pytest.approx(5_000.0, abs=1e-6)


def test_p1_35_and_p2_50_trade_flip_resize_and_engine_edge_cases() -> None:
    """P1 #35 & P2 #50: sign flip splits trades; resize charges fee; ms funding & Day0 ret."""
    # _constrained_weight invalid price returns 0.0
    c = FuturesSymbolConstraints(min_notional=5.0, max_leverage=10.0)
    assert _constrained_weight(1.0, 1000.0, float("nan"), c) == 0.0
    assert _constrained_weight(1.0, 1000.0, 0.0, c) == 0.0

    # 24h backtest: Day 0 return must be present; direct flip +0.5 -> -0.5 -> 2 trades;
    # ms-jittered fundingTime aligns on 15m bars.
    idx = pd.date_range("2026-01-01", periods=96, freq="15min", tz="UTC")
    cl = np.full(96, 100.0)
    ohlcv = {
        "BTC": pd.DataFrame(
            {"open": cl, "high": cl, "low": cl, "close": cl, "volume": 1.0}, index=idx
        )
    }
    w_arr = np.full(96, 0.5)
    w_arr[20:40] = 0.8  # same-side resize
    w_arr[40:] = -0.5  # direct sign flip without passing through 0.0
    weights = pd.DataFrame({"BTC": w_arr}, index=idx)

    # Jittered funding times (+12ms)
    f_idx = pd.to_datetime(
        ["2026-01-01T00:00:00.012Z", "2026-01-01T08:00:00.015Z", "2026-01-01T16:00:00.009Z"]
    ).as_unit("ms")
    f_map = {"BTC": pd.Series([-0.003, -0.003, -0.003], index=f_idx)}

    cfg = FuturesBacktestConfig(
        bars_per_day=96,
        taker_fee=0.001,
        slippage=0.0,
        vol_slippage_k=0.0,
        execution_delay_bps=0.0,
        dynamic_funding=False,
        funding_rate_8h=0.0001,
    )
    res = run_futures_portfolio_backtest(ohlcv, weights, cfg, funding_map=f_map)
    assert len(res.daily_returns) == 1  # Day 0 included!
    assert res.metrics.total_funding_pnl > 0.0  # realized -0.003 overrode +0.0001 fallback
    assert len(res.trades) == 2
    assert res.trades[0].side == "long" and res.trades[0].closed is True
    assert res.trades[1].side == "short" and res.trades[1].closed is False
    # Long trade paid entry (0.5*0.001) + resize (0.3*0.001) + exit (0.8*0.001) = 0.0016,
    # minus funding at 08:00 (0.8 * -0.003 = +0.0024 gain) -> +0.0008.
    assert res.trades[0].net_contrib == pytest.approx(0.0024 - 0.0016, abs=1e-9)


# ----------------------------------------------------------- audit_whale_radar.py


def test_p1_36_audit_signal_ledger_requires_30_valid_ret15m(tmp_path: Path, capsys) -> None:
    """P1 #36: audit_signal_ledger must not PASS when <30 rows have ret_15m."""
    mod = _load_audit_module()
    db_path = tmp_path / "audit.db"
    db = Database(f"sqlite:///{db_path}")
    base = 1_700_000_000_000
    for i in range(35):
        ts = base + i * 60_000
        db.record_signal(
            ts_ms=ts,
            symbol="BTC/USDT",
            source="whale-radar",
            direction=1,
            score=88.0,
            features={},
            atr=1.0,
            k_atr=1.5,
            horizon_min=15,
        )
        unl = db.get_unlabeled_signals(ts + 1, limit=5)
        sid = next(u["id"] for u in unl if u["ts_ms"] == ts)
        db.update_signal_labels(
            sid,
            {
                "label": 1,
                "label_touched": "up",
                "label_offset_min": 5,
                # Only 5 rows have ret_15m; 30 rows have ret_15m=None
                "ret_15m": 0.01 if i < 5 else None,
            },
        )
    mod.audit_signal_ledger(db_path, taker_rt_bps=16.0, maker_rt_bps=6.0)
    out = capsys.readouterr().out
    assert "INSUFFICIENT(<30)" in out


def test_p1_36_and_p2_53_historical_audit_no_nan_poison_and_overlap_guard(capsys) -> None:
    """P1 #36 & P2 #53: NaN qvol doesn't poison rolling baseline; 5m overlaps stay LOW_N."""
    mod = _load_audit_module()
    n = 140
    idx = pd.date_range("2026-01-01", periods=n, freq="5min", tz="UTC")
    rng = np.random.default_rng(7)
    close = 100.0 + np.cumsum(rng.normal(0.05, 0.1, n))
    qvol = np.full(n, 1_000_000.0)
    tbq = np.full(n, 700_000.0)
    # Inject a NaN bar that used to poison rolling_15m_vols/cvds for 36 bars
    qvol[40] = float("nan")
    tbq[40] = float("nan")
    # Inject a high-volume burst across 12 consecutive 5m bars (~4 non-overlapping 15m periods)
    qvol[60:72] = 3_000_000.0
    tbq[60:72] = 2_400_000.0
    sum_oi = np.linspace(1000.0, 1100.0, n)
    sum_oi[:50] = float("nan")  # partial NaN coverage

    df = pd.DataFrame(
        {
            "open": close,
            "high": close * 1.002,
            "low": close * 0.998,
            "close": close,
            "volume": qvol / close,
            "quote_volume": qvol,
            "taker_buy_quote": tbq,
            "sum_oi": sum_oi,
        },
        index=idx,
    )
    mod._evaluate_historical_mode(
        {"BTC": df},
        "5m",
        use_dynamic_threshold=True,
        taker_rt_bps=16.0,
        maker_rt_bps=6.0,
    )
    out = capsys.readouterr().out
    assert "exact_OI=YES" in out
    assert "PASS" not in out  # <30 non-overlapping signals must never report PASS


def test_p1_36_audit_no_fabricated_obi_or_oi_and_step15m_lookback(capsys) -> None:
    """P1 #36: historical audit passes obi=0.0, oi_chg=0.0 when missing, and uses step_15m."""
    mod = _load_audit_module()
    n = 30
    idx = pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC")
    close = np.linspace(100.0, 105.0, n)
    qvol = np.full(n, 2_000_000.0)
    tbq = np.full(n, 1_500_000.0)
    df = pd.DataFrame(
        {
            "open": close,
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": qvol / close,
            "quote_volume": qvol,
            "taker_buy_quote": tbq,
        },
        index=idx,
    )
    captured_calls: list[dict] = []
    orig_score = mod.score_whale_signal

    def spy_score(**kwargs):
        captured_calls.append(kwargs)
        return orig_score(**kwargs)

    with patch.object(mod, "score_whale_signal", side_effect=spy_score):
        mod._evaluate_historical_mode(
            {"BTC": df},
            "15m",
            use_dynamic_threshold=True,
            taker_rt_bps=16.0,
            maker_rt_bps=6.0,
        )
    out = capsys.readouterr().out
    assert "exact_OI=NO (0%)" in out
    assert captured_calls
    assert all(c["obi"] == 0.0 for c in captured_calls)
    assert all(c["oi_chg_pct"] == 0.0 for c in captured_calls)
