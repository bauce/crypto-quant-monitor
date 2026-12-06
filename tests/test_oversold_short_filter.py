"""Tests for 4h RSI < 35 oversold short entry cooling in FuturesPro V5."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant.backtest.coarse_screen import FuturesProCoarseScreener
from quant.backtest.futures_engine import verify_extension_invariance, verify_zero_lookahead
from quant.strategies.futures_pro import (
    FuturesProConfig,
    apply_oversold_short_filter,
    compute_causal_rsi,
    compute_crowding_scores,
    generate_futures_pro_weights,
)
from quant.web.live_engine import LiveStrategyEngine
from quant.web.state import DEFAULT_SYMBOLS, DashboardState, _build_futures_pro_cfg_from_env


def _crash_and_bounce_universe(n_bars: int = 900, seed: int = 77) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n_bars, freq="1h", tz="UTC")
    out: dict[str, pd.DataFrame] = {}
    for i, sym in enumerate(("BTC", "ETH", "SOL", "BNB", "XRP", "DOGE")):
        rets = rng.normal(-0.0005 if i >= 2 else 0.0003, 0.008, size=n_bars)
        # Inject deep crash + bounce to exercise 4h RSI < 35 short cooling
        if n_bars >= 620:
            rets[520:560] -= 0.014
            rets[560:585] += 0.009
        close = 100.0 * np.exp(np.cumsum(rets))
        open_p = np.concatenate([[close[0]], close[:-1]])
        high = np.maximum(open_p, close) * 1.003
        low = np.minimum(open_p, close) * 0.997
        out[sym] = pd.DataFrame(
            {
                "open": open_p,
                "high": high,
                "low": low,
                "close": close,
                "volume": 1000.0,
            },
            index=idx,
        )
    return out


def test_apply_oversold_short_filter_entry_block_semantics() -> None:
    idx = pd.date_range("2026-01-01", periods=6, freq="1h", tz="UTC")
    # Columns cover:
    # - A: flat -> attempts short while oversold (blocked to 0.0), then recovers -> opens short
    # - B: already short (-0.2) -> attempts short add (-0.4) while oversold (capped at -0.2),
    #      then reduces (-0.1) while oversold (allowed!)
    # - C: attempts long (+0.3) while oversold (never touched!)
    weights = pd.DataFrame(
        {
            "A": [0.0, -0.3, -0.3, -0.3, 0.0, 0.0],
            "B": [-0.2, -0.4, -0.1, -0.3, 0.0, -0.25],
            "C": [0.3, 0.4, 0.1, -0.2, -0.2, -0.2],
        },
        index=idx,
    )
    rsi = pd.DataFrame(
        {
            "A": [50.0, 28.0, 30.0, 40.0, 42.0, 25.0],
            "B": [45.0, 25.0, 24.0, 30.0, 40.0, 22.0],
            "C": [20.0, 20.0, 20.0, 20.0, 36.0, 20.0],
        },
        index=idx,
    )
    cfg = FuturesProConfig(oversold_short_rsi_thr=35.0)
    filtered, blocked_last = apply_oversold_short_filter(weights, rsi, cfg)

    # A: bars 1,2 blocked to 0.0; bar 3 allowed (-0.3)
    assert filtered["A"].tolist() == pytest.approx([0.0, 0.0, 0.0, -0.3, 0.0, 0.0])
    # B: bar 0=-0.2; bar 1 add blocked at -0.2; bar 2 reduce (-0.1) allowed;
    # bar 3 add blocked at -0.1; bar 5 new short blocked at 0.0
    assert filtered["B"].tolist() == pytest.approx([-0.2, -0.2, -0.1, -0.1, 0.0, 0.0])
    # C: longs untouched (0..2); bar 3 short blocked (0.0); bar 4 opens -0.2 (RSI>=35);
    # bar 5 holds -0.2 even though RSI drops back to 20
    assert filtered["C"].tolist() == pytest.approx([0.3, 0.4, 0.1, 0.0, -0.2, -0.2])
    assert blocked_last == ["B"]

    # When threshold == 0.0, filter is a clean no-op
    cfg_off = FuturesProConfig(oversold_short_rsi_thr=0.0)
    unfiltered, blk_off = apply_oversold_short_filter(weights, rsi, cfg_off)
    pd.testing.assert_frame_equal(unfiltered, weights)
    assert blk_off == []


def test_oversold_short_filter_zero_lookahead_and_extension_invariance() -> None:
    universe = _crash_and_bounce_universe(n_bars=900, seed=77)
    cfg = FuturesProConfig(
        slow_horizons=(48, 96),
        fast_confirm_span=8,
        mid_confirm_span=24,
        donchian_window=48,
        atr_window=16,
        vol_span=24,
        btc_fast_span=12,
        btc_slow_span=48,
        st_warmup_bars=48,
        crowding_scope="off",
        oversold_short_rsi_thr=35.0,
    )
    assert verify_zero_lookahead(lambda d: generate_futures_pro_weights(d, cfg), universe) is True
    assert (
        verify_extension_invariance(
            lambda d: generate_futures_pro_weights(d, cfg),
            universe,
            cut_fracs=(0.55, 0.78),
        )
        is True
    )

    # Standalone compute_causal_rsi must also be strictly causal across truncations
    rsi_full = compute_causal_rsi(
        universe,
        universe["BTC"].index,
        hours=cfg.oversold_short_rsi_hours,
        period=cfg.oversold_short_rsi_period,
    )
    cut_ts = rsi_full.index[555]  # Mid-4h bucket!
    trunc = {c: df[df.index <= cut_ts] for c, df in universe.items()}
    rsi_trunc = compute_causal_rsi(trunc, trunc["BTC"].index, hours=4, period=14)
    pd.testing.assert_frame_equal(rsi_full.iloc[:556], rsi_trunc, rtol=1e-12, atol=1e-12)


def test_coarse_screener_matches_futures_pro_with_oversold_filter() -> None:
    universe = _crash_and_bounce_universe(n_bars=720, seed=13)
    screener = FuturesProCoarseScreener(universe)
    for thr in (0.0, 35.0):
        cfg = FuturesProConfig(
            slow_horizons=(48, 96),
            fast_confirm_span=8,
            mid_confirm_span=24,
            donchian_window=48,
            atr_window=16,
            vol_span=24,
            btc_fast_span=12,
            btc_slow_span=48,
            st_warmup_bars=48,
            crowding_scope="off",
            oversold_short_rsi_thr=thr,
        )
        got = screener.weights(cfg)
        want = generate_futures_pro_weights(universe, cfg)
        np.testing.assert_allclose(got.to_numpy(), want.to_numpy(), atol=1e-12)


def test_oversold_rsi_env_override_and_live_engine_badge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Default must be 35.0
    monkeypatch.delenv("QUANT_OVERSOLD_SHORT_RSI_THR", raising=False)
    assert _build_futures_pro_cfg_from_env().oversold_short_rsi_thr == pytest.approx(35.0)

    monkeypatch.setenv("QUANT_OVERSOLD_SHORT_RSI_THR", "30.0")
    assert _build_futures_pro_cfg_from_env().oversold_short_rsi_thr == pytest.approx(30.0)

    monkeypatch.setenv("QUANT_OVERSOLD_SHORT_RSI_THR", "off")
    assert _build_futures_pro_cfg_from_env().oversold_short_rsi_thr == pytest.approx(0.0)

    monkeypatch.setenv("QUANT_OVERSOLD_SHORT_RSI_THR", "not_a_number")
    assert _build_futures_pro_cfg_from_env().oversold_short_rsi_thr == pytest.approx(35.0)

    # Telemetry fields in generate_futures_pro_weights crowding_info_out & live_engine summary
    idx = pd.date_range("2026-01-01", periods=10, freq="1h", tz="UTC")
    empty_cs = compute_crowding_scores({}, idx)
    assert empty_cs == {}

    engine = LiveStrategyEngine(DEFAULT_SYMBOLS)
    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    prices = {sym: 100.0 for sym in DEFAULT_SYMBOLS}
    changes = {sym: 0.0 for sym in DEFAULT_SYMBOLS}
    engine.on_market_tick(
        prices,
        changes,
        futures_pro_targets={"BTC/USDT": 0.25},
        futures_pro_crowding={
            "scope": "mkt_all_5m",
            "active": True,
            "mkt_cs_5m": 0.15,
            "throttled_coins": [],
            "oversold_short_rsi_thr": 35.0,
            "oversold_short_blocked": ["SOL", "DOGE"],
        },
    )
    assert "🧊防地板空(2币)" in pro.signal_summary

    # DashboardState clean init preserves default 35.0
    monkeypatch.delenv("QUANT_OVERSOLD_SHORT_RSI_THR", raising=False)
    state = DashboardState(
        seed=5,
        enable_public_market_fetch=False,
        database_url=f"sqlite:///{tmp_path / 'os.db'}",
        auto_load_saved=False,
        enable_background_worker=False,
        enable_ws_feed=False,
    )
    assert state._futures_pro_cfg.oversold_short_rsi_thr == pytest.approx(35.0)
