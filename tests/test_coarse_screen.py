"""Pins the coarse screener's replicated algebra against the real futures_pro path."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from quant.backtest.coarse_screen import CoarseCosts, FuturesProCoarseScreener
from quant.strategies.futures_pro import (
    FuturesProConfig,
    generate_futures_pro_weights,
)


def _universe(n_coins: int = 5, bars: int = 1200, seed: int = 11) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=bars, freq="1h", tz="UTC")
    out: dict[str, pd.DataFrame] = {}
    for i in range(n_coins):
        close = 100.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.012, bars)))
        out["BTC" if i == 0 else f"C{i}"] = pd.DataFrame(
            {
                "open": close,
                "high": close * (1.0 + np.abs(rng.normal(0.0, 0.004, bars))),
                "low": close * (1.0 - np.abs(rng.normal(0.0, 0.004, bars))),
                "close": close,
                "volume": np.abs(rng.normal(1000.0, 300.0, bars)) + 1.0,
            },
            index=idx,
        )
    return out


@pytest.fixture(scope="module")
def universe() -> dict[str, pd.DataFrame]:
    return _universe()


def test_coarse_weights_match_generate_at_defaults(universe) -> None:
    cfg = FuturesProConfig()
    scr = FuturesProCoarseScreener(universe)
    got = scr.weights(cfg)
    want = generate_futures_pro_weights(universe, cfg)
    np.testing.assert_allclose(got.to_numpy(), want.to_numpy(), atol=1e-12)


def test_coarse_weights_match_generate_on_variants(universe) -> None:
    scr = FuturesProCoarseScreener(universe)
    variants = [
        FuturesProConfig(
            donchian_window=96, atr_mult=3.0, w_tsmom=0.3, w_chandelier=0.25,
            w_supertrend_6h=0.2, w_supertrend_8h=0.3, rebalance_every=12,
            turnover_buffer=0.12, target_daily_vol=0.03, max_single_weight=0.9,
        ),
        FuturesProConfig(
            st_6h_mult=3.0, st_8h_mult=6.0, st_target_daily_vol=0.01,
            max_gross_leverage=2.8, vol_brake_threshold=1.2,
            st_vol_brake_threshold=1.15, use_dd_throttle=True,
        ),
        FuturesProConfig(
            use_btc_regime_filter=False, tsmom_min_score=0.0,
            st_rebalance_buffer=0.02,
        ),
        FuturesProConfig(fast_reduce_every=0),
        FuturesProConfig(fast_reduce_every=4),
    ]
    for cfg in variants:
        got = scr.weights(cfg)
        want = generate_futures_pro_weights(universe, cfg)
        np.testing.assert_allclose(
            got.to_numpy(), want.to_numpy(), atol=1e-12,
            err_msg=f"coarse weights drifted for {cfg.model_fields_set}",
        )


def test_coarse_metrics_formula_matches_manual_pnl(universe) -> None:
    scr = FuturesProCoarseScreener(
        universe, CoarseCosts(taker_fee=0.001, slippage=0.0, execution_delay_bps=0.0,
                              funding_rate_8h=0.0)
    )
    idx = universe["BTC"].index
    w = pd.DataFrame({"BTC": np.full(len(idx), 0.5), "C1": 0.0, "C2": 0.0,
                      "C3": 0.0, "C4": 0.0}, index=idx)
    m = scr.metrics(w)
    rets = universe["BTC"]["close"].pct_change().fillna(0.0).to_numpy()
    # Bar 0 holds no exposure; its 0.5 turnover costs 0.001 inside the equity path.
    expected = (1.0 - 0.0005) * float(np.prod(1.0 + rets[1:] * 0.5)) - 1.0
    assert m.total_return == pytest.approx(expected, rel=1e-9, abs=1e-12)
    assert m.turnover == pytest.approx(0.5)
    assert not m.liquidated


def test_screen_ranks_and_speed_on_larger_grid(universe) -> None:
    rng = np.random.default_rng(5)
    scr = FuturesProCoarseScreener(universe)
    cfgs = [
        FuturesProConfig(
            w_tsmom=float(rng.uniform(0, 0.4)),
            w_chandelier=float(rng.uniform(0, 0.4)),
            w_supertrend_6h=float(rng.uniform(0.1, 0.5)),
            w_supertrend_8h=float(rng.uniform(0.1, 0.6)),
        )
        for _ in range(40)
    ]
    t0 = time.perf_counter()
    ranked = scr.screen(cfgs, top_n=5)
    elapsed = time.perf_counter() - t0
    assert len(ranked) == 5
    assert ranked[0][0].score >= ranked[-1][0].score
    # Cache makes 40 blend-only candidates cheap (well under a strict engine run
    # per candidate); generous ceiling keeps CI hardware from failing this.
    assert elapsed < 20.0
