"""Unit tests for metrics, grid strategy, and zero-lookahead pairs trading."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.backtest.metrics import compute_metrics
from quant.data.fetcher import (
    generate_synthetic_cointegrated_pair,
    generate_synthetic_range_ohlcv,
)
from quant.strategies.breakout import BreakoutConfig, run_breakout_backtest
from quant.strategies.funding_arb import (
    FundingArbConfig,
    generate_synthetic_funding_rates,
    run_funding_arb_backtest,
)
from quant.strategies.grid import GridConfig, run_grid_backtest
from quant.strategies.mean_reversion import MeanReversionConfig, run_mean_reversion_backtest
from quant.strategies.momentum import TrendConfig, run_trend_backtest
from quant.strategies.pairs import (
    PairsConfig,
    check_cointegration,
    compute_rolling_spread_zscore,
    run_pairs_backtest,
)
from quant.strategies.rotation import (
    RotationConfig,
    generate_synthetic_multi_asset_prices,
    run_rotation_backtest,
)


def test_metrics_flat_equity_handles_zero_volatility() -> None:
    eq = pd.Series([10_000.0] * 100)
    m = compute_metrics(eq, periods_per_year=8760)
    assert m.total_return == pytest.approx(0.0)
    assert m.sharpe_ratio == pytest.approx(0.0)
    assert m.sortino_ratio == pytest.approx(0.0)
    assert m.max_drawdown == pytest.approx(0.0)


def test_metrics_known_drawdown_and_return() -> None:
    eq = pd.Series([100.0, 120.0, 90.0, 110.0])
    m = compute_metrics(eq, periods_per_year=365)
    assert m.total_return == pytest.approx(0.10)
    assert m.max_drawdown == pytest.approx(0.25)  # (120 - 90) / 120
    assert m.final_equity == pytest.approx(110.0)


def test_grid_strategy_profits_in_oscillating_range_and_deducts_fees() -> None:
    # Deterministic oscillation between 95 and 105 across grid [90, 110] with 4 grids
    # Levels: [90, 95, 100, 105, 110]
    prices = [100.0, 95.0, 100.0, 105.0, 100.0, 95.0, 100.0]
    idx = pd.date_range("2025-01-01", periods=len(prices), freq="1h", tz="UTC")
    ohlcv = pd.DataFrame(
        {
            "open": prices,
            "high": prices,
            "low": prices,
            "close": prices,
            "volume": [1000.0] * len(prices),
        },
        index=idx,
    )
    cfg = GridConfig(
        lower_price=90.0,
        upper_price=110.0,
        num_grids=4,
        mode="arithmetic",
        initial_capital=10_000.0,
        maker_fee=0.001,
    )
    res = run_grid_backtest(ohlcv, cfg)
    assert res.metrics.total_trades > 2
    assert res.metrics.total_fees > 0.0
    assert res.metrics.final_equity > cfg.initial_capital


def test_grid_strategy_stop_loss_triggers_cleanly() -> None:
    ohlcv = generate_synthetic_range_ohlcv(n_bars=50, base_price=100.0, seed=1)
    # Force a sharp crash in the second half
    ohlcv.iloc[25:, ohlcv.columns.get_loc("close")] = 40.0
    ohlcv.iloc[25:, ohlcv.columns.get_loc("low")] = 40.0
    ohlcv.iloc[25:, ohlcv.columns.get_loc("high")] = 40.0

    cfg = GridConfig(
        lower_price=80.0,
        upper_price=120.0,
        num_grids=10,
        initial_capital=10_000.0,
        stop_loss_pct=0.15,
    )
    res = run_grid_backtest(ohlcv, cfg)
    assert "stop_loss" in set(res.trades["side"])
    # After stop loss, equity remains flat in cash
    assert np.allclose(res.equity_curve.iloc[-5:], res.equity_curve.iloc[-1])


def test_cointegration_detects_synthetic_pair() -> None:
    a, b = generate_synthetic_cointegrated_pair(n_bars=1000, hedge_ratio=1.5, seed=11)
    res = check_cointegration(a, b)
    assert res.is_cointegrated is True
    assert res.p_value < 0.05
    assert res.hedge_ratio == pytest.approx(1.5, abs=0.15)


def test_pairs_trading_has_zero_lookahead_bias() -> None:
    a, b = generate_synthetic_cointegrated_pair(n_bars=400, seed=99)
    cfg = PairsConfig(lookback=60, entry_z=1.5, exit_z=0.3, stop_z=3.5)

    res_orig = run_pairs_backtest(a, b, cfg)

    # Mutate prices strictly after cutoff bar k=250
    cutoff = 250
    a_mut = a.copy()
    b_mut = b.copy()
    a_mut.iloc[cutoff + 1 :] = a_mut.iloc[cutoff + 1 :] * 3.0
    b_mut.iloc[cutoff + 1 :] = b_mut.iloc[cutoff + 1 :] * 0.4

    res_mut = run_pairs_backtest(a_mut, b_mut, cfg)

    # Z-scores, positions, and equity up to and including cutoff must be identical
    pd.testing.assert_series_equal(
        res_orig.signals["zscore"].iloc[: cutoff + 1],
        res_mut.signals["zscore"].iloc[: cutoff + 1],
    )
    pd.testing.assert_series_equal(
        res_orig.signals["position"].iloc[: cutoff + 1],
        res_mut.signals["position"].iloc[: cutoff + 1],
    )
    pd.testing.assert_series_equal(
        res_orig.equity_curve.iloc[: cutoff + 1],
        res_mut.equity_curve.iloc[: cutoff + 1],
    )


def test_rolling_zscore_shape_and_warmup() -> None:
    a, b = generate_synthetic_cointegrated_pair(n_bars=200, seed=5)
    df = compute_rolling_spread_zscore(a, b, lookback=50)
    assert df["zscore"].iloc[:49].isna().all()
    assert df["zscore"].iloc[49:].notna().all()


def test_funding_arb_earns_positive_carry() -> None:
    rates = generate_synthetic_funding_rates(n_periods=600, mean_8h_rate=0.0002, seed=3)
    res = run_funding_arb_backtest(
        rates,
        FundingArbConfig(entry_annualized_rate=0.08, exit_annualized_rate=0.01),
    )
    assert res.metrics.total_trades >= 1
    assert res.metrics.final_equity > 10_000.0


def test_mean_reversion_has_zero_lookahead_bias() -> None:
    ohlcv = generate_synthetic_range_ohlcv(n_bars=300, base_price=200.0, seed=17)
    cfg = MeanReversionConfig(bb_window=20, rsi_window=14)
    res_orig = run_mean_reversion_backtest(ohlcv, cfg)

    cutoff = 180
    mut = ohlcv.copy()
    mut.iloc[cutoff + 1 :, mut.columns.get_loc("close")] *= 2.5
    res_mut = run_mean_reversion_backtest(mut, cfg)

    pd.testing.assert_series_equal(
        res_orig.signals["position"].iloc[: cutoff + 1],
        res_mut.signals["position"].iloc[: cutoff + 1],
    )
    pd.testing.assert_series_equal(
        res_orig.equity_curve.iloc[: cutoff + 1],
        res_mut.equity_curve.iloc[: cutoff + 1],
    )


def test_trend_following_profits_in_strong_uptrend() -> None:
    n = 300
    idx = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    prices = 100.0 * np.exp(np.linspace(0.0, 0.8, n))
    ohlcv = pd.DataFrame(
        {
            "open": prices,
            "high": prices * 1.005,
            "low": prices * 0.995,
            "close": prices,
            "volume": [1000.0] * n,
        },
        index=idx,
    )
    res = run_trend_backtest(ohlcv, TrendConfig(fast_span=10, slow_span=30))
    assert res.metrics.total_return > 0.3
    assert res.metrics.total_trades >= 1


def test_breakout_has_zero_lookahead_and_captures_surge() -> None:
    ohlcv = generate_synthetic_range_ohlcv(n_bars=260, base_price=100.0, seed=41)
    # Inject an aggressive upside breakout from bar 120 to 180
    surge = np.linspace(1.0, 1.35, 60)
    for col in ("open", "high", "low", "close"):
        ohlcv.iloc[120:180, ohlcv.columns.get_loc(col)] *= surge

    cfg = BreakoutConfig(channel_window=12, roc_window=4, trailing_stop_pct=0.02)
    res_orig = run_breakout_backtest(ohlcv, cfg)
    assert res_orig.metrics.total_trades >= 1

    cutoff = 150
    mut = ohlcv.copy()
    for col in ("open", "high", "low", "close"):
        mut.iloc[cutoff + 1 :, mut.columns.get_loc(col)] *= 0.3
    res_mut = run_breakout_backtest(mut, cfg)

    pd.testing.assert_series_equal(
        res_orig.signals["position"].iloc[: cutoff + 1],
        res_mut.signals["position"].iloc[: cutoff + 1],
    )
    pd.testing.assert_series_equal(
        res_orig.equity_curve.iloc[: cutoff + 1],
        res_mut.equity_curve.iloc[: cutoff + 1],
    )


def test_leader_rotation_has_zero_lookahead_and_rotates_into_winner() -> None:
    prices = generate_synthetic_multi_asset_prices(n_bars=400, seed=29)
    cfg = RotationConfig(fast_lookback=6, slow_lookback=20)
    res_orig = run_rotation_backtest(prices, cfg)
    assert res_orig.metrics.total_trades >= 2
    assert res_orig.metrics.final_equity > 10_000.0

    cutoff = 220
    mut = prices.copy()
    mut.iloc[cutoff + 1 :] *= 0.25
    res_mut = run_rotation_backtest(mut, cfg)

    pd.testing.assert_series_equal(
        res_orig.held_asset.iloc[: cutoff + 1],
        res_mut.held_asset.iloc[: cutoff + 1],
    )
    pd.testing.assert_series_equal(
        res_orig.equity_curve.iloc[: cutoff + 1],
        res_mut.equity_curve.iloc[: cutoff + 1],
    )
