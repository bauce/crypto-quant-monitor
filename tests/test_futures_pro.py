"""Unit tests for the zero-lookahead Futures backtest engine and FuturesPro strategy."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant.backtest.futures_engine import (
    FuturesBacktestConfig,
    run_futures_portfolio_backtest,
    verify_extension_invariance,
    verify_zero_lookahead,
)
from quant.strategies.futures_pro import (
    FuturesProConfig,
    _supertrend_direction,
    generate_futures_pro_weights,
    run_futures_pro_backtest,
)


def _synthetic_futures_universe(n_bars: int = 750, seed: int = 123) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n_bars, freq="1h", tz="UTC")
    out: dict[str, pd.DataFrame] = {}
    for i, sym in enumerate(["BTC", "ETH", "SOL", "BNB"]):
        drift = 0.0005 if i % 2 == 0 else -0.0005
        rets = rng.normal(drift, 0.008, size=n_bars)
        close = 100.0 * np.exp(np.cumsum(rets))
        open_p = np.concatenate([[close[0]], close[:-1]])
        high = np.maximum(open_p, close) * 1.004
        low = np.minimum(open_p, close) * 0.996
        out[sym] = pd.DataFrame(
            {"open": open_p, "high": high, "low": low, "close": close, "volume": 1000.0},
            index=idx,
        )
    return out


def test_futures_pro_has_strictly_zero_lookahead_bias() -> None:
    universe = _synthetic_futures_universe(n_bars=700, seed=7)
    cfg = FuturesProConfig(
        slow_horizons=(72, 144),
        fast_confirm_span=12,
        mid_confirm_span=48,
        donchian_window=96,
        atr_window=24,
        vol_span=48,
        use_dd_throttle=True,
    )
    assert verify_zero_lookahead(lambda d: generate_futures_pro_weights(d, cfg), universe) is True


def test_futures_engine_triggers_intrabar_liquidation() -> None:
    idx = pd.date_range("2026-01-01", periods=5, freq="1h", tz="UTC")
    ohlcv = {
        "BTC": pd.DataFrame(
            {
                "open": [100.0, 100.0, 100.0, 100.0, 100.0],
                "high": [101.0, 101.0, 101.0, 101.0, 101.0],
                # Bar 2 crashes -15% intrabar -> 10x long loses -150% -> liquidated!
                "low": [99.0, 99.0, 85.0, 99.0, 99.0],
                "close": [100.0, 100.0, 98.0, 100.0, 100.0],
                "volume": [1000.0] * 5,
            },
            index=idx,
        )
    }
    weights = pd.DataFrame({"BTC": [10.0, 10.0, 10.0, 10.0, 10.0]}, index=idx)
    res = run_futures_portfolio_backtest(
        ohlcv,
        weights,
        FuturesBacktestConfig(max_gross_leverage=10.0),
    )
    assert res.metrics.liquidated is True
    assert res.metrics.final_equity == 0.0


def test_futures_pro_backtest_runs_cleanly_on_synthetic_trends() -> None:
    universe = _synthetic_futures_universe(n_bars=700, seed=99)
    cfg = FuturesProConfig(
        slow_horizons=(72, 144),
        fast_confirm_span=12,
        mid_confirm_span=48,
        donchian_window=96,
        atr_window=24,
        vol_span=48,
    )
    res = run_futures_pro_backtest(universe, cfg)
    assert res.metrics.liquidated is False
    assert res.metrics.final_equity > 0.0
    assert res.metrics.avg_gross_leverage <= cfg.max_gross_leverage + 1e-6


def test_futures_pro_v5_default_has_strictly_zero_lookahead_bias() -> None:
    universe = _synthetic_futures_universe(n_bars=750, seed=42)
    cfg = FuturesProConfig(
        slow_horizons=(72, 144),
        fast_confirm_span=12,
        mid_confirm_span=48,
        donchian_window=96,
        atr_window=24,
        vol_span=48,
        btc_fast_span=24,
        btc_slow_span=96,
        w_tsmom=0.15,
        w_chandelier=0.15,
        w_supertrend_6h=0.30,
        w_supertrend_8h=0.40,
        use_btc_regime_filter=True,
    )
    assert verify_zero_lookahead(lambda d: generate_futures_pro_weights(d, cfg), universe) is True
    res = run_futures_pro_backtest(universe, cfg)
    assert res.metrics.liquidated is False
    assert res.metrics.avg_gross_leverage > 0.1
    assert res.metrics.avg_gross_leverage <= cfg.max_gross_leverage + 1e-6


def test_futures_pro_zero_lookahead_and_leverage_on_16_coin_universe() -> None:
    rng = np.random.default_rng(77)
    n_bars = 720
    idx = pd.date_range("2026-01-01", periods=n_bars, freq="1h", tz="UTC")
    symbols = [f"COIN{i}" for i in range(15)]
    symbols.insert(0, "BTC")
    universe: dict[str, pd.DataFrame] = {}
    for i, sym in enumerate(symbols):
        drift = 0.0004 if i % 2 == 0 else -0.0003
        rets = rng.normal(drift, 0.009, size=n_bars)
        close = 100.0 * np.exp(np.cumsum(rets))
        open_p = np.concatenate([[close[0]], close[:-1]])
        universe[sym] = pd.DataFrame(
            {
                "open": open_p,
                "high": np.maximum(open_p, close) * 1.004,
                "low": np.minimum(open_p, close) * 0.996,
                "close": close,
                "volume": 1000.0,
            },
            index=idx,
        )

    cfg = FuturesProConfig(
        slow_horizons=(72, 144),
        fast_confirm_span=12,
        mid_confirm_span=48,
        donchian_window=96,
        atr_window=24,
        vol_span=48,
        btc_fast_span=24,
        btc_slow_span=96,
    )
    assert verify_zero_lookahead(lambda d: generate_futures_pro_weights(d, cfg), universe) is True
    res = run_futures_pro_backtest(
        universe,
        cfg,
        FuturesBacktestConfig(taker_fee=0.0002, slippage=0.00005),
    )
    assert res.metrics.liquidated is False
    assert res.metrics.avg_gross_leverage <= cfg.max_gross_leverage + 1e-6


def test_futures_pro_signals_are_extension_invariant() -> None:
    """Appending future bars must never repaint historical weights (no end-anchored state).

    Replaces the old tail-vs-full sliding-window check, which only passed because a
    Supertrend bucket truncation anchored to the dataset END zeroed early-history
    signals and made backtest and live disagree.
    """
    universe = _synthetic_futures_universe(n_bars=1400, seed=55)
    cfg = FuturesProConfig(
        slow_horizons=(72, 144),
        fast_confirm_span=12,
        mid_confirm_span=48,
        donchian_window=96,
        atr_window=24,
        vol_span=48,
        btc_fast_span=24,
        btc_slow_span=96,
    )
    assert verify_extension_invariance(
        lambda d: generate_futures_pro_weights(d, cfg), universe
    )


def test_futures_engine_realistic_frictions_reduce_return_and_track_breakdown() -> None:
    universe = _synthetic_futures_universe(n_bars=700, seed=99)
    cfg = FuturesProConfig(
        slow_horizons=(72, 144),
        fast_confirm_span=12,
        mid_confirm_span=48,
        donchian_window=96,
        atr_window=24,
        vol_span=48,
    )
    w = generate_futures_pro_weights(universe, cfg)
    res_opt = run_futures_portfolio_backtest(
        universe,
        w,
        FuturesBacktestConfig(
            taker_fee=0.0002,
            slippage=0.00005,
            alt_slippage_mult=1.0,
            vol_slippage_k=0.0,
            execution_delay_bps=0.0,
            dynamic_funding=False,
        ),
    )
    res_real = run_futures_portfolio_backtest(
        universe,
        w,
        FuturesBacktestConfig(
            taker_fee=0.0005,
            slippage=0.0003,
            alt_slippage_mult=1.6,
            vol_slippage_k=0.5,
            execution_delay_bps=1.0,
            dynamic_funding=True,
        ),
    )
    assert res_real.metrics.total_fee_drag > 0.0
    assert res_real.metrics.total_slippage_drag > 0.0
    assert res_real.metrics.total_cost_drag > res_opt.metrics.total_cost_drag
    assert res_real.metrics.final_equity < res_opt.metrics.final_equity


def test_supertrend_active_throughout_long_history() -> None:
    """Regression: end-anchored bucket truncation zeroed Supertrend for most bars."""
    universe = _synthetic_futures_universe(n_bars=24 * 90, seed=21)
    direction = _supertrend_direction(universe, FuturesProConfig(), hours=6, mult=5.0)
    first_half = direction.iloc[: len(direction) // 2]
    nonzero_frac = float((first_half != 0.0).to_numpy().mean())
    assert nonzero_frac > 0.3, f"Supertrend inactive on {1 - nonzero_frac:.0%} of first half"


def test_engine_charges_turnover_cost_on_weight_drift() -> None:
    """Constant target weights in a volatile market still pay drift-rebalancing costs."""
    n = 300
    idx = pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC")
    rng = np.random.default_rng(5)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=n)))
    df = pd.DataFrame(
        {
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 1.0,
        },
        index=idx,
    )
    weights = pd.DataFrame({"BTC": np.full(n, 0.5)}, index=idx)
    res = run_futures_portfolio_backtest(
        {"BTC": df},
        weights,
        FuturesBacktestConfig(dynamic_funding=False),
    )
    # Initial entry alone would be 0.5; holding constant-weight positions against
    # 2% hourly vol accumulates materially more real turnover.
    assert res.metrics.total_turnover > 1.0
