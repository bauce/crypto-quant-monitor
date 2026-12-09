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
    _aligned_tsmom_weights,
    _chandelier_donchian_weights,
    _supertrend_direction,
    _supertrend_tf_weights,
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


def _uptrend_with_intraday_vol_spike() -> dict[str, pd.DataFrame]:
    """Steady uptrend for 600 bars followed by an intra-day vol spike at 03:00-08:00 UTC."""
    n_bars = 700
    idx = pd.date_range("2026-01-01", periods=n_bars, freq="1h", tz="UTC")
    rets = np.full(n_bars, 0.002, dtype=float)
    # Mild oscillation before spike so daily_vol is realistic (~1.2%).
    rets[:600] += np.where(np.arange(600) % 2 == 0, 0.002, -0.0015)
    # Bar 600 is 2026-01-26 00:00 UTC (24h rebalance). Inject spike off-cadence at 603..608,
    # keeping net trend positive so directions stay long without flipping.
    rets[603:609] = [0.06, -0.05, 0.06, -0.05, 0.06, -0.05]
    # Post-spike calm uptrend so target weight wants to expand again off-cadence.
    rets[609:] += np.where(np.arange(n_bars - 609) % 2 == 0, 0.002, -0.0015)

    out: dict[str, pd.DataFrame] = {}
    for sym in ["BTC", "ETH"]:
        close = 100.0 * np.exp(np.cumsum(rets))
        open_p = np.concatenate([[close[0]], close[:-1]])
        high = np.maximum(open_p, close) * 1.002
        low = np.minimum(open_p, close) * 0.998
        out[sym] = pd.DataFrame(
            {"open": open_p, "high": high, "low": low, "close": close, "volume": 1000.0},
            index=idx,
        )
    return out


def test_fast_reduce_channel_derisks_intraday_without_adding_off_cadence() -> None:
    universe = _uptrend_with_intraday_vol_spike()
    common = dict(
        slow_horizons=(72, 144),
        fast_confirm_span=12,
        mid_confirm_span=48,
        donchian_window=96,
        atr_window=24,
        vol_span=48,
        btc_fast_span=24,
        btc_slow_span=96,
        rebalance_every=24,
        turnover_buffer=0.02,
        st_rebalance_buffer=0.02,
    )
    cfg_fast = FuturesProConfig(**common, fast_reduce_every=1)
    cfg_off = FuturesProConfig(**common, fast_reduce_every=0)

    w_fast = generate_futures_pro_weights(universe, cfg_fast)
    w_off = generate_futures_pro_weights(universe, cfg_off)

    # Bar 600 is 00:00 UTC (epoch_hours % 24 == 0); bars 601..623 are strictly intra-day.
    assert w_fast.index[600].hour == 0
    assert w_fast.index[624].hour == 0

    pre_abs = float(w_fast["BTC"].iloc[600])
    assert pre_abs > 0.1
    # fast_reduce_every=0 never ADDS risk off-cadence. A ratcheted protective stop may still
    # cut the position intra-day, so only the upper bound (and the sign) stay strict.
    off_intraday = w_off["BTC"].iloc[601:624].abs().to_numpy()
    assert float(off_intraday.max()) <= pre_abs + 1e-12
    assert float(w_off["BTC"].iloc[624].__abs__()) < pre_abs - 0.01

    # fast_reduce_every=1 shrinks |weight| intra-day (before bar 624).
    fast_intraday = w_fast["BTC"].iloc[601:624].abs().to_numpy()
    assert float(fast_intraday.min()) < pre_abs - 0.01

    # Verify per-sleeve behavior: never open or increase |weight| off-cadence.
    for sleeve_fn in (
        lambda c: _aligned_tsmom_weights(universe, c),
        lambda c: _chandelier_donchian_weights(universe, c),
        lambda c: _supertrend_tf_weights(universe, c, hours=6, mult=c.st_6h_mult),
    ):
        sw_fast = sleeve_fn(cfg_fast)["BTC"].to_numpy()
        sw_off = sleeve_fn(cfg_off)["BTC"].to_numpy()
        # Intra-day spike reduction happened earlier with fast_reduce_every=1 than =0.
        assert np.abs(sw_fast[601:624]).min() < np.abs(sw_fast[600]) - 0.01
        off_abs = np.abs(sw_off[601:624])
        assert float(off_abs.max()) <= abs(float(sw_off[600])) + 1e-12

        # Across post-warmup bars, whenever sign did not change and bar is off 24h cadence,
        # fast_reduce_every=1 never increases |weight|.
        hours = sw_fast.shape[0]
        for t in range(350, hours):
            if w_fast.index[t].hour != 0 and np.sign(sw_fast[t]) == np.sign(sw_fast[t - 1]):
                assert abs(sw_fast[t]) <= abs(sw_fast[t - 1]) + 1e-12

    # TSMOM specifically must also never open a new position from 0 off-cadence.
    tsmom_fast = _aligned_tsmom_weights(universe, cfg_fast)["BTC"].to_numpy()
    for t in range(1, len(tsmom_fast)):
        if w_fast.index[t].hour != 0 and tsmom_fast[t - 1] == 0.0:
            assert tsmom_fast[t] == 0.0


def test_fast_reduce_v5_passes_zero_lookahead_and_extension_invariance() -> None:
    universe = _synthetic_futures_universe(n_bars=1200, seed=314)
    cfg = FuturesProConfig(
        slow_horizons=(72, 144),
        fast_confirm_span=12,
        mid_confirm_span=48,
        donchian_window=96,
        atr_window=24,
        vol_span=48,
        btc_fast_span=24,
        btc_slow_span=96,
        fast_reduce_every=1,
    )
    assert verify_zero_lookahead(lambda d: generate_futures_pro_weights(d, cfg), universe) is True
    assert verify_extension_invariance(
        lambda d: generate_futures_pro_weights(d, cfg), universe
    ) is True
