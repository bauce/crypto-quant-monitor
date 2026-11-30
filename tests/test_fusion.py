"""Unit tests for the Fusion V1 multi-factor strategy."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant.backtest.futures_engine import verify_extension_invariance, verify_zero_lookahead
from quant.strategies.fusion import (
    FusionConfig,
    _forecast_score,
    generate_fusion_weights,
    run_fusion_backtest,
)


def _synthetic_universe(n_bars: int = 750, seed: int = 123) -> dict[str, pd.DataFrame]:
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
        volume = rng.lognormal(mean=0.0, sigma=0.5, size=n_bars) * 1000.0
        out[sym] = pd.DataFrame(
            {"open": open_p, "high": high, "low": low, "close": close, "volume": volume},
            index=idx,
        )
    return out


def _fast_cfg(**overrides: object) -> FusionConfig:
    base = dict(
        mom_span=72,
        slow_span=24,
        rev_window=24,
        vol_span=48,
        whale_breakout_span=48,
        perf_window=96,
    )
    base.update(overrides)
    return FusionConfig(**base)


def test_fusion_has_strictly_zero_lookahead_bias() -> None:
    universe = _synthetic_universe(n_bars=700, seed=7)
    cfg = _fast_cfg(use_dynamic_weights=True)
    assert verify_zero_lookahead(lambda d: generate_fusion_weights(d, cfg), universe) is True


def test_fusion_backtest_runs_cleanly_on_synthetic_trends() -> None:
    universe = _synthetic_universe(n_bars=700, seed=99)
    cfg = _fast_cfg()
    res = run_fusion_backtest(universe, cfg)
    assert res.metrics.liquidated is False
    assert res.metrics.final_equity > 0.0
    assert res.metrics.avg_gross_leverage <= cfg.max_gross_leverage + 1e-6


def test_fusion_dynamic_weights_change_blend() -> None:
    universe = _synthetic_universe(n_bars=700, seed=42)
    w_dyn = generate_fusion_weights(universe, _fast_cfg(use_dynamic_weights=True))
    w_static = generate_fusion_weights(universe, _fast_cfg(use_dynamic_weights=False))
    diff = float((w_dyn - w_static).abs().sum().sum())
    assert diff > 1e-6


def test_kalman_filter_is_causal_and_smooths() -> None:
    from quant.strategies.denoise import kalman_filter

    rng = np.random.default_rng(1)
    signal = np.linspace(0.0, 1.0, 200) + rng.normal(0.0, 0.3, size=200)
    level, vel = kalman_filter(signal, q=1e-4, r=0.1)
    # Smoothed level is closer to the true trend than the raw signal.
    true = np.linspace(0.0, 1.0, 200)
    raw_err = float(np.mean((signal - true) ** 2))
    smooth_err = float(np.mean((level - true) ** 2))
    assert smooth_err < raw_err
    # Velocity tracks the positive slope.
    assert float(np.mean(vel[50:])) > 0.0


def test_regime_detects_risk_on_and_risk_off() -> None:
    from quant.strategies.regime import RegimeConfig, detect_regime

    idx = pd.date_range("2026-01-01", periods=900, freq="1h", tz="UTC")
    up = 100.0 * np.exp(np.cumsum(np.full(900, 0.0008)))
    score_up = detect_regime(pd.DataFrame({"BTC": up}, index=idx), RegimeConfig())
    assert float(score_up.iloc[-1]) > 0.0

    dn = 100.0 * np.exp(np.cumsum(np.full(900, -0.0008)))
    score_dn = detect_regime(pd.DataFrame({"BTC": dn}, index=idx), RegimeConfig())
    assert float(score_dn.iloc[-1]) < 0.0


def test_fusion_regime_filter_reduces_gross_in_bear() -> None:
    rng = np.random.default_rng(5)
    idx = pd.date_range("2026-01-01", periods=900, freq="1h", tz="UTC")
    universe: dict[str, pd.DataFrame] = {}
    for sym in ["BTC", "ETH", "SOL", "BNB"]:
        rets = rng.normal(-0.0006, 0.008, size=900)  # bearish drift -> risk-off
        close = 100.0 * np.exp(np.cumsum(rets))
        open_p = np.concatenate([[close[0]], close[:-1]])
        universe[sym] = pd.DataFrame(
            {
                "open": open_p,
                "high": np.maximum(open_p, close) * 1.004,
                "low": np.minimum(open_p, close) * 0.996,
                "close": close,
                "volume": rng.lognormal(0.0, 0.5, size=900) * 1000.0,
            },
            index=idx,
        )
    w_on = generate_fusion_weights(universe, _fast_cfg(use_regime_filter=True))
    w_off = generate_fusion_weights(universe, _fast_cfg(use_regime_filter=False))
    gross_on = float(w_on.abs().sum(axis=1).iloc[-1])
    gross_off = float(w_off.abs().sum(axis=1).iloc[-1])
    assert gross_on < gross_off


def test_forecast_score_survives_late_listing() -> None:
    """Regression: leading NaNs poisoned the Kalman state, killing the factor forever."""
    idx = pd.date_range("2026-01-01", periods=500, freq="1h", tz="UTC")
    rng = np.random.default_rng(3)
    early = pd.Series(100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 500))), index=idx)
    late = pd.Series(np.nan, index=idx)
    late.iloc[200:] = 50.0 * np.exp(np.cumsum(rng.normal(0.001, 0.01, 300)))
    closes = pd.DataFrame({"EARLY": early, "LATE": late})
    out = _forecast_score(closes, _fast_cfg())
    assert out.notna().all().all()
    assert float(out["LATE"].iloc[200:].abs().max()) > 0.0


def test_fusion_weights_extension_invariant() -> None:
    universe = _synthetic_universe(n_bars=800, seed=11)
    cfg = _fast_cfg()
    assert verify_extension_invariance(lambda d: generate_fusion_weights(d, cfg), universe)
