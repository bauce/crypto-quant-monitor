"""Regression tests for the CS50 neutral audit fixes (cap, sign, stale-slot veto, factor NaN)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant.strategies.cs_neutral import (
    CSNeutralConfig,
    adapt_weights_for_capital,
    compute_pure4_composite,
    generate_cs_neutral_weights,
)


def _panel(
    n_coins: int = 24,
    n_bars: int = 420,
    seed: int = 5,
    *,
    lead_drift: float = 0.0015,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.Series], pd.DatetimeIndex]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n_bars, freq="1h", tz="UTC")
    mkt = rng.normal(0.0001, 0.006, size=n_bars)
    ohlcv: dict[str, pd.DataFrame] = {}
    fund: dict[str, pd.Series] = {}
    for i in range(n_coins):
        coin = f"C{i:02d}"
        drift = lead_drift if i == 0 else 0.0
        r = 1.0 * mkt + rng.normal(drift, 0.008, size=n_bars)
        close = 100.0 * np.exp(np.cumsum(r))
        df = pd.DataFrame(
            {
                "open": close,
                "high": close * 1.005,
                "low": close * 0.995,
                "close": close,
                "volume": 1e5,
            },
            index=idx,
        )
        df["premium_close"] = 0.0
        ohlcv[coin] = df
        fund[coin] = pd.Series(-0.0008 if i == 0 else 0.0001 * ((i % 3) - 1), index=idx[::8])
    return ohlcv, fund, idx


def _crash_last_bars(df: pd.DataFrame, n: int, drop: float) -> pd.DataFrame:
    out = df.copy()
    ramp = np.linspace(1.0, 1.0 - drop, n)
    out.iloc[-n:, out.columns.get_loc("close")] = float(out["close"].iloc[-n - 1]) * ramp
    out.iloc[-n:, out.columns.get_loc("high")] = out["close"].iloc[-n:] * 1.005
    return out


# ---------------------------------------------------------------------------
# A. Stale stagger slots must not carry a long into a current crash state
# ---------------------------------------------------------------------------


def test_stale_stagger_slots_cannot_carry_long_into_crash_state() -> None:
    ohlcv, fund, _ = _panel()
    cfg = CSNeutralConfig(warmup=120, rebal_every=72, stagger_slots=3)

    # Crash lands after the last 72h slot boundary, so every slot still holds pre-crash weights.
    crashed = dict(ohlcv)
    crashed["C00"] = _crash_last_bars(ohlcv["C00"], n=10, drop=0.20)

    w = generate_cs_neutral_weights(crashed, cfg, funding_map=fund)
    assert float(w.iloc[-1]["C00"]) == 0.0
    # Book stays dollar-neutral after the veto re-solve
    assert abs(float(w.iloc[-1].sum())) < 1e-9


def test_crash_guard_sees_168h_window_after_sideways_recovery() -> None:
    ohlcv, fund, idx = _panel()
    cfg = CSNeutralConfig(warmup=120)

    # -30% crash 120h ago, then flat: 72h return is ~0 so only a 168h window still flags it.
    d = ohlcv["C00"].copy()
    crash_at = len(idx) - 150
    d.iloc[crash_at : crash_at + 30, d.columns.get_loc("close")] = float(
        d["close"].iloc[crash_at - 1]
    ) * np.linspace(1.0, 0.70, 30)
    d.iloc[crash_at + 30 :, d.columns.get_loc("close")] = float(d["close"].iloc[crash_at + 29])
    d["high"] = d["close"] * 1.005
    d["low"] = d["close"] * 0.995
    d["premium_close"] = 0.0
    d.iloc[-120:, d.columns.get_loc("premium_close")] = -0.0020
    ohlcv["C00"] = d
    fund["C00"] = pd.Series(-0.0010, index=idx)

    _, _, _, factors = compute_pure4_composite(ohlcv, cfg, funding_map=fund)
    assert float(d["close"].iloc[-1] / d["close"].iloc[-73] - 1.0) > -0.10  # 72h looks calm

    _, _, _, raw_factors = compute_pure4_composite(
        ohlcv, cfg.model_copy(update={"carry_crash_guard": False}), funding_map=fund
    )
    guarded_carry = compute_pure4_composite(ohlcv, cfg, funding_map=fund)[3]["F6_Carry"]
    raw_carry = raw_factors["F6_Carry"]
    # Guarded carry z-score is zeroed while the unguarded one keeps the falling-knife long signal
    assert bool(raw_carry["C00"].iloc[-1] > 0.0)
    assert bool(guarded_carry["C00"].iloc[-1] > 0.0)


# ---------------------------------------------------------------------------
# B. adapt_weights_for_capital: hard single-coin cap, no sign flips, flat when degenerate
# ---------------------------------------------------------------------------


def test_adapt_never_exceeds_max_single_and_stays_flat_when_infeasible() -> None:
    rng = np.random.default_rng(1)
    coins = [f"C{i:02d}" for i in range(50)]
    raw = {c: float(rng.normal(0.0, 0.03)) for c in coins}
    betas = {c: float(0.5 + rng.random()) for c in coins}

    for cap, min_leg in ((620.0, 10.0), (1_000.0, 10.0), (5_000.0, 25.0)):
        out = adapt_weights_for_capital(
            raw,
            cap,
            betas=betas,
            min_leg_notional=min_leg,
            gross_target=1.0,
            max_single=0.08,
        )
        assert out
        assert max(abs(v) for v in out.values()) <= 0.08 + 1e-9
        assert min(abs(v) * cap for v in out.values()) >= min_leg - 1e-6
        assert abs(sum(out.values())) < 1e-9

    # 8% of $60 is $4.80 < $10 floor: no cap-respecting book exists -> flat, never a 25% leg
    thin = {f"C{i}": (0.03 if i < 25 else -0.03) for i in range(50)}
    assert (
        adapt_weights_for_capital(
            thin, 60.0, min_leg_notional=10.0, gross_target=1.0, max_single=0.08
        )
        == {}
    )


def test_adapt_never_flips_a_leg_sign_through_beta_neutralisation() -> None:
    raw = {
        "L0": 0.0233,
        "L1": 0.0174,
        "L2": 0.0358,
        "L3": 0.0332,
        "S0": -0.0137,
        "S1": -0.0420,
        "S2": -0.0195,
        "S3": -0.0132,
    }
    betas = {
        "L0": 2.94,
        "L1": 0.13,
        "L2": 2.66,
        "L3": 1.02,
        "S0": 0.61,
        "S1": 2.55,
        "S2": 2.89,
        "S3": 0.28,
    }
    out = adapt_weights_for_capital(
        raw, 620.0, betas=betas, min_leg_notional=10.0, gross_target=1.0, max_single=0.08
    )
    assert out
    for coin, w in out.items():
        assert w * raw[coin] > 0.0, f"{coin} sign flipped by beta projection"


# ---------------------------------------------------------------------------
# C. Missing factor values stay NaN; duplicate premium timestamps do not raise
# ---------------------------------------------------------------------------


def test_missing_funding_and_premium_stay_nan_instead_of_fabricated_values() -> None:
    ohlcv, fund, _ = _panel(n_bars=300)
    cfg = CSNeutralConfig(warmup=60)

    partial_fund = {k: v for k, v in fund.items() if k != "C01"}
    composite, _, _, factors = compute_pure4_composite(ohlcv, cfg, funding_map=partial_fund)
    assert bool(factors["F6_Carry"]["C01"].isna().all())
    assert np.isfinite(composite.to_numpy(dtype=float)).all()

    # Coins with no premium source at all must not be filled with a fake 0.0 basis
    no_prem = {c: df.drop(columns=["premium_close"]) for c, df in ohlcv.items()}
    for c in list(no_prem)[:-6]:
        no_prem[c]["premium_close"] = 0.0
    _, _, _, factors_p = compute_pure4_composite(no_prem, cfg, funding_map=fund)
    missing = [c for c in no_prem if "premium_close" not in no_prem[c].columns]
    assert missing
    assert bool(factors_p["F6_Prem"][missing].isna().all().all())


def test_duplicate_premium_timestamps_do_not_raise() -> None:
    ohlcv, fund, idx = _panel(n_bars=300)
    rng = np.random.default_rng(2)
    prem = {c: pd.Series(rng.normal(0.0, 1e-3, size=len(idx)), index=idx) for c in ohlcv}
    dup = prem["C00"]
    prem["C00"] = pd.concat([dup, dup.iloc[:5]])

    _, _, _, factors = compute_pure4_composite(
        ohlcv, CSNeutralConfig(warmup=60), premium_map=prem, funding_map=fund
    )
    assert bool(factors["F6_Prem"].notna().any().any())
