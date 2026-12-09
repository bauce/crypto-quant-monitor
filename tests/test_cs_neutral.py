"""Unit tests for `quant.strategies.cs_neutral`."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant.backtest.futures_engine import verify_extension_invariance, verify_zero_lookahead
from quant.strategies.cs_neutral import (
    CSNeutralConfig,
    adapt_weights_for_capital,
    compute_causal_beta_and_residuals,
    compute_kalman_beta_and_residuals,
    compute_live_cs_neutral_targets,
    generate_cs_neutral_weights,
)


def _make_synthetic_panel(
    n_coins: int = 30,
    n_bars: int = 600,
    seed: int = 7,
    *,
    with_premium_col: bool = True,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.Series]]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n_bars, freq="1h", tz="UTC")
    mkt = rng.normal(0.0001, 0.006, size=n_bars)

    ohlcv_map: dict[str, pd.DataFrame] = {}
    funding_map: dict[str, pd.Series] = {}

    for i in range(n_coins):
        coin = f"COIN{i:02d}"
        beta_true = 0.6 + 1.0 * (i / max(1, n_coins - 1))
        drift = 0.00025 * ((i % 7) - 3)
        eps = rng.normal(drift, 0.008, size=n_bars)
        r = beta_true * mkt + eps
        close = 100.0 * np.exp(np.cumsum(r))
        high = close * (1.0 + np.abs(rng.normal(0.003, 0.002, size=n_bars)))
        low = close * (1.0 - np.abs(rng.normal(0.003, 0.002, size=n_bars)))
        open_p = np.roll(close, 1)
        open_p[0] = 100.0
        vol = rng.uniform(1e5, 5e6, size=n_bars)

        df = pd.DataFrame(
            {
                "open": open_p,
                "high": high,
                "low": low,
                "close": close,
                "volume": vol,
            },
            index=idx,
        )
        if with_premium_col:
            df["premium_close"] = rng.normal(0.0002 * ((i % 5) - 2), 0.0005, size=n_bars)
        ohlcv_map[coin] = df

        f_idx = idx[::8]
        f_vals = rng.normal(0.0001 * ((i % 4) - 1), 0.00015, size=len(f_idx))
        funding_map[coin] = pd.Series(f_vals, index=f_idx)

    return ohlcv_map, funding_map


def test_zero_lookahead_and_extension_invariance_single_and_stagger3() -> None:
    ohlcv_map, funding_map = _make_synthetic_panel()

    for slots in (1, 3):
        cfg = CSNeutralConfig(stagger_slots=slots, warmup=120, rebal_every=72)

        def _sig_fn(sub: dict[str, pd.DataFrame], *, _cfg: CSNeutralConfig = cfg) -> pd.DataFrame:
            return generate_cs_neutral_weights(sub, _cfg, funding_map=funding_map)

        assert verify_zero_lookahead(_sig_fn, ohlcv_map, cutoff_ratio=0.65)
        assert verify_extension_invariance(_sig_fn, ohlcv_map, cut_fracs=(0.55, 0.75, 0.9))


def test_three_way_future_mutation_invariance() -> None:
    ohlcv_map, funding_map = _make_synthetic_panel()
    cfg = CSNeutralConfig(stagger_slots=3, renormalize_stagger=True, warmup=120)
    w_full = generate_cs_neutral_weights(ohlcv_map, cfg, funding_map=funding_map)

    cutoff = 400
    cut_ts = w_full.index[cutoff]
    ohlcv_mut: dict[str, pd.DataFrame] = {}
    for c, df in ohlcv_map.items():
        d2 = df.copy()
        after = d2.index > cut_ts
        d2.loc[after, ["open", "high", "low", "close", "volume"]] *= 2.4
        d2.loc[after, "premium_close"] = -d2.loc[after, "premium_close"] * 6.0
        ohlcv_mut[c] = d2
    fund_mut = {c: s.where(s.index <= cut_ts, -s * 5.0) for c, s in funding_map.items()}

    w_mut = generate_cs_neutral_weights(ohlcv_mut, cfg, funding_map=fund_mut)
    pd.testing.assert_frame_equal(
        w_full.iloc[: cutoff + 1], w_mut.iloc[: cutoff + 1], rtol=1e-10, atol=1e-12
    )


def test_neutrality_and_caps_invariants() -> None:
    ohlcv_map, funding_map = _make_synthetic_panel()
    closes = pd.DataFrame({c: df["close"] for c, df in ohlcv_map.items()})
    betas, _ = compute_causal_beta_and_residuals(closes.pct_change(), beta_win=168)

    for renorm in (False, True):
        cfg = CSNeutralConfig(
            stagger_slots=3,
            renormalize_stagger=renorm,
            warmup=120,
            max_single=0.08,
            gross_target=1.0,
        )
        w = generate_cs_neutral_weights(ohlcv_map, cfg, funding_map=funding_map)
        post = w.iloc[cfg.warmup :]
        assert (post.abs().sum(axis=1) > 0.25).all()
        assert (post.sum(axis=1).abs() < 1e-6).all()
        assert (post.abs().max(axis=1) <= cfg.max_single + 1e-6).all()
        assert (post.abs().sum(axis=1) <= cfg.gross_target * 1.05).all()

        # Beta neutrality: sum(w * (beta - mean(beta))) should be near zero
        b_post = betas.reindex(columns=post.columns).iloc[cfg.warmup :]
        b_centered = b_post.sub(b_post.mean(axis=1), axis=0)
        net_beta_exp = (post * b_centered).sum(axis=1).abs()
        assert (net_beta_exp < 0.02).all()


def test_graceful_degradation_missing_data_and_small_universe() -> None:
    ohlcv_map, funding_map = _make_synthetic_panel(n_coins=25, n_bars=400)
    # 50% NaNs on premium_close for some coins + short NaN price gap
    ohlcv_map["COIN00"].loc[ohlcv_map["COIN00"].index[:200], "premium_close"] = np.nan
    ohlcv_map["COIN01"].loc[ohlcv_map["COIN01"].index[150:155], "close"] = np.nan

    cfg = CSNeutralConfig(warmup=120, min_valid_coins=20)
    w_no_fund = generate_cs_neutral_weights(ohlcv_map, cfg, funding_map=None)
    assert not w_no_fund.isna().any().any()
    assert (w_no_fund.iloc[cfg.warmup :].abs().sum(axis=1) > 0.2).all()

    # Fewer coins than min_valid_coins returns zero weights safely
    small_map = dict(list(ohlcv_map.items())[:10])
    w_small = generate_cs_neutral_weights(small_map, cfg, funding_map=funding_map)
    assert float(w_small.abs().sum().sum()) == 0.0


def test_adapt_weights_for_capital_small_and_large_accounts() -> None:
    assert adapt_weights_for_capital({"BTC": 0.05, "ETH": -0.05}, 0.0) == {}

    ohlcv_map, funding_map = _make_synthetic_panel(n_coins=30, n_bars=400)
    cfg = CSNeutralConfig(stagger_slots=3, warmup=120)
    w_df = generate_cs_neutral_weights(ohlcv_map, cfg, funding_map=funding_map)
    raw_row = {str(c): float(w_df.iloc[-1][c]) for c in w_df.columns}

    for cap in (500.0, 1_000.0, 5_000.0):
        adapted = adapt_weights_for_capital(raw_row, cap, min_leg_notional=25.0)
        assert adapted
        notionals = [abs(v) * cap for v in adapted.values()]
        assert min(notionals) >= 20.0
        assert abs(sum(adapted.values())) < 1e-4
        assert any(v > 0 for v in adapted.values())
        assert any(v < 0 for v in adapted.values())


def test_compute_live_cs_neutral_targets_format() -> None:
    ohlcv_map, funding_map = _make_synthetic_panel(n_coins=30, n_bars=400)
    cfg = CSNeutralConfig(stagger_slots=3, warmup=120)
    targets, meta = compute_live_cs_neutral_targets(
        ohlcv_map, cfg, funding_map=funding_map, allocated_capital=2_000.0, symbol_suffix="/USDT"
    )
    assert targets
    assert all(k.endswith("/USDT") for k in targets)
    assert all(np.isfinite(v) for v in targets.values())
    assert meta["reason"] == "ok"
    assert int(meta["valid_coins"]) == 30
    assert abs(float(meta["net_dollar"])) < 1e-4
    assert int(meta["active_longs"]) > 0
    assert int(meta["active_shorts"]) > 0


def test_custom_factor_weights_and_zero_weight_drop() -> None:
    ohlcv_map, funding_map = _make_synthetic_panel(n_coins=30, n_bars=600)

    cfg_eq_q = CSNeutralConfig(
        w_dist_high=0.25, w_resid_mom=0.25, w_carry=0.25, w_prem=0.25, warmup=120
    )
    cfg_eq_one = CSNeutralConfig(
        w_dist_high=1.0, w_resid_mom=1.0, w_carry=1.0, w_prem=1.0, warmup=120
    )
    w_q = generate_cs_neutral_weights(ohlcv_map, cfg_eq_q, funding_map=funding_map)
    w_one = generate_cs_neutral_weights(ohlcv_map, cfg_eq_one, funding_map=funding_map)
    pd.testing.assert_frame_equal(w_q, w_one, rtol=1e-10, atol=1e-12)

    cfg_carry = CSNeutralConfig(
        w_dist_high=0.20, w_resid_mom=0.0, w_carry=0.60, w_prem=0.20, warmup=120
    )
    targets, meta = compute_live_cs_neutral_targets(
        ohlcv_map, cfg_carry, funding_map=funding_map
    )
    assert targets
    assert "F1_ResidMom" not in meta["active_factors"]
    assert set(meta["active_factors"]) == {"F2_DistHigh", "F6_Carry", "F6_Prem"}
    assert meta["active_weights"] == {"F2_DistHigh": 0.2, "F6_Carry": 0.6, "F6_Prem": 0.2}

    def _sig_fn(sub: dict[str, pd.DataFrame]) -> pd.DataFrame:
        return generate_cs_neutral_weights(sub, cfg_carry, funding_map=funding_map)

    assert verify_zero_lookahead(_sig_fn, ohlcv_map, cutoff_ratio=0.65)
    assert verify_extension_invariance(_sig_fn, ohlcv_map, cut_fracs=(0.6, 0.8))


def test_live_rolling_window_slide_invariance_and_betas_exposed() -> None:
    ohlcv_map, funding_map = _make_synthetic_panel(n_coins=30, n_bars=780, seed=11)
    cfg = CSNeutralConfig(stagger_slots=3, rebal_every=72, warmup=240, buffer=0.02)

    sub_a = {c: df.iloc[10:730] for c, df in ohlcv_map.items()}
    sub_b = {c: df.iloc[11:731] for c, df in ohlcv_map.items()}
    targets_a, meta_a = compute_live_cs_neutral_targets(
        sub_a, cfg, funding_map=funding_map, symbol_suffix="/USDT"
    )
    targets_b, meta_b = compute_live_cs_neutral_targets(
        sub_b, cfg, funding_map=funding_map, symbol_suffix="/USDT"
    )

    assert isinstance(meta_a.get("betas"), dict)
    assert len(meta_a["betas"]) == 30
    assert all(np.isfinite(float(v)) for v in meta_a["betas"].values())

    # Shifting window by 1h off a 24h slot boundary must not trigger false rebalance churn
    max_diff = max(
        abs(targets_a.get(k, 0.0) - targets_b.get(k, 0.0))
        for k in (set(targets_a) | set(targets_b))
    )
    assert max_diff < 0.005

    # Slot-anchored start in compute_live_cs_neutral_targets makes front-window trimming identical
    sub_11_same_end = {c: df.iloc[11:730] for c, df in ohlcv_map.items()}
    targets_same_end, _ = compute_live_cs_neutral_targets(
        sub_11_same_end, cfg, funding_map=funding_map, symbol_suffix="/USDT"
    )
    anchor_diff = max(
        abs(targets_a.get(k, 0.0) - targets_same_end.get(k, 0.0))
        for k in (set(targets_a) | set(targets_same_end))
    )
    assert anchor_diff < 1e-4


def test_kalman_factor_beta_causality_huber_robustness_and_ols_parity() -> None:
    ohlcv_map, funding_map = _make_synthetic_panel(n_coins=30, n_bars=600, seed=19)
    closes = pd.DataFrame({c: df["close"] for c, df in ohlcv_map.items()})
    rets = closes.pct_change()

    # 1. Huber outlier resistance: a freak 30% single-bar wick on COIN00 must move beta much less
    rets_wick = rets.copy()
    rets_wick.iloc[300, 0] = 0.30
    rets_wick.iloc[300, 1:] = 0.02
    b_no_huber, _ = compute_kalman_beta_and_residuals(rets_wick, q_beta=5e-4, huber_k=0.0)
    b_huber, _ = compute_kalman_beta_and_residuals(rets_wick, q_beta=5e-4, huber_k=3.0)
    jump_no_huber = abs(float(b_no_huber.iloc[300, 0] - b_no_huber.iloc[299, 0]))
    jump_huber = abs(float(b_huber.iloc[300, 0] - b_huber.iloc[299, 0]))
    assert jump_huber < jump_no_huber * 0.35

    # 2. Kalman & OLS factor modes both pass causality and keep hedge betas identical
    cfg_kf = CSNeutralConfig(factor_beta_mode="kalman", warmup=120)
    cfg_ols = CSNeutralConfig(factor_beta_mode="ols", warmup=120)
    assert CSNeutralConfig().factor_beta_mode == "kalman"

    for cfg in (cfg_kf, cfg_ols):
        def _sig_fn(sub: dict[str, pd.DataFrame], *, _c: CSNeutralConfig = cfg) -> pd.DataFrame:
            return generate_cs_neutral_weights(sub, _c, funding_map=funding_map)

        assert verify_zero_lookahead(_sig_fn, ohlcv_map, cutoff_ratio=0.65)
        assert verify_extension_invariance(_sig_fn, ohlcv_map, cut_fracs=(0.6, 0.8))

    t_kf, m_kf = compute_live_cs_neutral_targets(ohlcv_map, cfg_kf, funding_map=funding_map)
    t_ols, m_ols = compute_live_cs_neutral_targets(ohlcv_map, cfg_ols, funding_map=funding_map)
    assert m_kf["factor_beta_mode"] == "kalman"
    assert m_ols["factor_beta_mode"] == "ols"
    assert m_kf["betas"] == m_ols["betas"]
    assert t_kf != t_ols


def test_carry_crash_and_squeeze_guard_prevents_catching_falling_knives() -> None:
    ohlcv_map, funding_map = _make_synthetic_panel(n_coins=24, n_bars=400, seed=42)
    idx = next(iter(ohlcv_map.values())).index

    # COIN00 crashes -25% over the last 72h while shorts push funding & basis deeply negative
    # (classic falling-knife Carry trap like ALGO/USDT).
    crash_df = ohlcv_map["COIN00"].copy()
    ramp_down = np.linspace(1.0, 0.72, 72)
    crash_df.iloc[-72:, crash_df.columns.get_loc("close")] = (
        float(crash_df["close"].iloc[-73]) * ramp_down
    )
    crash_df.iloc[-72:, crash_df.columns.get_loc("high")] = crash_df["close"].iloc[-72:] * 1.01
    crash_df.iloc[-72:, crash_df.columns.get_loc("low")] = crash_df["close"].iloc[-72:] * 0.99
    crash_df["premium_close"] = 0.0
    crash_df.iloc[-72:, crash_df.columns.get_loc("premium_close")] = -0.0020
    ohlcv_map["COIN00"] = crash_df
    funding_map["COIN00"] = pd.Series(-0.0010, index=idx)

    # COIN01 surges +25% over the last 72h with extreme positive funding & basis (squeeze trap).
    squeeze_df = ohlcv_map["COIN01"].copy()
    ramp_up = np.linspace(1.0, 1.30, 72)
    squeeze_df.iloc[-72:, squeeze_df.columns.get_loc("close")] = (
        float(squeeze_df["close"].iloc[-73]) * ramp_up
    )
    squeeze_df.iloc[-72:, squeeze_df.columns.get_loc("high")] = (
        squeeze_df["close"].iloc[-72:] * 1.01
    )
    squeeze_df.iloc[-72:, squeeze_df.columns.get_loc("low")] = squeeze_df["close"].iloc[-72:] * 0.99
    squeeze_df["premium_close"] = 0.0
    squeeze_df.iloc[-72:, squeeze_df.columns.get_loc("premium_close")] = 0.0020
    ohlcv_map["COIN01"] = squeeze_df
    funding_map["COIN01"] = pd.Series(0.0010, index=idx)

    cfg_guarded = CSNeutralConfig(warmup=120, carry_crash_guard=True)
    targets_g, meta_g = compute_live_cs_neutral_targets(
        ohlcv_map, cfg_guarded, funding_map=funding_map, symbol_suffix=""
    )
    assert meta_g["carry_crash_guard"] is True
    assert abs(float(meta_g["leg_hard_stop_pct"]) - 0.10) < 1e-6
    assert targets_g.get("COIN00", 0.0) <= 0.0
    assert targets_g.get("COIN01", 0.0) >= 0.0

    # Zero-lookahead causality holds with carry_crash_guard enabled
    assert verify_zero_lookahead(
        lambda sub: generate_cs_neutral_weights(sub, cfg_guarded, funding_map=funding_map),
        ohlcv_map,
        cutoff_ratio=0.70,
    )


def test_crash_guard_trend_stops_short_chasing_crashed_coin() -> None:
    """A crashed coin must not keep drawing fresh shorts from F2/F1 into its bounce.

    Regression for the ALGO-style live loss: momentum/distance factors kept shorting
    a coin that had already crashed, with no carry signal to stop them."""
    ohlcv_map, funding_map = _make_synthetic_panel(n_coins=24, n_bars=400, seed=42)

    # COIN00 crashes -25% over the last 72h.
    crash_df = ohlcv_map["COIN00"].copy()
    ramp_down = np.linspace(1.0, 0.72, 72)
    crash_df.iloc[-72:, crash_df.columns.get_loc("close")] = (
        float(crash_df["close"].iloc[-73]) * ramp_down
    )
    crash_df.iloc[-72:, crash_df.columns.get_loc("high")] = crash_df["close"].iloc[-72:] * 1.01
    crash_df.iloc[-72:, crash_df.columns.get_loc("low")] = crash_df["close"].iloc[-72:] * 0.99
    ohlcv_map["COIN00"] = crash_df

    cfg_on = CSNeutralConfig(warmup=120, crash_guard_trend=True)
    cfg_off = CSNeutralConfig(warmup=120, crash_guard_trend=False)
    t_on, _ = compute_live_cs_neutral_targets(
        ohlcv_map, cfg_on, funding_map=funding_map, symbol_suffix=""
    )
    t_off, _ = compute_live_cs_neutral_targets(
        ohlcv_map, cfg_off, funding_map=funding_map, symbol_suffix=""
    )

    # With the trend guard on, the crashed coin's short is materially reduced
    # (the residual weight comes from cross-sectional neutralization, not from
    # chasing the crash).
    w_on = t_on.get("COIN00", 0.0)
    w_off = t_off.get("COIN00", 0.0)
    assert abs(w_on) < abs(w_off) * 0.6
