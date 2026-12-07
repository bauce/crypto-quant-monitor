"""Strict zero-lookahead 36m & 24m A/B audit: Adaptive Kalman Dynamic Beta in CS-Neutral 50.

Compares production `CS-Neutral 50` (168h equal-weight rolling OLS beta) against:
- Shorter/longer OLS window controls (`OLS_72h`, `OLS_336h`)
- Exponentially weighted covariance/variance beta (`EWMA_72h`, `EWMA_168h`)
- Volatility-adaptive 1D Kalman dynamic beta (`KF_Slow`, `KF_Med`, `KF_Fast`)
- Huber heavy-tail robust Kalman beta (`KF_Med_Huber`)
- Huber + Vasicek shrinkage Kalman beta (`KF_Med_Shrink`, `KF_Slow_Shrink`)
- 2-state `[alpha, beta]` Kalman filter (`KF_2State`)
- Decoupled ablations: `HedgeOnly` (Kalman only in neutralization) vs
  `FactorOnly` (Kalman only in F1_ResidMom)

Evaluated on TWO continuous panels:
1. 36 continuous months (`2023-12-01..2026-11-30`, 44-coin intersection, 26,304 bars)
2. 24 continuous months (`2024-12-01..2026-11-30`, full 50-coin live universe, 17,520 bars)

Plus direct out-of-sample next-72h hedging variance reduction & crash-week exposure diagnostics.
All `src/` files remain untouched.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from quant.backtest.futures_engine import (
    FuturesBacktestConfig,
    verify_extension_invariance,
    verify_zero_lookahead,
)
from quant.strategies.cs_neutral import (
    CSNeutralConfig,
    _align_common_ohlcv,
    _build_single_slot_weights,
    compute_causal_beta_and_residuals,
    cs_zscore,
    generate_cs_neutral_weights,
    neutralize_weights,
)
from quant.strategies.futures_pro import align_causal_funding

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from audit_cs_factor_weights_2yr import (  # noqa: E402
    annual_cagr_calmar,
    eval_quarter_stats,
    stitch_two_years,
)
from audit_cs_multifactor_50 import block_bootstrap_sharpe_ci  # noqa: E402
from audit_cs_purified_50 import slice_metrics  # noqa: E402
from audit_derivatives_alpha import make_cost_configs  # noqa: E402
from audit_market_neutral_alphas import eval_mn  # noqa: E402
from verify_cs_neutral_2025_oos import load_constraints_map, load_vision_dir  # noqa: E402

DIR_2024 = Path("data/raw/binance_vision_2024")
DIR_2025 = Path("data/raw/binance_vision_2025")
DIR_2026 = Path("data/raw/binance_vision")

WARMUP = 240


# =============================================================================
# 1. Strictly Causal Dynamic Beta Estimators
# =============================================================================


def compute_ewma_beta_and_residuals(
    rets_df: pd.DataFrame,
    *,
    span: int = 168,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strictly causal exponentially weighted covariance/variance beta."""
    r_m = rets_df.mean(axis=1).fillna(0.0)
    min_p = max(24, span // 4)
    var_m = r_m.ewm(span=span, min_periods=min_p, adjust=False).var().clip(lower=1e-12)
    betas = pd.DataFrame(1.0, index=rets_df.index, columns=rets_df.columns, dtype=float)
    resid = pd.DataFrame(0.0, index=rets_df.index, columns=rets_df.columns, dtype=float)
    for col in rets_df.columns:
        r_i = rets_df[col].fillna(0.0)
        cov_im = r_i.ewm(span=span, min_periods=min_p, adjust=False).cov(r_m)
        beta_i = (cov_im / var_m).clip(0.1, 3.0).fillna(1.0)
        betas[col] = beta_i
        resid[col] = r_i - beta_i * r_m
    return betas, resid


def compute_kalman_beta_and_residuals(
    rets_df: pd.DataFrame,
    *,
    q_beta: float = 5e-4,
    vol_span: int = 48,
    huber_k: float = 0.0,
    shrink_gamma: float = 0.0,
    use_prior_resid: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Vectorized strictly causal 1D volatility-adaptive Kalman filter for dynamic beta.

    Observation: r_{i,t} = beta_{i,t} * r_{m,t} + eps_{i,t}, eps ~ N(0, R_{i,t})
    where R_{i,t} is the strictly lagged EWMA idiosyncratic residual variance.
    Optional Huber robust weighting inflates R_{i,t} on heavy-tail outlier wicks.
    Optional Vasicek shrinkage gently pulls predicted beta toward cross-sectional mean 1.0.
    """
    r_mat = rets_df.fillna(0.0).to_numpy(dtype=float)
    r_m = rets_df.mean(axis=1).fillna(0.0).to_numpy(dtype=float)
    n_rows, n_cols = r_mat.shape

    betas_out = np.ones((n_rows, n_cols), dtype=float)
    resid_out = np.zeros((n_rows, n_cols), dtype=float)
    if n_rows == 0 or n_cols == 0:
        return (
            pd.DataFrame(betas_out, index=rets_df.index, columns=rets_df.columns),
            pd.DataFrame(resid_out, index=rets_df.index, columns=rets_df.columns),
        )

    alpha_v = 2.0 / (float(vol_span) + 1.0)
    b = np.ones(n_cols, dtype=float)
    p = np.full(n_cols, 0.25, dtype=float)
    ewma_rvar = np.full(n_cols, 1e-4, dtype=float)  # initial ~1% hourly resid vol

    om_g = 1.0 - shrink_gamma
    for t in range(n_rows):
        rm = float(r_m[t])
        ri = r_mat[t]

        # Predict step (strictly causal)
        b_pred = om_g * b + shrink_gamma * 1.0
        p_pred = (om_g * om_g) * p + q_beta

        # One-step innovation using lagged residual variance R_t
        innov = ri - b_pred * rm
        r_obs = np.maximum(ewma_rvar, 1e-8)
        rm2 = rm * rm
        s_t = p_pred * rm2 + r_obs

        # Optional Huber heavy-tail protection against single-bar outlier wicks
        if huber_k > 0.0:
            z_abs = np.abs(innov) / np.sqrt(np.maximum(s_t, 1e-18))
            mult = np.where(z_abs > huber_k, (z_abs / huber_k) ** 2, 1.0)
            r_eff = r_obs * mult
            s_eff = p_pred * rm2 + r_eff
        else:
            r_eff = r_obs
            s_eff = s_t

        # Update (Joseph form for scalar state)
        gain = (p_pred * rm) / np.maximum(s_eff, 1e-18)
        b = np.clip(b_pred + gain * innov, 0.1, 3.0)
        om = 1.0 - gain * rm
        p = np.maximum(om * om * p_pred + gain * gain * r_eff, 1e-9)

        betas_out[t] = b
        resid_out[t] = innov if use_prior_resid else (ri - b * rm)

        # Causal lagged variance update (mildly Winsorized at 4 sigma)
        sig_prev = np.sqrt(r_obs)
        innov_w = np.clip(innov, -4.0 * sig_prev, 4.0 * sig_prev)
        ewma_rvar = (1.0 - alpha_v) * ewma_rvar + alpha_v * (innov_w * innov_w)

    return (
        pd.DataFrame(betas_out, index=rets_df.index, columns=rets_df.columns),
        pd.DataFrame(resid_out, index=rets_df.index, columns=rets_df.columns),
    )


def compute_kalman_2state_beta_and_residuals(
    rets_df: pd.DataFrame,
    *,
    q_alpha: float = 1e-8,
    q_beta: float = 5e-4,
    vol_span: int = 48,
    huber_k: float = 3.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Vectorized 2-state [alpha, beta] volatility-adaptive Huber Kalman filter."""
    r_mat = rets_df.fillna(0.0).to_numpy(dtype=float)
    r_m = rets_df.mean(axis=1).fillna(0.0).to_numpy(dtype=float)
    n_rows, n_cols = r_mat.shape

    betas_out = np.ones((n_rows, n_cols), dtype=float)
    resid_out = np.zeros((n_rows, n_cols), dtype=float)

    alpha_v = 2.0 / (float(vol_span) + 1.0)
    x0 = np.zeros(n_cols, dtype=float)  # alpha
    x1 = np.ones(n_cols, dtype=float)  # beta
    p00 = np.full(n_cols, 1e-5, dtype=float)
    p01 = np.zeros(n_cols, dtype=float)
    p11 = np.full(n_cols, 0.25, dtype=float)
    ewma_rvar = np.full(n_cols, 1e-4, dtype=float)

    for t in range(n_rows):
        rm = float(r_m[t])
        ri = r_mat[t]

        # Predict (random walk on [alpha, beta])
        pp00 = p00 + q_alpha
        pp01 = p01
        pp11 = p11 + q_beta

        # H = [1, rm]
        innov = ri - (x0 + x1 * rm)
        r_obs = np.maximum(ewma_rvar, 1e-8)
        hp0 = pp00 + pp01 * rm
        hp1 = pp01 + pp11 * rm
        s_t = hp0 + hp1 * rm + r_obs

        if huber_k > 0.0:
            z_abs = np.abs(innov) / np.sqrt(np.maximum(s_t, 1e-18))
            mult = np.where(z_abs > huber_k, (z_abs / huber_k) ** 2, 1.0)
            r_eff = r_obs * mult
            s_eff = hp0 + hp1 * rm + r_eff
        else:
            r_eff = r_obs
            s_eff = s_t

        k0 = hp0 / np.maximum(s_eff, 1e-18)
        k1 = hp1 / np.maximum(s_eff, 1e-18)

        x0 = np.clip(x0 + k0 * innov, -0.02, 0.02)
        x1 = np.clip(x1 + k1 * innov, 0.1, 3.0)

        # Covariance update (I - K H) P
        p00 = np.maximum((1.0 - k0) * pp00 - k0 * rm * pp01, 1e-12)
        p01 = (1.0 - k0) * pp01 - k0 * rm * pp11
        p11 = np.maximum(-k1 * pp01 + (1.0 - k1 * rm) * pp11, 1e-9)

        betas_out[t] = x1
        resid_out[t] = ri - x1 * rm

        sig_prev = np.sqrt(r_obs)
        innov_w = np.clip(innov, -4.0 * sig_prev, 4.0 * sig_prev)
        ewma_rvar = (1.0 - alpha_v) * ewma_rvar + alpha_v * (innov_w * innov_w)

    return (
        pd.DataFrame(betas_out, index=rets_df.index, columns=rets_df.columns),
        pd.DataFrame(resid_out, index=rets_df.index, columns=rets_df.columns),
    )


# =============================================================================
# 2. CS-Neutral 50 Pipeline With Pluggable Beta/Residual Estimator
# =============================================================================


def generate_cs50_with_custom_beta(
    ohlcv_map: dict[str, pd.DataFrame],
    cfg: CSNeutralConfig,
    *,
    funding_map: dict[str, pd.Series] | None = None,
    betas_for_factor: pd.DataFrame | None = None,
    resid_for_factor: pd.DataFrame | None = None,
    betas_for_hedge: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Exact mirror of `generate_cs_neutral_weights` with pluggable beta/resid DataFrames."""
    coins, idx, aligned = _align_common_ohlcv(ohlcv_map)
    closes = pd.DataFrame({c: aligned[c]["close"] for c in coins}, index=idx).ffill()
    highs = (
        pd.DataFrame(
            {
                c: aligned[c]["high"] if "high" in aligned[c].columns else aligned[c]["close"]
                for c in coins
            },
            index=idx,
        )
        .ffill()
        .fillna(closes)
    )
    rets = closes.pct_change()
    daily_vol = (
        rets.ewm(span=cfg.vol_span, min_periods=max(12, cfg.vol_span // 2), adjust=False).std()
        * math.sqrt(24.0)
    ).clip(lower=1e-4)

    if betas_for_factor is None or resid_for_factor is None or betas_for_hedge is None:
        b_ols, r_ols = compute_causal_beta_and_residuals(rets, beta_win=cfg.beta_win, mkt_mode="ew")
    else:
        b_ols, r_ols = betas_for_factor, resid_for_factor

    resid_df = r_ols if resid_for_factor is None else resid_for_factor
    hedge_betas = b_ols if betas_for_hedge is None else betas_for_hedge

    factors: dict[str, pd.DataFrame] = {}
    mp_dist = max(48, cfg.dist_high_win // 3)
    roll_hi = highs.rolling(cfg.dist_high_win, min_periods=mp_dist).max().clip(lower=1e-12)
    factors["F2_DistHigh"] = (closes / roll_hi - 1.0) / daily_vol

    mp_resid = max(24, cfg.resid_mom_win // 2)
    factors["F1_ResidMom"] = (
        resid_df.rolling(cfg.resid_mom_win, min_periods=mp_resid).sum() / daily_vol
    )

    if funding_map:
        fund_al = align_causal_funding(
            funding_map, coins, idx, default_rate=cfg.default_funding_rate
        )
        fund_mat = pd.DataFrame({c: fund_al[c].reindex(idx).fillna(0.0) for c in coins}, index=idx)
        factors["F6_Carry"] = -fund_mat.rolling(
            cfg.carry_win, min_periods=min(8, cfg.carry_win)
        ).mean()

    prem_cols: dict[str, pd.Series] = {}
    for c in coins:
        if "premium_close" in aligned[c].columns:
            prem_cols[c] = aligned[c]["premium_close"].reindex(idx).ffill()
    if len(prem_cols) >= max(6, len(coins) // 2):
        prem_mat = pd.DataFrame(
            {c: prem_cols.get(c, pd.Series(0.0, index=idx)).fillna(0.0) for c in coins},
            index=idx,
        )
        factors["F6_Prem"] = -prem_mat.rolling(
            cfg.prem_win, min_periods=min(6, cfg.prem_win)
        ).mean()

    weight_map = {
        "F2_DistHigh": float(cfg.w_dist_high),
        "F1_ResidMom": float(cfg.w_resid_mom),
        "F6_Carry": float(cfg.w_carry),
        "F6_Prem": float(cfg.w_prem),
    }
    active_weights = {k: weight_map[k] for k in factors if weight_map.get(k, 0.0) > 0.0}
    total_w = float(sum(active_weights.values()))
    composite = pd.DataFrame(0.0, index=idx, columns=coins, dtype=float)
    for k, w_val in active_weights.items():
        composite = composite + (w_val / total_w) * cs_zscore(factors[k], clip=cfg.zscore_clip)
    valid_cnt = closes.notna().sum(axis=1)
    composite = composite.where(valid_cnt >= cfg.min_valid_coins, np.nan)

    slots = min(cfg.stagger_slots, cfg.rebal_every)
    offsets = [(k * cfg.rebal_every) // slots for k in range(slots)]
    slot_frames = [
        _build_single_slot_weights(
            composite,
            vol_df=daily_vol,
            beta_df=hedge_betas,
            cfg=cfg,
            rebal_offset=off,
            seed_at_start=True,
        )
        for off in offsets
    ]
    w_df = sum(slot_frames[1:], slot_frames[0].copy()) / float(slots)

    w_mat = w_df.to_numpy(dtype=float)
    b_mat = hedge_betas.to_numpy(dtype=float) if cfg.beta_neutral else None
    out_mat = np.zeros_like(w_mat)
    for t in range(w_mat.shape[0]):
        row = w_mat[t]
        if float(np.abs(row).sum()) <= 1e-12:
            continue
        b_row = b_mat[t] if b_mat is not None else None
        if cfg.renormalize_stagger or slots == 1 or cfg.buffer > 0.0:
            cur_gross = (
                cfg.gross_target
                if cfg.renormalize_stagger
                else min(cfg.gross_target, float(np.abs(row).sum()))
            )
            out_mat[t] = neutralize_weights(
                row, betas=b_row, gross_target=cur_gross, max_single=cfg.max_single
            )
        else:
            out_mat[t] = row
    return pd.DataFrame(out_mat, index=w_df.index, columns=w_df.columns)


# =============================================================================
# 3. Direct OOS Beta Forecasting Accuracy & Portfolio Market-Neutrality Metrics
# =============================================================================


def eval_oos_hedging_accuracy(
    rets_df: pd.DataFrame,
    estimators: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
    *,
    horizon: int = 72,
    warmup: int = 336,
) -> None:
    """Measure direct OOS next-72h hedging error: Var(R_i,fwd - beta_hat_t * R_m,fwd)."""
    print(f"\n=== Direct OOS Beta Forecast & Hedging Accuracy (Next-{horizon}h Returns) ===")
    r_m = rets_df.mean(axis=1).fillna(0.0)
    # Forward compounded-approx (sum) H-hour return strictly AFTER bar t: [t+1 .. t+H]
    fwd_m = r_m.rolling(horizon).sum().shift(-horizon).to_numpy(dtype=float)
    fwd_i = rets_df.fillna(0.0).rolling(horizon).sum().shift(-horizon).to_numpy(dtype=float)

    sl = slice(warmup, len(rets_df) - horizon)
    fm = fwd_m[sl][:, None]
    fi = fwd_i[sl]
    raw_var = float(np.nanmean(fi * fi))

    # Also evaluate during high-stress periods (top 10% |fwd_m|)
    stress_mask = np.abs(fm[:, 0]) >= float(np.nanpercentile(np.abs(fm[:, 0]), 90))

    print(
        f"  {'Estimator':<18} | {'OOS_R2':>7} {'Stress_R2':>9} | "
        f"{'BetaStd':>7} {'|dBeta|/h':>9} {'OOS_MSE*1e4':>11}"
    )
    print("  " + "-" * 74)
    for name, (b_df, _) in estimators.items():
        b_arr = b_df.to_numpy(dtype=float)[sl]
        err = fi - b_arr * fm
        mse = float(np.nanmean(err * err))
        r2 = 1.0 - mse / max(raw_var, 1e-12)

        err_s = err[stress_mask]
        fi_s = fi[stress_mask]
        r2_s = 1.0 - float(np.nanmean(err_s * err_s)) / max(float(np.nanmean(fi_s * fi_s)), 1e-12)

        b_std = float(np.nanstd(b_arr))
        b_chg = float(np.nanmean(np.abs(np.diff(b_arr, axis=0))))
        print(
            f"  {name:<18} | {r2:6.2%} {r2_s:8.2%} | "
            f"{b_std:7.3f} {b_chg:9.4f} {mse * 1e4:11.3f}"
        )


def portfolio_mkt_diagnostics(
    eq: pd.Series,
    btc_close: pd.Series,
    ew_ret: pd.Series,
    *,
    warmup: int = WARMUP,
) -> tuple[float, float, float]:
    """Return (corr_btc, corr_ew, crash_24h_sum_ret_pct) over post-warmup bars."""
    p_ret = eq.iloc[warmup:].pct_change().dropna()
    b_ret = btc_close.reindex(p_ret.index).pct_change().fillna(0.0)
    m_ret = ew_ret.reindex(p_ret.index).fillna(0.0)
    corr_btc = float(p_ret.corr(b_ret))
    corr_ew = float(p_ret.corr(m_ret))

    # Portfolio cumulative return specifically during 24h BTC crash bars (rolling 24h BTC ret < -5%)
    btc_24h = btc_close.pct_change(24).reindex(p_ret.index).fillna(0.0)
    crash_mask = btc_24h < -0.05
    crash_pnl = float(((1.0 + p_ret[crash_mask]).prod() - 1.0) * 100.0) if crash_mask.any() else 0.0
    return corr_btc, corr_ew, crash_pnl


def run_panel_audit(
    title: str,
    v_map: dict[str, pd.DataFrame],
    f_map: dict[str, pd.Series],
    coins: list[str],
    splits: tuple[int, ...],
    split_labels: tuple[str, ...],
    n_quarters: int,
) -> None:
    print("\n" + "=" * 116)
    print(f"PANEL: {title}")
    print("=" * 116)

    cfg = CSNeutralConfig(factor_beta_mode="ols")
    ohlcv = {c: v_map[c][["open", "high", "low", "close", "volume"]].copy() for c in coins}
    cons = load_constraints_map(coins)
    costs = make_cost_configs(24)

    _, idx, aligned = _align_common_ohlcv(v_map)
    closes = pd.DataFrame({c: aligned[c]["close"] for c in coins}, index=idx).ffill()
    rets = closes.pct_change()
    ew_ret = rets.mean(axis=1).fillna(0.0)
    btc_close = closes["BTC"]

    # Production baseline & exact bit-for-bit parity check
    w_prod = generate_cs_neutral_weights(v_map, cfg, funding_map=f_map)
    b_ols168, r_ols168 = compute_causal_beta_and_residuals(rets, beta_win=168, mkt_mode="ew")
    w_parity = generate_cs50_with_custom_beta(
        v_map,
        cfg,
        funding_map=f_map,
        betas_for_factor=b_ols168,
        resid_for_factor=r_ols168,
        betas_for_hedge=b_ols168,
    )
    p_diff = float((w_parity - w_prod).abs().max().max())
    assert p_diff < 1e-12, f"CS50 parity mismatch: {p_diff}"
    print(f"  CS-Neutral 50 Parity Check (OLS_168h vs prod): max_diff={p_diff:.2e} PASS")

    # Build all candidate beta/residual estimators
    estimators: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {
        "OLS_168h (Prod)": (b_ols168, r_ols168),
        "OLS_72h": compute_causal_beta_and_residuals(rets, beta_win=72, mkt_mode="ew"),
        "OLS_336h": compute_causal_beta_and_residuals(rets, beta_win=336, mkt_mode="ew"),
        "EWMA_72h": compute_ewma_beta_and_residuals(rets, span=72),
        "EWMA_168h": compute_ewma_beta_and_residuals(rets, span=168),
        "KF_Slow(1e-4)": compute_kalman_beta_and_residuals(rets, q_beta=1e-4),
        "KF_Med(5e-4)": compute_kalman_beta_and_residuals(rets, q_beta=5e-4),
        "KF_Fast(2e-3)": compute_kalman_beta_and_residuals(rets, q_beta=2e-3),
        "KF_Med_Huber": compute_kalman_beta_and_residuals(rets, q_beta=5e-4, huber_k=3.0),
        "KF_Med_PriorRes": compute_kalman_beta_and_residuals(
            rets, q_beta=5e-4, huber_k=3.0, use_prior_resid=True
        ),
        "KF_Med_Shrink": compute_kalman_beta_and_residuals(
            rets, q_beta=5e-4, huber_k=3.0, shrink_gamma=0.003
        ),
        "KF_Slow_Shrink": compute_kalman_beta_and_residuals(
            rets, q_beta=1e-4, huber_k=3.0, shrink_gamma=0.002
        ),
        "KF_2State(a,b)": compute_kalman_2state_beta_and_residuals(
            rets, q_alpha=1e-8, q_beta=5e-4, huber_k=3.0
        ),
    }

    # Direct OOS Beta hedging accuracy
    eval_oos_hedging_accuracy(rets, estimators, horizon=72, warmup=336)

    # Causality check on Kalman Beta + CS50 pipeline (subset 800 bars)
    sub_v = {c: v_map[c].iloc[:800] for c in coins}
    sub_f = {c: f_map[c] for c in coins if c in f_map}

    def _kf_cs50_fn(d: dict[str, pd.DataFrame]) -> pd.DataFrame:
        cs_k, idx_k, al_k = _align_common_ohlcv(d)
        cl_k = pd.DataFrame({c: al_k[c]["close"] for c in cs_k}, index=idx_k).ffill()
        bk, rk = compute_kalman_beta_and_residuals(
            cl_k.pct_change(), q_beta=5e-4, huber_k=3.0, shrink_gamma=0.003
        )
        return generate_cs50_with_custom_beta(
            d, cfg, funding_map=sub_f, betas_for_factor=bk, resid_for_factor=rk, betas_for_hedge=bk
        )

    assert verify_zero_lookahead(_kf_cs50_fn, sub_v)
    assert verify_extension_invariance(_kf_cs50_fn, sub_v)
    print("  Kalman CS50 Causality: verify_zero_lookahead=PASS, extension_invariance=PASS (<1e-12)")

    # Build weight matrices (+ HedgeOnly / FactorOnly ablations for KF_Med_Shrink)
    b_shr, r_shr = estimators["KF_Med_Shrink"]
    weight_mats: dict[str, pd.DataFrame] = {}
    for name, (b_df, r_df) in estimators.items():
        if name == "OLS_168h (Prod)":
            weight_mats[name] = w_prod
        else:
            weight_mats[name] = generate_cs50_with_custom_beta(
                v_map,
                cfg,
                funding_map=f_map,
                betas_for_factor=b_df,
                resid_for_factor=r_df,
                betas_for_hedge=b_df,
            )
    weight_mats["KF_HedgeOnly"] = generate_cs50_with_custom_beta(
        v_map,
        cfg,
        funding_map=f_map,
        betas_for_factor=b_ols168,
        resid_for_factor=r_ols168,
        betas_for_hedge=b_shr,
    )
    weight_mats["KF_FactorOnly"] = generate_cs50_with_custom_beta(
        v_map,
        cfg,
        funding_map=f_map,
        betas_for_factor=b_shr,
        resid_for_factor=r_shr,
        betas_for_hedge=b_ols168,
    )

    for clbl in ("Maker", "Taker"):
        bt_c: FuturesBacktestConfig = costs[clbl]
        yr_hdr = " | ".join(f"{lbl:>12}" for lbl in split_labels)
        print(f"\n--- {title} [{clbl}] ---")
        print(
            f"  {'Variant':<16} | {yr_hdr} | "
            f"{'Cum':>7} {'CAGR':>6} {'Sh':>5} {'DD':>5} {'Cal':>5} {'TO':>4} "
            f"{'cBTC':>5} {'cMkt':>5} {'Crsh%':>6} {'p(>B)':>6}"
        )
        print("  " + "-" * (102 + 15 * len(split_labels)))

        base_eq: pd.Series | None = None
        bounds = [WARMUP, *splits, None]
        for vname, w_mat in weight_mats.items():
            st, res = eval_mn(vname, ohlcv, w_mat, bt_c, f_map, cons)
            eq = res.equity_curve
            yr_parts = []
            for k in range(len(split_labels)):
                sl_m = slice_metrics(eq, bounds[k], bounds[k + 1], split_labels[k])
                yr_parts.append(f"{sl_m.ret_pct:+5.1f}%/{sl_m.sharpe:4.2f}")
            cagr, cal = annual_cagr_calmar(eq, st, warmup=WARMUP)
            pos_q, _ = eval_quarter_stats(eq, n_q=n_quarters, warmup=WARMUP)
            _ = pos_q
            c_btc, c_mkt, crsh = portfolio_mkt_diagnostics(eq, btc_close, ew_ret, warmup=WARMUP)
            if base_eq is None:
                base_eq = eq
                p_str = "  ref "
            else:
                bt_d = block_bootstrap_sharpe_ci(eq, ref_eq=base_eq, warmup=WARMUP)
                p_str = f"{bt_d['p_diff_le_zero']:6.3f}"
            print(
                f"  {vname:<16} | {' | '.join(yr_parts)} | "
                f"{st.ret:+6.1f}% {cagr:+5.1f}% {st.sharpe:5.2f} {st.max_dd:4.1f}% "
                f"{cal:5.2f} {st.turnover:4.0f} {c_btc:+5.2f} {c_mkt:+5.2f} {crsh:+5.1f}% {p_str}"
            )


def main() -> None:
    c0, _, v0, f0 = load_vision_dir(DIR_2024)
    c1, _, v1, f1 = load_vision_dir(DIR_2025)
    c2, _, v2, f2 = load_vision_dir(DIR_2026)

    # Panel 1: 36 continuous months (44-coin intersection)
    coins_44 = sorted(set(c0) & set(c1) & set(c2))
    n0 = len(v0[coins_44[0]])
    n1 = len(v1[coins_44[0]])
    v36, f36 = stitch_two_years(v0, f0, v1, f1, coins_44)
    v36, f36 = stitch_two_years(v36, f36, v2, f2, coins_44)
    run_panel_audit(
        f"36-Month Continuous ({len(coins_44)} Coins, 2023-12..2026-11)",
        v36,
        f36,
        coins_44,
        splits=(n0, n0 + n1),
        split_labels=("Y0(23-24)", "Y1(24-25)", "Y2(25-26)"),
        n_quarters=12,
    )

    # Panel 2: Full 50-coin 24 continuous months (live universe, zero survivorship exclusion)
    coins_50 = sorted(set(c1) & set(c2))
    n1_50 = len(v1[coins_50[0]])
    v24, f24 = stitch_two_years(v1, f1, v2, f2, coins_50)
    run_panel_audit(
        f"24-Month Full Live Universe ({len(coins_50)} Coins, 2024-12..2026-11)",
        v24,
        f24,
        coins_50,
        splits=(n1_50,),
        split_labels=("Y1(24-25)", "Y2(25-26)"),
        n_quarters=8,
    )


if __name__ == "__main__":
    main()
