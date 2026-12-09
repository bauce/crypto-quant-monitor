"""Cross-sectional beta-neutral multi-factor strategy (`Pure4_Core`).

Combines four strictly causal 1h cross-sectional signals across a broad perpetual
futures universe (~50 liquid USDT-M contracts):
  1. `F2_DistHigh`: 168h volatility-scaled distance to rolling high (breakout strength)
  2. `F1_ResidMom`: 72h market-residual momentum vs equal-weight universe (idiosyncratic trend)
  3. `F6_Carry`: 72h negated smoothed 8h funding rate (crowded-long funding fade)
  4. `F6_Prem`: 72h negated smoothed perp mark-index premium (crowded-basis fade)

Supports staggered multi-slot rebalancing (`stagger_slots=3` across offsets 0/24/48h for
a 72h rebalance period) to smooth UTC-clock timing variance and reduce daily turnover, as
well as capital-aware leg pruning so live accounts below full 50-coin diversification still
satisfy Binance `MIN_NOTIONAL` limits.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from quant.strategies.futures_pro import align_causal_funding

CS_NEUTRAL_50_COINS: tuple[str, ...] = (
    "1000PEPE",
    "1000SHIB",
    "AAVE",
    "ADA",
    "ALGO",
    "APT",
    "ARB",
    "ATOM",
    "AVAX",
    "AXS",
    "BCH",
    "BNB",
    "BTC",
    "CRV",
    "DOGE",
    "DOT",
    "DYDX",
    "ENA",
    "ETC",
    "ETH",
    "FIL",
    "GRT",
    "HBAR",
    "ICP",
    "IMX",
    "INJ",
    "JUP",
    "LDO",
    "LINK",
    "LTC",
    "NEAR",
    "ONDO",
    "OP",
    "ORDI",
    "PENDLE",
    "SAND",
    "SEI",
    "SOL",
    "STX",
    "SUI",
    "TAO",
    "TIA",
    "TON",
    "TRX",
    "UNI",
    "VET",
    "WIF",
    "WLD",
    "XLM",
    "XRP",
)


class CSNeutralConfig(BaseModel):
    """Configuration for the 50-coin beta-neutral cross-sectional multi-factor strategy."""

    dist_high_win: int = Field(default=168, ge=24)
    resid_mom_win: int = Field(default=72, ge=12)
    carry_win: int = Field(default=72, ge=8)
    prem_win: int = Field(default=72, ge=6)
    w_dist_high: float = Field(default=0.25, ge=0.0)
    w_resid_mom: float = Field(default=0.25, ge=0.0)
    w_carry: float = Field(default=0.25, ge=0.0)
    w_prem: float = Field(default=0.25, ge=0.0)
    beta_win: int = Field(default=168, ge=24)
    factor_beta_mode: Literal["ols", "kalman"] = "kalman"
    kf_beta_q: float = Field(default=5e-4, gt=0.0, le=0.1)
    kf_beta_huber_k: float = Field(default=3.0, ge=0.0, le=20.0)
    kf_beta_shrink: float = Field(default=0.003, ge=0.0, le=0.1)
    vol_span: int = Field(default=48, ge=12)
    rebal_every: int = Field(default=72, ge=1)
    stagger_slots: int = Field(default=3, ge=1, le=6)
    renormalize_stagger: bool = False
    buffer: float = Field(default=0.02, ge=0.0, le=0.20)
    gross_target: float = Field(default=1.0, gt=0.0, le=3.0)
    max_single: float = Field(default=0.08, gt=0.0, le=0.50)
    warmup: int = Field(default=240, ge=24)
    min_valid_coins: int = Field(default=20, ge=6)
    zscore_clip: float = Field(default=3.0, gt=0.0)
    mode: Literal["rank", "zscore"] = "rank"
    beta_neutral: bool = True
    default_funding_rate: float = 0.0001
    carry_crash_guard: bool = True
    carry_crash_z_thr: float = Field(default=1.0, ge=0.25, le=4.0)
    carry_crash_ret_72h: float = Field(default=0.10, ge=0.03, le=0.50)
    carry_crash_ret_168h: float = Field(default=0.20, ge=0.05, le=0.80)
    # Trend-side crash guard: stop the momentum / distance-to-high factors from
    # chasing a coin that has already crashed (or squeezed) into its bounce. This
    # is the ALGO-style live loss driver (F2/F1 kept shorting a crashed coin).
    crash_guard_trend: bool = True
    leg_hard_stop_pct: float = Field(default=0.10, ge=0.04, le=0.35)


def compute_causal_beta_and_residuals(
    rets_df: pd.DataFrame,
    *,
    beta_win: int = 168,
    mkt_mode: Literal["ew", "btc"] = "ew",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute strictly causal rolling market beta and idiosyncratic residual returns."""
    mkt = (
        rets_df["BTC"]
        if (mkt_mode == "btc" and "BTC" in rets_df.columns)
        else rets_df.mean(axis=1)
    )
    r_m = mkt.fillna(0.0)
    min_p = max(24, beta_win // 2)
    var_m = r_m.rolling(beta_win, min_periods=min_p).var().clip(lower=1e-12)
    betas = pd.DataFrame(1.0, index=rets_df.index, columns=rets_df.columns, dtype=float)
    resid = pd.DataFrame(0.0, index=rets_df.index, columns=rets_df.columns, dtype=float)
    for col in rets_df.columns:
        r_i = rets_df[col].fillna(0.0)
        cov_im = r_i.rolling(beta_win, min_periods=min_p).cov(r_m)
        beta_i = (cov_im / var_m).clip(0.1, 3.0).fillna(1.0)
        betas[col] = beta_i
        resid[col] = r_i - beta_i * r_m
    return betas, resid


def compute_kalman_beta_and_residuals(
    rets_df: pd.DataFrame,
    *,
    q_beta: float = 5e-4,
    vol_span: int = 48,
    huber_k: float = 3.0,
    shrink_gamma: float = 0.003,
    mkt_mode: Literal["ew", "btc"] = "ew",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strictly causal 1D volatility-adaptive Huber Kalman filter for dynamic beta.

    Observation model: ``r_{i,t} = beta_{i,t} * r_{m,t} + eps_{i,t}`` with lagged EWMA
    idiosyncratic variance ``R_{i,t}``. Optional Huber weighting inflates ``R_{i,t}`` on
    heavy-tail outlier bars so single liquidation wicks do not corrupt estimated beta, and
    optional Vasicek shrinkage gently pulls predicted beta toward ``1.0``.
    """
    if rets_df.empty or rets_df.shape[1] == 0:
        empty = pd.DataFrame(index=rets_df.index, columns=rets_df.columns, dtype=float)
        return empty, empty.copy()

    mkt = (
        rets_df["BTC"]
        if (mkt_mode == "btc" and "BTC" in rets_df.columns)
        else rets_df.mean(axis=1)
    )
    r_m = mkt.fillna(0.0).to_numpy(dtype=float)
    r_raw = rets_df.to_numpy(dtype=float)
    valid_mask = np.isfinite(r_raw)
    r_mat = np.where(valid_mask, r_raw, 0.0)
    n_rows, n_cols = r_mat.shape

    betas_out = np.ones((n_rows, n_cols), dtype=float)
    resid_out = np.zeros((n_rows, n_cols), dtype=float)

    alpha_v = 2.0 / (float(max(2, vol_span)) + 1.0)
    b = np.ones(n_cols, dtype=float)
    p = np.full(n_cols, 0.25, dtype=float)
    ewma_rvar = np.full(n_cols, 1e-4, dtype=float)
    om_g = 1.0 - float(shrink_gamma)

    for t in range(n_rows):
        rm = float(r_m[t])
        ri = r_mat[t]
        obs_ok = valid_mask[t]

        # Predict step (strictly causal, with mild Vasicek shrinkage toward 1.0)
        b_pred = om_g * b + float(shrink_gamma) * 1.0
        p_pred = (om_g * om_g) * p + float(q_beta)

        # One-step innovation using strictly lagged idiosyncratic variance R_t
        innov = ri - b_pred * rm
        r_obs = np.maximum(ewma_rvar, 1e-8)
        rm2 = rm * rm
        s_t = p_pred * rm2 + r_obs

        if huber_k > 0.0:
            z_abs = np.abs(innov) / np.sqrt(np.maximum(s_t, 1e-18))
            mult = np.where(z_abs > huber_k, (z_abs / huber_k) ** 2, 1.0)
            r_eff = r_obs * mult
            s_eff = p_pred * rm2 + r_eff
        else:
            r_eff = r_obs
            s_eff = s_t

        gain = (p_pred * rm) / np.maximum(s_eff, 1e-18)
        b_upd = np.clip(b_pred + gain * innov, 0.1, 3.0)
        om = 1.0 - gain * rm
        p_upd = np.maximum(om * om * p_pred + gain * gain * r_eff, 1e-9)

        # Skip measurement update on missing-bar NaNs so gaps do not pull beta toward zero
        b = np.where(obs_ok, b_upd, b_pred)
        p = np.where(obs_ok, p_upd, p_pred)

        betas_out[t] = b
        resid_out[t] = np.where(obs_ok, ri - b * rm, 0.0)

        sig_prev = np.sqrt(r_obs)
        innov_w = np.clip(innov, -4.0 * sig_prev, 4.0 * sig_prev)
        ewma_upd = (1.0 - alpha_v) * ewma_rvar + alpha_v * (innov_w * innov_w)
        ewma_rvar = np.where(obs_ok, ewma_upd, ewma_rvar)

    return (
        pd.DataFrame(betas_out, index=rets_df.index, columns=rets_df.columns),
        pd.DataFrame(resid_out, index=rets_df.index, columns=rets_df.columns),
    )


def cs_zscore(df: pd.DataFrame, clip: float = 3.0) -> pd.DataFrame:
    """Strictly causal bar-by-bar cross-sectional z-score clipped to `[-clip, clip]`."""
    mean = df.mean(axis=1)
    std = df.std(axis=1).replace(0.0, np.nan)
    z = df.sub(mean, axis=0).div(std, axis=0)
    return z.clip(lower=-clip, upper=clip).fillna(0.0)


def neutralize_weights(
    raw: np.ndarray,
    *,
    betas: np.ndarray | None = None,
    gross_target: float = 1.0,
    max_single: float = 0.08,
    n_iters: int = 8,
) -> np.ndarray:
    """Project `raw` to dollar-neutral, optional beta-neutral, single-name-capped weights."""
    w = np.where(np.isfinite(raw), raw, 0.0).astype(float)
    if len(w) < 2 or gross_target <= 0.0 or max_single <= 0.0:
        return np.zeros_like(w)

    w = w - np.mean(w)
    if float(np.abs(w).sum()) <= 1e-12:
        return np.zeros_like(w)

    b_c: np.ndarray | None = None
    if betas is not None:
        b_clean = np.where(np.isfinite(betas), betas, 1.0).astype(float)
        b_c = b_clean - np.mean(b_clean)
        if float(np.dot(b_c, b_c)) <= 1e-10:
            b_c = None

    for _ in range(max(1, n_iters)):
        w = w - np.mean(w)
        if b_c is not None:
            w = w - (float(np.dot(w, b_c)) / float(np.dot(b_c, b_c))) * b_c
        abs_sum = float(np.abs(w).sum())
        if abs_sum <= 1e-12:
            return np.zeros_like(w)
        w = w * (gross_target / abs_sum)
        w = np.clip(w, -max_single, max_single)

    # Final exact dollar + beta projection without breaking single-name cap
    w = w - np.mean(w)
    if b_c is not None:
        w = w - (float(np.dot(w, b_c)) / float(np.dot(b_c, b_c))) * b_c

    abs_sum = float(np.abs(w).sum())
    max_abs = float(np.max(np.abs(w)))
    if abs_sum <= 1e-12 or max_abs <= 1e-12:
        return np.zeros_like(w)

    # Uniform scaling preserves both sum(w)=0 and dot(w, b_c)=0 identically
    cap_scale = max_single / max_abs
    gross_scale = gross_target / abs_sum
    w = w * min(cap_scale, gross_scale)
    return w


def _align_common_ohlcv(
    ohlcv_map: dict[str, pd.DataFrame],
) -> tuple[list[str], pd.DatetimeIndex, dict[str, pd.DataFrame]]:
    """Align coin OHLCV DataFrames on their extension-invariant UTC index intersection."""
    cleaned: dict[str, pd.DataFrame] = {}
    for sym in sorted(ohlcv_map):
        df = ohlcv_map[sym]
        if df is None or df.empty or "close" not in df.columns:
            continue
        d = df.copy()
        d.index = pd.to_datetime(d.index, utc=True)
        d = d.loc[~d.index.duplicated(keep="last")].sort_index()
        cleaned[sym] = d

    coins = list(cleaned.keys())
    if not coins:
        return [], pd.DatetimeIndex([], tz="UTC"), {}

    start_ts = max(cleaned[c].index[0] for c in coins)
    end_ts = min(cleaned[c].index[-1] for c in coins)
    if start_ts > end_ts:
        return [], pd.DatetimeIndex([], tz="UTC"), {}

    # Union grid inside [start_ts, end_ts] or primary index of first coin intersected
    ref_idx = cleaned[coins[0]].index
    idx = ref_idx[(ref_idx >= start_ts) & (ref_idx <= end_ts)]
    aligned = {
        c: cleaned[c][(cleaned[c].index >= start_ts) & (cleaned[c].index <= end_ts)].reindex(idx)
        for c in coins
    }
    return coins, idx, aligned


def _crash_state_frame(
    closes: pd.DataFrame, highs: pd.DataFrame, cfg: CSNeutralConfig
) -> pd.DataFrame:
    """Causal crash state: drawdown from the rolling 168h high beyond the crash threshold.

    The drawdown dominates the plain 168h return, so a coin that crashed and then went
    sideways still counts as crashed until the window rolls past the crash.
    """
    mp = max(48, cfg.dist_high_win // 3)
    roll_hi = highs.rolling(cfg.dist_high_win, min_periods=mp).max().clip(lower=1e-12)
    return (closes / roll_hi - 1.0) <= -float(cfg.carry_crash_ret_168h)


def _crash_state_from_ohlcv(
    ohlcv_map: dict[str, pd.DataFrame], cfg: CSNeutralConfig
) -> pd.DataFrame | None:
    """Causal crash-state frame re-aligned from raw OHLCV (same grid as the composite)."""
    coins, idx, aligned = _align_common_ohlcv(ohlcv_map)
    if not coins or idx.empty:
        return None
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
    return _crash_state_frame(closes, highs, cfg)


def compute_pure4_composite(
    ohlcv_map: dict[str, pd.DataFrame],
    config: CSNeutralConfig | None = None,
    *,
    premium_map: dict[str, pd.Series] | None = None,
    funding_map: dict[str, pd.Series] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Compute strictly causal Pure4 composite score, daily vol, rolling betas, and factors."""
    cfg = config or CSNeutralConfig()
    coins, idx, aligned = _align_common_ohlcv(ohlcv_map)
    if len(coins) < cfg.min_valid_coins or idx.empty:
        empty = pd.DataFrame(index=idx, columns=coins, dtype=float)
        return empty, empty, empty, {}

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

    # Keep portfolio hedge betas on smooth rolling OLS to avoid hourly re-projection churn;
    # optionally use Huber-robust adaptive Kalman beta strictly for F1_ResidMom purification.
    betas_df, resid_df = compute_causal_beta_and_residuals(
        rets, beta_win=cfg.beta_win, mkt_mode="ew"
    )
    if cfg.factor_beta_mode == "kalman" and float(cfg.w_resid_mom) > 0.0:
        _, resid_df = compute_kalman_beta_and_residuals(
            rets,
            q_beta=cfg.kf_beta_q,
            vol_span=cfg.vol_span,
            huber_k=cfg.kf_beta_huber_k,
            shrink_gamma=cfg.kf_beta_shrink,
            mkt_mode="ew",
        )

    factors: dict[str, pd.DataFrame] = {}

    # F2: Distance to rolling high (vol-normalized breakout strength)
    mp_dist = max(48, cfg.dist_high_win // 3)
    roll_hi = highs.rolling(cfg.dist_high_win, min_periods=mp_dist).max().clip(lower=1e-12)
    factors["F2_DistHigh"] = (closes / roll_hi - 1.0) / daily_vol

    # F1: Residual momentum vs equal-weight universe
    mp_resid = max(24, cfg.resid_mom_win // 2)
    factors["F1_ResidMom"] = (
        resid_df.rolling(cfg.resid_mom_win, min_periods=mp_resid).sum() / daily_vol
    )

    # F6_Carry: Negated smoothed 8h funding rate (optional when funding_map provided)
    if funding_map:
        fund_al = align_causal_funding(funding_map, coins, idx, default_rate=float("nan"))
        fund_mat = pd.DataFrame({c: fund_al[c].reindex(idx) for c in coins}, index=idx)
        factors["F6_Carry"] = -fund_mat.rolling(
            cfg.carry_win, min_periods=min(8, cfg.carry_win)
        ).mean()

    # F6_Prem: Negated smoothed perp mark-index premium (from premium_map or `premium_close` col)
    prem_cols: dict[str, pd.Series] = {}
    end_ts = idx[-1]
    for c in coins:
        if premium_map and c in premium_map and not premium_map[c].empty:
            s = premium_map[c].copy()
            s.index = pd.to_datetime(s.index, utc=True)
            s = s[s.index <= end_ts].sort_index()
            s = s.loc[~s.index.duplicated(keep="last")]
            prem_cols[c] = s.reindex(idx.union(s.index)).sort_index().ffill().reindex(idx)
        elif "premium_close" in aligned[c].columns:
            prem_cols[c] = aligned[c]["premium_close"].reindex(idx).ffill()

    if len(prem_cols) >= max(6, len(coins) // 2):
        prem_mat = pd.DataFrame(
            {c: prem_cols.get(c, pd.Series(np.nan, index=idx)) for c in coins},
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
    if total_w <= 1e-12:
        empty = pd.DataFrame(0.0, index=idx, columns=coins, dtype=float)
        return empty, daily_vol, betas_df, {}

    z_map = {k: cs_zscore(factors[k], clip=cfg.zscore_clip) for k in active_weights}
    if cfg.carry_crash_guard and ("F6_Carry" in z_map or "F6_Prem" in z_map):
        ret_72h = closes.pct_change(cfg.resid_mom_win)
        z_resid = z_map.get("F1_ResidMom")
        if z_resid is None:
            z_resid = cs_zscore(factors["F1_ResidMom"], clip=cfg.zscore_clip)
        crash_mask = (
            (ret_72h <= -float(cfg.carry_crash_ret_72h))
            | (z_resid <= -float(cfg.carry_crash_z_thr))
            | _crash_state_frame(closes, highs, cfg)
        )
        squeeze_mask = (ret_72h >= float(cfg.carry_crash_ret_72h)) | (
            z_resid >= float(cfg.carry_crash_z_thr)
        )
        for k in ("F6_Carry", "F6_Prem"):
            if k in z_map:
                zk = z_map[k]
                zk = zk.where(~(crash_mask & (zk > 0.0)), 0.0)
                zk = zk.where(~(squeeze_mask & (zk < 0.0)), 0.0)
                z_map[k] = zk

    # Trend-side crash guard (pure-price): a coin already >=20% off its 168h high
    # (or in a sharp 72h drawdown) must not be chased by the momentum / distance
    # factors. F2/F1 have no intrinsic carry signal, so a crashed coin would
    # otherwise keep drawing fresh shorts straight into its bounce (ALGO-style).
    # Only the crash (short-chasing) side is gated; chasing an up-trend stays a
    # legitimate trend-following signal.
    if cfg.crash_guard_trend and ("F2_DistHigh" in z_map or "F1_ResidMom" in z_map):
        ret_72h_t = closes.pct_change(cfg.resid_mom_win)
        price_crash = _crash_state_frame(closes, highs, cfg) | (
            ret_72h_t <= -float(cfg.carry_crash_ret_72h)
        )
        for k in ("F2_DistHigh", "F1_ResidMom"):
            if k in z_map:
                zk = z_map[k]
                zk = zk.where(~(price_crash & (zk < 0.0)), 0.0)
                z_map[k] = zk

    composite = pd.DataFrame(0.0, index=idx, columns=coins, dtype=float)
    for k, w_val in active_weights.items():
        composite = composite + (w_val / total_w) * z_map[k]
    active_factors = {k: factors[k] for k in active_weights}
    # Mask bars where fewer than min_valid_coins have finite closes
    valid_cnt = closes.notna().sum(axis=1)
    composite = composite.where(valid_cnt >= cfg.min_valid_coins, np.nan)
    return composite, daily_vol, betas_df, active_factors


def _build_single_slot_weights(
    signal_df: pd.DataFrame,
    *,
    vol_df: pd.DataFrame,
    beta_df: pd.DataFrame | None,
    cfg: CSNeutralConfig,
    rebal_offset: int,
    seed_at_start: bool = True,
) -> pd.DataFrame:
    """Build causal market-neutral weights for one UTC-hour rebalance slot."""
    idx = signal_df.index
    cols = list(signal_df.columns)
    n_rows, n_cols = signal_df.shape
    raw_mat = signal_df.to_numpy(dtype=float)
    vol_mat = vol_df.reindex(idx).to_numpy(dtype=float)
    beta_mat = beta_df.reindex(idx).to_numpy(dtype=float) if beta_df is not None else None

    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    epoch_hours = ((idx.tz_convert("UTC") - epoch) // pd.Timedelta(hours=1)).to_numpy(
        dtype=np.int64
    )
    out = np.zeros((n_rows, n_cols), dtype=float)
    cur = np.zeros(n_cols, dtype=float)
    start_bar = max(1, cfg.warmup)

    for t in range(start_bar, n_rows):
        is_boundary = (int(epoch_hours[t]) - rebal_offset) % cfg.rebal_every == 0
        if not is_boundary and not (seed_at_start and t == start_bar):
            out[t] = cur
            continue

        row = raw_mat[t]
        valid = np.isfinite(row)
        if int(np.sum(valid)) < min(6, cfg.min_valid_coins):
            out[t] = cur
            continue

        vals = np.where(valid, row, np.nanmedian(row[valid]))
        if cfg.mode == "rank":
            raw_w = pd.Series(vals).rank(pct=True).to_numpy(dtype=float) - 0.5
        else:
            sd = float(np.std(vals))
            raw_w = (vals - np.mean(vals)) / sd if sd > 1e-12 else np.zeros(n_cols)
            raw_w = np.clip(raw_w, -2.5, 2.5)

        v_t = np.clip(np.where(np.isfinite(vol_mat[t]), vol_mat[t], 0.03), 0.005, 0.25)
        raw_w = raw_w / v_t

        b_t = beta_mat[t] if (cfg.beta_neutral and beta_mat is not None) else None
        tgt = neutralize_weights(
            raw_w,
            betas=b_t,
            gross_target=cfg.gross_target,
            max_single=cfg.max_single,
        )
        if cfg.buffer > 0.0:
            moved = np.abs(tgt - cur) >= cfg.buffer
            cur = np.where(moved, tgt, cur)
            # Re-center dollar neutrality when buffer creates slight imbalance
            active_mask = np.abs(cur) > 1e-12
            if int(np.sum(active_mask)) >= 2:
                s_abs = float(np.abs(cur).sum())
                if s_abs > cfg.gross_target * 1.02:
                    cur = cur * (cfg.gross_target / s_abs)
        else:
            cur = tgt
        out[t] = cur

    return pd.DataFrame(out, index=idx, columns=cols)


def generate_cs_neutral_weights(
    ohlcv_map: dict[str, pd.DataFrame],
    config: CSNeutralConfig | None = None,
    *,
    premium_map: dict[str, pd.Series] | None = None,
    funding_map: dict[str, pd.Series] | None = None,
    base_offset: int = 0,
    seed_at_start: bool = True,
) -> pd.DataFrame:
    """Generate strictly causal target weights (`sum(|w|) <= gross_target`, dollar+beta neutral)."""
    cfg = config or CSNeutralConfig()
    composite, daily_vol, betas_df, factors = compute_pure4_composite(
        ohlcv_map, cfg, premium_map=premium_map, funding_map=funding_map
    )
    if not factors or composite.shape[1] < cfg.min_valid_coins or composite.empty:
        idx = pd.DatetimeIndex([], tz="UTC")
        if ohlcv_map:
            _, idx, _ = _align_common_ohlcv(ohlcv_map)
        cols = sorted(ohlcv_map.keys())
        return pd.DataFrame(0.0, index=idx, columns=cols, dtype=float)

    slots = min(cfg.stagger_slots, cfg.rebal_every)
    offsets = [
        (base_offset + (k * cfg.rebal_every) // slots) % cfg.rebal_every for k in range(slots)
    ]

    slot_frames = [
        _build_single_slot_weights(
            composite,
            vol_df=daily_vol,
            beta_df=betas_df,
            cfg=cfg,
            rebal_offset=off,
            seed_at_start=seed_at_start,
        )
        for off in offsets
    ]
    w_df = sum(slot_frames[1:], slot_frames[0].copy()) / float(slots)

    # Guarantee post-buffer exact dollar + beta neutrality & single-name cap
    w_mat = w_df.to_numpy(dtype=float)
    b_mat = betas_df.to_numpy(dtype=float) if cfg.beta_neutral else None
    # Staggered slots only refresh at their own 72h boundary, so 24h/48h-old slots keep
    # pre-crash longs. Veto those against the current crash state instead of the stale signal.
    crash_mat = None
    if cfg.carry_crash_guard:
        crash_df = _crash_state_from_ohlcv(ohlcv_map, cfg)
        if crash_df is not None and crash_df.shape == w_df.shape:
            crash_mat = crash_df.reindex(index=w_df.index, columns=w_df.columns).to_numpy(
                dtype=bool
            )
    out_mat = np.zeros_like(w_mat)
    for t in range(w_mat.shape[0]):
        row = w_mat[t]
        keep = np.ones(row.shape[0], dtype=bool)
        if crash_mat is not None:
            keep &= ~(crash_mat[t] & (row > 0.0))
        if float(np.abs(row[keep]).sum()) <= 1e-12:
            continue
        sub = row[keep]
        b_row = b_mat[t][keep] if b_mat is not None else None
        if cfg.renormalize_stagger or slots == 1 or cfg.buffer > 0.0:
            if cfg.renormalize_stagger:
                solved = neutralize_weights(
                    sub,
                    betas=b_row,
                    gross_target=cfg.gross_target,
                    max_single=cfg.max_single,
                )
            else:
                # Preserve exact staggered gross while keeping dollar/beta balance and cap
                cur_gross = min(cfg.gross_target, float(np.abs(sub).sum()))
                solved = neutralize_weights(
                    sub,
                    betas=b_row,
                    gross_target=cur_gross,
                    max_single=cfg.max_single,
                )
        else:
            solved = sub
        out_mat[t][keep] = solved

    return pd.DataFrame(out_mat, index=w_df.index, columns=w_df.columns)


def resolve_cs_min_leg_notional(allocated_capital: float) -> float:
    """Adaptive per-leg USD floor so small accounts keep ~20-24 diversified legs.

    Binance altcoin USDT-M perp MIN_NOTIONAL is ~$5; the floor stays well above the
    DUST_NOTIONAL_USD (10.0) cliff so a $12 leg can never be treated as dust on a
    one-cent dip and force-flattened into a 6h cooldown.
    """
    cap = float(allocated_capital or 0.0)
    if cap <= 0.0 or cap >= 2000.0:
        return 25.0
    if cap < 1200.0:
        return 12.0
    return 15.0


def _neutralize_preserving_signs(
    raw: np.ndarray,
    betas: np.ndarray | None,
    *,
    gross_target: float,
    max_single: float,
) -> np.ndarray | None:
    """`neutralize_weights` that never flips a leg's sign; flipped legs are dropped and re-solved.

    Returns a full-length array (dropped legs are 0.0) or `None` when nothing survives.
    """
    keep = np.ones(raw.shape[0], dtype=bool)
    for _ in range(raw.shape[0]):
        sel = np.flatnonzero(keep)
        w = neutralize_weights(
            raw[sel],
            betas=None if betas is None else betas[sel],
            gross_target=gross_target,
            max_single=max_single,
        )
        flipped = (w * raw[sel]) < 0.0
        if not bool(flipped.any()):
            out = np.zeros_like(raw, dtype=float)
            out[sel] = w
            return out
        keep[sel[flipped]] = False
        if int(keep.sum()) < 2:
            return None
    return None


def adapt_weights_for_capital(
    weights_row: dict[str, float],
    allocated_capital: float,
    *,
    betas: dict[str, float] | None = None,
    min_leg_notional: float = 25.0,
    gross_target: float = 1.0,
    max_single: float = 0.08,
    current_signs: dict[str, int] | None = None,
    sticky_boost: float = 1.35,
    min_notional_by_coin: dict[str, float] | None = None,
) -> dict[str, float]:
    """Prune thin tails so every non-zero leg meets `min_leg_notional` while staying neutral.

    Supports optional ``min_notional_by_coin`` pre-filtering (e.g. excluding BTC $105 / ETH $21
    on small accounts before neutralization so live order submission never drops legs) and
    optional ``current_signs`` incumbent-priority hysteresis (``sticky_boost``) to suppress
    rank-boundary ping-pong turnover without altering raw factor signal weights.
    """
    if allocated_capital <= 0.0 or not weights_row:
        return {}

    min_leg = max(5.0, float(min_leg_notional))
    clean = {k: float(v) for k, v in weights_row.items() if math.isfinite(v) and abs(v) > 1e-6}
    if not clean:
        return {}
    pre_filter_count = len(clean)

    if min_notional_by_coin:
        # Drop coins whose exchange min notional exceeds the single-leg cap, and in
        # small-capital mode (<$25/leg) also exclude symbols whose exchange floor
        # exceeds min_leg (e.g. BTC $105, ETH $21) so live order submission never drops legs.
        max_leg_cap = max(min_leg, float(allocated_capital) * float(max_single))
        eff_floor_cap = min_leg if min_leg < 25.0 else max_leg_cap
        filtered = {
            c: v
            for c, v in clean.items()
            if float(min_notional_by_coin.get(c, 5.5)) <= eff_floor_cap + 1e-6
        }
        if (
            sum(1 for v in filtered.values() if v > 0.0) >= 2
            and sum(1 for v in filtered.values() if v < 0.0) >= 2
        ):
            clean = filtered
        else:
            clean = {
                c: v
                for c, v in clean.items()
                if float(min_notional_by_coin.get(c, 5.5)) <= max_leg_cap + 1e-6
            }
        if not clean:
            return {}

    # 15% headroom so weighted/neutralized allocations clear min_leg without immediate re-prune
    k_cap = max(2, int((allocated_capital * gross_target * 0.5) // (min_leg * 1.15)))
    raw_pos_cnt = sum(1 for v in clean.values() if v > 0.0)
    raw_neg_cnt = sum(1 for v in clean.values() if v < 0.0)
    need_prune = (
        raw_pos_cnt > k_cap
        or raw_neg_cnt > k_cap
        or any(abs(v) * allocated_capital < min_leg for v in clean.values())
    )

    held = current_signs or {}
    boost = max(1.0, float(sticky_boost))

    def _rank_key(item: tuple[str, float]) -> float:
        coin, val = item
        mult = boost if (held.get(coin, 0) * val > 0.0) else 1.0
        return abs(val) * mult

    pos = sorted(((k, v) for k, v in clean.items() if v > 0.0), key=_rank_key, reverse=True)
    neg = sorted(((k, v) for k, v in clean.items() if v < 0.0), key=_rank_key, reverse=True)
    if not pos or not neg:
        return {}

    if not need_prune:
        need_reneutralize = bool(min_notional_by_coin and len(clean) < pre_filter_count)
        if not need_reneutralize and betas:
            raw_net_b = abs(sum(v * float(betas.get(c, 1.0)) for c, v in clean.items()))
            if raw_net_b > 0.03 * float(gross_target):
                need_reneutralize = True
        if need_reneutralize:
            sel_coins = [c for c, _ in pos + neg]
            raw_arr = np.array([clean[c] for c in sel_coins], dtype=float)
            beta_arr = (
                np.array([float(betas.get(c, 1.0)) for c in sel_coins], dtype=float)
                if betas
                else None
            )
            w_arr = _neutralize_preserving_signs(
                raw_arr, beta_arr, gross_target=gross_target, max_single=max_single
            )
            if w_arr is None:
                return {}
            return {
                c: float(w)
                for c, w in zip(sel_coins, w_arr, strict=True)
                if abs(w) > 1e-6
            }
        return clean

    k_side = min(k_cap, len(pos), len(neg))
    while k_side >= 2:
        sel = pos[:k_side] + neg[:k_side]
        sel_coins = [c for c, _ in sel]
        raw_arr = np.array([v for _, v in sel], dtype=float)
        beta_arr = (
            np.array([float(betas.get(c, 1.0)) for c in sel_coins], dtype=float)
            if betas
            else None
        )
        w_arr = _neutralize_preserving_signs(
            raw_arr, beta_arr, gross_target=gross_target, max_single=max_single
        )
        if w_arr is not None:
            live = np.abs(w_arr) > 1e-6
            if bool(live.any()) and float(np.min(np.abs(w_arr[live])) * allocated_capital) >= (
                min_leg
            ):
                return {
                    c: float(w)
                    for c, w in zip(sel_coins, w_arr, strict=True)
                    if abs(w) > 1e-6
                }
        k_side -= 1

    # No diversification level satisfies both min_leg_notional and the single-coin cap:
    # stay flat rather than concentrating the book into a few oversized legs.
    return {}


def compute_live_cs_neutral_targets(
    ohlcv_map: dict[str, pd.DataFrame],
    config: CSNeutralConfig | None = None,
    *,
    premium_map: dict[str, pd.Series] | None = None,
    funding_map: dict[str, pd.Series] | None = None,
    allocated_capital: float | None = None,
    min_leg_notional: float = 25.0,
    symbol_suffix: str = "/USDT",
) -> tuple[dict[str, float], dict[str, object]]:
    """Compute latest closed-bar target weights and health metadata for live execution."""
    cfg = config or CSNeutralConfig()
    composite, daily_vol, betas_df, factors = compute_pure4_composite(
        ohlcv_map, cfg, premium_map=premium_map, funding_map=funding_map
    )
    if not factors or composite.shape[1] < cfg.min_valid_coins or composite.empty:
        return {}, {
            "valid_coins": int(composite.shape[1]) if not composite.empty else 0,
            "gross": 0.0,
            "net_dollar": 0.0,
            "net_beta": 0.0,
            "active_longs": 0,
            "active_shorts": 0,
            "last_bar_utc": None,
            "rebal_every": cfg.rebal_every,
            "stagger_slots": cfg.stagger_slots,
            "active_factors": list(factors.keys()),
            "factor_beta_mode": cfg.factor_beta_mode,
            "leg_hard_stop_pct": float(cfg.leg_hard_stop_pct),
            "carry_crash_guard": bool(cfg.carry_crash_guard),
            "betas": {},
            "reason": "insufficient_data",
        }

    idx = composite.index
    use_seed = len(idx) < (cfg.warmup + cfg.rebal_every)
    work_ohlcv = ohlcv_map
    if len(idx) >= cfg.warmup + 2 * cfg.rebal_every:
        h0 = int(idx[0].timestamp()) // 3600
        rem = h0 % cfg.rebal_every
        anchor_h = h0 if rem == 0 else h0 + (cfg.rebal_every - rem)
        anchor_ts = pd.Timestamp(anchor_h * 3600, unit="s", tz="UTC")
        if int((idx >= anchor_ts).sum()) >= cfg.warmup + cfg.rebal_every:
            work_ohlcv = {
                c: df[pd.to_datetime(df.index, utc=True) >= anchor_ts]
                for c, df in ohlcv_map.items()
            }

    w_df = generate_cs_neutral_weights(
        work_ohlcv,
        cfg,
        premium_map=premium_map,
        funding_map=funding_map,
        seed_at_start=use_seed,
    )
    last_ts = w_df.index[-1]
    raw_row = {str(c): float(w_df.iloc[-1][c]) for c in w_df.columns}
    last_betas = {str(c): float(betas_df.iloc[-1][c]) for c in betas_df.columns}

    if allocated_capital is not None:
        final_row = adapt_weights_for_capital(
            raw_row,
            allocated_capital,
            betas=last_betas,
            min_leg_notional=min_leg_notional,
            gross_target=cfg.gross_target,
            max_single=cfg.max_single,
        )
    else:
        final_row = {k: v for k, v in raw_row.items() if abs(v) > 1e-6}

    targets: dict[str, float] = {}
    for coin, w in final_row.items():
        key = coin if ("/" in coin or not symbol_suffix) else f"{coin}{symbol_suffix}"
        targets[key] = float(w)

    gross = float(sum(abs(v) for v in final_row.values()))
    net_dollar = float(sum(final_row.values()))
    net_beta = float(sum(v * last_betas.get(c, 1.0) for c, v in final_row.items()))
    active_longs = sum(1 for v in final_row.values() if v > 1e-6)
    active_shorts = sum(1 for v in final_row.values() if v < -1e-6)

    weight_map = {
        "F2_DistHigh": float(cfg.w_dist_high),
        "F1_ResidMom": float(cfg.w_resid_mom),
        "F6_Carry": float(cfg.w_carry),
        "F6_Prem": float(cfg.w_prem),
    }
    raw_aw = {k: weight_map.get(k, 0.0) for k in factors if weight_map.get(k, 0.0) > 0.0}
    tot_aw = float(sum(raw_aw.values())) or 1.0
    norm_aw = {k: round(v / tot_aw, 4) for k, v in raw_aw.items()}

    meta: dict[str, object] = {
        "valid_coins": int(w_df.shape[1]),
        "gross": round(gross, 4),
        "net_dollar": round(net_dollar, 6),
        "net_beta": round(net_beta, 4),
        "active_longs": active_longs,
        "active_shorts": active_shorts,
        "last_bar_utc": last_ts.isoformat(),
        "rebal_every": cfg.rebal_every,
        "stagger_slots": cfg.stagger_slots,
        "gross_target": cfg.gross_target,
        "max_single": cfg.max_single,
        "active_factors": list(factors.keys()),
        "active_weights": norm_aw,
        "factor_beta_mode": cfg.factor_beta_mode,
        "leg_hard_stop_pct": float(cfg.leg_hard_stop_pct),
        "carry_crash_guard": bool(cfg.carry_crash_guard),
        "betas": {str(c): round(float(b), 4) for c, b in last_betas.items() if math.isfinite(b)},
        "reason": "ok" if gross > 1e-6 else "warmup_or_flat",
    }
    return targets, meta
