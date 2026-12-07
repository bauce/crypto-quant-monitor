"""Strict zero-lookahead empirical audit of hidden-whale fingerprints.

Compares 4 stealth institutional fingerprints against the naive breakout-chase
baseline (`S0_NaiveChase`) across:
  - Year 2 Core 18-coin Derivatives (`2025-12-01..2026-11-30`, real OI & L/S ratios)
  - 24-Month 50-coin Panel (`2024-12-01..2026-11-30`, Y1 choppy + Y2 trend)
  - Year 2 15m Majors (`BTC, ETH, SOL, BNB`, 35,040 bars)

Sections:
  1. Forward-Return IC (non-overlapping TS & CS) and Event Return Audit (4h/12h/24h/72h)
  2. Full Directional Portfolio Backtests (`run_futures_portfolio_backtest`, Maker & Taker)
  3. Cross-Sectional Market-Neutral Alpha & Orthogonality vs `Pure4_Core` (`CS-Neutral 50`)
  4. Strict Causality & Extension Invariance (`< 1e-12` max diff under post-cutoff mutation)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from audit_cs_factor_weights_2yr import stitch_two_years  # noqa: E402
from audit_derivatives_alpha import (  # noqa: E402
    COINS_18,
    make_cost_configs,
    verify_derivatives_zero_lookahead,
)
from audit_market_neutral_alphas import eval_mn  # noqa: E402
from verify_cs_neutral_2025_oos import load_constraints_map, load_vision_dir  # noqa: E402

from quant.backtest.futures_engine import (  # noqa: E402
    FuturesBacktestConfig,
    run_futures_portfolio_backtest,
    verify_extension_invariance,
    verify_zero_lookahead,
)
from quant.strategies.cs_neutral import (  # noqa: E402
    CSNeutralConfig,
    _build_single_slot_weights,
    compute_causal_beta_and_residuals,
    cs_zscore,
    generate_cs_neutral_weights,
    neutralize_weights,
)

DIR_2025 = Path("data/raw/binance_vision_2025")
DIR_2026 = Path("data/raw/binance_vision")

CONTINUOUS_WHALE_FACTORS = (
    "F0_NaiveFlow",
    "F1_Absorb4h",
    "F1b_Absorb12h",
    "F2_SpotLed",
    "F3a_SmartSplit",
    "F3b_SmartDelta24h",
    "F3c_QuietOI",
    "F4_SweepSum24h",
)

DISCRETE_WHALE_EVENTS = (
    "E0_NaiveChase",
    "E1_Absorption",
    "E2_SpotLed",
    "E3c_QuietOI_Split",
    "E4a_Sweep1h",
    "E4b_SweepFlush1h",
)


def _ts_z(series: pd.Series, win: int = 168, min_p: int = 48) -> pd.Series:
    """Strictly causal rolling time-series z-score clipped to [-4, 4]."""
    mu = series.rolling(win, min_periods=min_p).mean()
    sd = series.rolling(win, min_periods=min_p).std().replace(0.0, np.nan)
    return ((series - mu) / sd).clip(-4.0, 4.0)


def compute_coin_whale_features(df: pd.DataFrame, *, bars_per_day: int = 24) -> pd.DataFrame:
    """Compute strictly causal hidden-whale features for one perpetual contract."""
    scale = max(1, bars_per_day // 24)
    b1 = 1 * scale
    b4 = 4 * scale
    b12 = 12 * scale
    b24 = 24 * scale
    b168 = 168 * scale

    close = df["close"].astype(float)
    open_ = df["open"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    qvol = (
        df["quote_volume"].astype(float)
        if "quote_volume" in df.columns
        else (close * df["volume"].astype(float))
    ).clip(lower=1.0)
    cvd = (
        df["cvd_usd"].astype(float)
        if "cvd_usd" in df.columns
        else pd.Series(0.0, index=df.index, dtype=float)
    )
    prem = (
        df["premium_close"].astype(float).ffill()
        if "premium_close" in df.columns
        else pd.Series(0.0, index=df.index, dtype=float)
    )

    ret_1 = close.pct_change(b1)
    ret_4 = close.pct_change(b4)
    ret_12 = close.pct_change(b12)
    ret_24 = close.pct_change(b24)
    vol_24 = ret_1.rolling(b24, min_periods=max(8, b24 // 2)).std().clip(lower=1e-4)

    qvol_mean_24 = qvol.rolling(b24, min_periods=max(8, b24 // 2)).mean().clip(lower=1.0)
    vol_ratio_24 = qvol / qvol_mean_24

    cvd_ratio_1 = cvd / qvol
    cvd_ratio_4 = cvd.rolling(b4, min_periods=max(2, b4 // 2)).sum() / qvol.rolling(
        b4, min_periods=max(2, b4 // 2)
    ).sum().clip(lower=1.0)
    cvd_ratio_12 = cvd.rolling(b12, min_periods=max(4, b12 // 2)).sum() / qvol.rolling(
        b12, min_periods=max(4, b12 // 2)
    ).sum().clip(lower=1.0)
    cvd_ratio_24 = cvd.rolling(b24, min_periods=max(8, b24 // 2)).sum() / qvol.rolling(
        b24, min_periods=max(8, b24 // 2)
    ).sum().clip(lower=1.0)

    prem_24 = prem.rolling(b24, min_periods=max(8, b24 // 2)).mean()

    z_ret_4 = _ts_z(ret_4 / vol_24, b168, min_p=b24 * 2)
    z_ret_12 = _ts_z(ret_12 / vol_24, b168, min_p=b24 * 2)
    z_ret_24 = _ts_z(ret_24 / vol_24, b168, min_p=b24 * 2)
    z_cvd_4 = _ts_z(cvd_ratio_4, b168, min_p=b24 * 2)
    z_cvd_12 = _ts_z(cvd_ratio_12, b168, min_p=b24 * 2)
    z_cvd_24 = _ts_z(cvd_ratio_24, b168, min_p=b24 * 2)
    z_prem_24 = _ts_z(prem_24, b168, min_p=b24 * 2)

    # Continuous fingerprints
    f0_naive = z_ret_4 + 0.5 * z_cvd_4
    f1_abs_4 = z_ret_4 - z_cvd_4
    f1b_abs_12 = z_ret_12 - z_cvd_12
    f2_spot_led = z_ret_24 - z_prem_24 - 0.5 * z_cvd_24

    # Discrete events
    same_sign = np.sign(ret_4) == np.sign(cvd_ratio_4)
    e0_naive = pd.Series(
        np.where((vol_ratio_24 >= 1.8) & (ret_4.abs() >= 0.015) & same_sign, np.sign(ret_4), 0.0),
        index=df.index,
        dtype=float,
    )

    e1_abs = pd.Series(
        np.where(
            (z_cvd_4 <= -1.5) & (z_ret_4 >= -0.25),
            1.0,
            np.where((z_cvd_4 >= 1.5) & (z_ret_4 <= 0.25), -1.0, 0.0),
        ),
        index=df.index,
        dtype=float,
    )
    e2_spot = pd.Series(
        np.where(
            (f2_spot_led >= 1.5) & (z_prem_24 <= -1.0),
            1.0,
            np.where((f2_spot_led <= -1.5) & (z_prem_24 >= 1.0), -1.0, 0.0),
        ),
        index=df.index,
        dtype=float,
    )

    # Sweep Reclaim (strictly prior 24h range shifted by 1 bar!)
    prev_low = low.rolling(b24, min_periods=max(8, b24 // 2)).min().shift(1)
    prev_high = high.rolling(b24, min_periods=max(8, b24 // 2)).max().shift(1)
    bar_rng = (high - low).clip(lower=1e-12)
    low_wick = (np.minimum(open_, close) - low) / bar_rng
    high_wick = (high - np.maximum(open_, close)) / bar_rng
    long_sw = (low < prev_low) & (close > prev_low) & (low_wick >= 0.45)
    short_sw = (high > prev_high) & (close < prev_high) & (high_wick >= 0.45)
    e4a_sweep = pd.Series(
        np.where(long_sw & ~short_sw, 1.0, np.where(short_sw & ~long_sw, -1.0, 0.0)),
        index=df.index,
        dtype=float,
    )
    f4_sweep_sum = e4a_sweep.rolling(b24, min_periods=1).sum()

    # Optional OI / TopTrader vs Retail Account divergence (Year 2 COINS_18)
    has_deriv = (
        "sum_open_interest" in df.columns
        and "sum_toptrader_long_short_ratio" in df.columns
        and "count_long_short_ratio" in df.columns
        and df["sum_open_interest"].notna().mean() > 0.5
    )
    if has_deriv:
        oi = df["sum_open_interest"].astype(float).replace(0.0, np.nan).ffill()
        top_ls = df["sum_toptrader_long_short_ratio"].astype(float).clip(lower=1e-4).ffill()
        ret_ls = df["count_long_short_ratio"].astype(float).clip(lower=1e-4).ffill()
        split_raw = np.log(top_ls) - np.log(ret_ls)
        f3a_split = _ts_z(split_raw, b168, min_p=b24 * 2)
        f3b_delta = _ts_z(split_raw.diff(b24), b168, min_p=b24 * 2)
        oi_chg_1 = oi.pct_change(b1)
        oi_chg_24 = oi.pct_change(b24)
        quiet = vol_24 < vol_24.rolling(b168, min_periods=b24 * 2).median()
        f3c_quiet_oi = (quiet & (oi_chg_24 > 0.01)).astype(float) * f3a_split
        e3c_quiet = pd.Series(
            np.where(
                quiet & (oi_chg_24 >= 0.015) & (f3a_split >= 1.0),
                1.0,
                np.where(quiet & (oi_chg_24 >= 0.015) & (f3a_split <= -1.0), -1.0, 0.0),
            ),
            index=df.index,
            dtype=float,
        )
        flush_mask = (oi_chg_1 <= -0.002) | (
            ((e4a_sweep > 0.0) & (cvd_ratio_1 < 0.0)) | ((e4a_sweep < 0.0) & (cvd_ratio_1 > 0.0))
        )
        e4b_sweep_flush = e4a_sweep.where(flush_mask, 0.0)
    else:
        f3a_split = pd.Series(np.nan, index=df.index, dtype=float)
        f3b_delta = pd.Series(np.nan, index=df.index, dtype=float)
        f3c_quiet_oi = pd.Series(np.nan, index=df.index, dtype=float)
        e3c_quiet = pd.Series(np.nan, index=df.index, dtype=float)
        flush_cvd = ((e4a_sweep > 0.0) & (cvd_ratio_1 < 0.0)) | (
            (e4a_sweep < 0.0) & (cvd_ratio_1 > 0.0)
        )
        e4b_sweep_flush = e4a_sweep.where(flush_cvd, 0.0)

    return pd.DataFrame(
        {
            "close": close,
            "vol_24": vol_24,
            "F0_NaiveFlow": f0_naive,
            "F1_Absorb4h": f1_abs_4,
            "F1b_Absorb12h": f1b_abs_12,
            "F2_SpotLed": f2_spot_led,
            "F3a_SmartSplit": f3a_split,
            "F3b_SmartDelta24h": f3b_delta,
            "F3c_QuietOI": f3c_quiet_oi,
            "F4_SweepSum24h": f4_sweep_sum,
            "E0_NaiveChase": e0_naive,
            "E1_Absorption": e1_abs,
            "E2_SpotLed": e2_spot,
            "E3c_QuietOI_Split": e3c_quiet,
            "E4a_Sweep1h": e4a_sweep,
            "E4b_SweepFlush1h": e4b_sweep_flush,
        },
        index=df.index,
    )


def build_panel_features(
    data_map: dict[str, pd.DataFrame], *, bars_per_day: int = 24
) -> dict[str, pd.DataFrame]:
    coins = sorted(data_map.keys())
    idx = data_map[coins[0]].index
    raw = {c: compute_coin_whale_features(data_map[c], bars_per_day=bars_per_day) for c in coins}
    cols = list(raw[coins[0]].columns)
    panels: dict[str, pd.DataFrame] = {}
    for col in cols:
        panels[col] = pd.DataFrame({c: raw[c][col] for c in coins}, index=idx)
    return panels


def non_overlapping_ic_audit(
    panels: dict[str, pd.DataFrame],
    *,
    factor_names: tuple[str, ...],
    horizons: tuple[int, ...] = (4, 12, 24, 72),
    warmup: int = 240,
) -> list[dict[str, object]]:
    closes = panels["close"]
    rows: list[dict[str, object]] = []
    for fname in factor_names:
        fmat = panels[fname].iloc[warmup:]
        if fmat.notna().sum().sum() < 100:
            continue
        for h in horizons:
            fwd = (closes.shift(-h) / closes - 1.0).iloc[warmup:]
            step = max(1, h)
            f_sub = fmat.iloc[::step]
            y_sub = fwd.iloc[::step]
            y_cs = y_sub.sub(y_sub.mean(axis=1), axis=0)

            # Pooled non-overlapping TS correlation + per-coin t-stat
            f_flat = f_sub.to_numpy(dtype=float).ravel()
            y_flat = y_sub.to_numpy(dtype=float).ravel()
            mask = np.isfinite(f_flat) & np.isfinite(y_flat)
            ts_ic = (
                float(spearmanr(f_flat[mask], y_flat[mask])[0])
                if int(mask.sum()) >= 50
                else 0.0
            )

            coin_ics: list[float] = []
            for c in f_sub.columns:
                fc = f_sub[c].to_numpy(dtype=float)
                yc = y_sub[c].to_numpy(dtype=float)
                m = np.isfinite(fc) & np.isfinite(yc)
                if int(m.sum()) >= 20 and np.std(fc[m]) > 1e-12:
                    rho = float(spearmanr(fc[m], yc[m])[0])
                    if math.isfinite(rho):
                        coin_ics.append(rho)
            ts_t = (
                float(np.mean(coin_ics) / (np.std(coin_ics, ddof=1) / math.sqrt(len(coin_ics))))
                if len(coin_ics) >= 5 and np.std(coin_ics, ddof=1) > 1e-12
                else 0.0
            )

            # Cross-sectional IC across sampled dates
            cs_ics: list[float] = []
            for t in range(len(f_sub)):
                ft = f_sub.iloc[t].to_numpy(dtype=float)
                yt = y_cs.iloc[t].to_numpy(dtype=float)
                m = np.isfinite(ft) & np.isfinite(yt)
                if int(m.sum()) >= 8 and np.std(ft[m]) > 1e-12:
                    rho = float(spearmanr(ft[m], yt[m])[0])
                    if math.isfinite(rho):
                        cs_ics.append(rho)
            cs_ic = float(np.mean(cs_ics)) if cs_ics else 0.0
            cs_t = (
                float(cs_ic / (np.std(cs_ics, ddof=1) / math.sqrt(len(cs_ics))))
                if len(cs_ics) >= 10 and np.std(cs_ics, ddof=1) > 1e-12
                else 0.0
            )
            rows.append(
                {
                    "factor": fname,
                    "h": h,
                    "n_dates": len(cs_ics),
                    "ts_ic": ts_ic,
                    "ts_t": ts_t,
                    "cs_ic": cs_ic,
                    "cs_t": cs_t,
                }
            )
    return rows


def event_forward_audit(
    panels: dict[str, pd.DataFrame],
    *,
    event_names: tuple[str, ...],
    horizons: tuple[int, ...] = (4, 12, 24, 72),
    warmup: int = 240,
    maker_rt_bps: float = 6.0,
    taker_rt_bps: float = 16.0,
) -> list[dict[str, object]]:
    """Deduplicated non-overlapping forward return test per discrete event signal."""
    closes = panels["close"]
    rows: list[dict[str, object]] = []
    for ename in event_names:
        emat = panels[ename]
        if emat.notna().sum().sum() < 100:
            continue
        for h in horizons:
            fwd = (closes.shift(-h) / closes - 1.0)
            signed_rets: list[float] = []
            for c in emat.columns:
                ev_col = emat[c].to_numpy(dtype=float)
                r_col = fwd[c].to_numpy(dtype=float)
                last_t = -10**9
                for t in range(warmup, len(ev_col) - h):
                    if t - last_t < h:
                        continue
                    sig = ev_col[t]
                    if not np.isfinite(sig) or abs(sig) < 0.5:
                        continue
                    r = r_col[t]
                    if not np.isfinite(r):
                        continue
                    signed_rets.append(float(np.sign(sig) * r))
                    last_t = t
            n = len(signed_rets)
            if n == 0:
                continue
            arr = np.array(signed_rets, dtype=float)
            gross_bps = float(np.mean(arr) * 10_000.0)
            sd_bps = float(np.std(arr, ddof=1) * 10_000.0) if n > 1 else 0.0
            t_stat = float(gross_bps / (sd_bps / math.sqrt(n))) if sd_bps > 1e-9 else 0.0
            hit = float(np.mean(arr > 0.0) * 100.0)
            rows.append(
                {
                    "event": ename,
                    "h": h,
                    "n": n,
                    "hit_pct": hit,
                    "gross_bps": gross_bps,
                    "net_maker_bps": gross_bps - maker_rt_bps,
                    "net_taker_bps": gross_bps - taker_rt_bps,
                    "t_stat": t_stat,
                }
            )
    return rows


def event_df_to_weights(
    events_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    *,
    hold_bars: int = 24,
    sign: float = 1.0,
    max_single: float = 0.25,
    gross_cap: float = 1.0,
    warmup: int = 240,
) -> pd.DataFrame:
    """Convert discrete event triggers into causal fixed-horizon directional portfolio weights."""
    ev_mat = events_df.to_numpy(dtype=float)
    vol_mat = vol_df.reindex(events_df.index).to_numpy(dtype=float)
    n_rows, n_cols = ev_mat.shape
    out = np.zeros((n_rows, n_cols), dtype=float)

    rem = np.zeros(n_cols, dtype=int)
    active_dir = np.zeros(n_cols, dtype=float)
    entry_vol = np.full(n_cols, 0.03, dtype=float)

    for t in range(warmup, n_rows):
        rem = np.maximum(0, rem - 1)
        expired = rem == 0
        active_dir[expired] = 0.0

        row_ev = ev_mat[t]
        v_row = np.clip(np.where(np.isfinite(vol_mat[t]), vol_mat[t], 0.03), 0.005, 0.20)
        for j in range(n_cols):
            s = row_ev[j]
            if np.isfinite(s) and abs(s) >= 0.5:
                d = float(np.sign(s) * sign)
                if active_dir[j] == 0.0 or active_dir[j] != d:
                    active_dir[j] = d
                    rem[j] = hold_bars
                    entry_vol[j] = v_row[j]
                else:
                    rem[j] = hold_bars

        raw_w = np.where(active_dir != 0.0, active_dir * (0.004 / entry_vol), 0.0)
        raw_w = np.clip(raw_w, -max_single, max_single)
        gross = float(np.abs(raw_w).sum())
        if gross > gross_cap and gross > 1e-12:
            raw_w = raw_w * (gross_cap / gross)
        out[t] = raw_w
    return pd.DataFrame(out, index=events_df.index, columns=events_df.columns)


def continuous_ts_to_weights(
    score_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    *,
    entry_thr: float = 1.5,
    exit_thr: float = 0.5,
    sign: float = 1.0,
    rebal_every: int = 4,
    max_single: float = 0.25,
    gross_cap: float = 1.0,
    warmup: int = 240,
) -> pd.DataFrame:
    """Hysteresis threshold directional strategy from causal z-score matrix."""
    s_mat = score_df.to_numpy(dtype=float) * sign
    vol_mat = vol_df.reindex(score_df.index).to_numpy(dtype=float)
    n_rows, n_cols = s_mat.shape
    out = np.zeros((n_rows, n_cols), dtype=float)
    cur_dir = np.zeros(n_cols, dtype=float)

    for t in range(warmup, n_rows):
        if t % rebal_every != 0 and t != warmup:
            out[t] = out[t - 1]
            continue
        row = s_mat[t]
        v_row = np.clip(np.where(np.isfinite(vol_mat[t]), vol_mat[t], 0.03), 0.005, 0.20)
        for j in range(n_cols):
            val = row[j]
            if not np.isfinite(val):
                continue
            if cur_dir[j] == 0.0:
                if val >= entry_thr:
                    cur_dir[j] = 1.0
                elif val <= -entry_thr:
                    cur_dir[j] = -1.0
            elif cur_dir[j] > 0.0:
                if val <= -entry_thr:
                    cur_dir[j] = -1.0
                elif val < exit_thr:
                    cur_dir[j] = 0.0
            else:
                if val >= entry_thr:
                    cur_dir[j] = 1.0
                elif val > -exit_thr:
                    cur_dir[j] = 0.0
        raw_w = np.where(cur_dir != 0.0, cur_dir * (0.004 / v_row), 0.0)
        raw_w = np.clip(raw_w, -max_single, max_single)
        gross = float(np.abs(raw_w).sum())
        if gross > gross_cap and gross > 1e-12:
            raw_w = raw_w * (gross_cap / gross)
        out[t] = raw_w
    return pd.DataFrame(out, index=score_df.index, columns=score_df.columns)


def eval_dir(
    name: str,
    data_map: dict[str, pd.DataFrame],
    weights: pd.DataFrame,
    cfg: FuturesBacktestConfig,
    funding: dict[str, pd.Series],
    constraints: dict[str, object],
    *,
    warmup: int = 240,
) -> dict[str, object]:
    res = run_futures_portfolio_backtest(
        data_map, weights, cfg, funding_map=funding, constraints=constraints  # type: ignore[arg-type]
    )
    eq = res.equity_curve.iloc[warmup:]
    r = eq.pct_change().dropna()
    sh = (
        float((r.mean() / r.std()) * math.sqrt(8760.0))
        if len(r) > 24 and float(r.std()) > 1e-12
        else 0.0
    )
    dd = float(((eq.cummax() - eq) / eq.cummax().replace(0.0, np.nan)).max()) * 100.0
    ret = (float(eq.iloc[-1]) / float(eq.iloc[0]) - 1.0) * 100.0
    return {
        "name": name,
        "ret": ret,
        "sharpe": sh,
        "dd": dd,
        "trades": len(res.trades),
        "cost_pct": float(res.metrics.total_cost_drag) * 100.0,
        "turn": float(res.metrics.total_turnover),
    }


def cs_factor_to_weights(
    score_df: pd.DataFrame,
    closes: pd.DataFrame,
    *,
    cfg: CSNeutralConfig,
    sign: float = 1.0,
) -> pd.DataFrame:
    rets = closes.pct_change()
    daily_vol = (
        rets.ewm(span=cfg.vol_span, min_periods=max(12, cfg.vol_span // 2), adjust=False).std()
        * math.sqrt(24.0)
    ).clip(lower=1e-4)
    betas_df, _ = compute_causal_beta_and_residuals(rets, beta_win=cfg.beta_win, mkt_mode="ew")
    sig_z = cs_zscore(score_df * sign, clip=cfg.zscore_clip)

    slots = min(cfg.stagger_slots, cfg.rebal_every)
    offsets = [(k * cfg.rebal_every) // slots for k in range(slots)]
    slot_frames = [
        _build_single_slot_weights(
            sig_z, vol_df=daily_vol, beta_df=betas_df, cfg=cfg, rebal_offset=off
        )
        for off in offsets
    ]
    w_df = sum(slot_frames[1:], slot_frames[0].copy()) / float(slots)
    w_mat = w_df.to_numpy(dtype=float)
    b_mat = betas_df.to_numpy(dtype=float)
    out_mat = np.zeros_like(w_mat)
    for t in range(w_mat.shape[0]):
        row = w_mat[t]
        if float(np.abs(row).sum()) <= 1e-12:
            continue
        cur_gross = min(cfg.gross_target, float(np.abs(row).sum()))
        out_mat[t] = neutralize_weights(
            row, betas=b_mat[t], gross_target=cur_gross, max_single=cfg.max_single
        )
    return pd.DataFrame(out_mat, index=w_df.index, columns=w_df.columns)


def print_ic_table(title: str, rows: list[dict[str, object]]) -> None:
    print(f"\n=== {title} ===")
    print(
        f"{'Factor':<20} | {'H':>3} | {'N_d':>4} | {'TS_IC':>7} | "
        f"{'TS_t':>6} | {'CS_IC':>7} | {'CS_t':>6}"
    )
    print("-" * 68)
    for r in rows:
        print(
            f"{str(r['factor']):<20} | {int(r['h']):>3} | {int(r['n_dates']):>4} | "
            f"{float(r['ts_ic']):>+7.4f} | {float(r['ts_t']):>+6.2f} | "
            f"{float(r['cs_ic']):>+7.4f} | {float(r['cs_t']):>+6.2f}"
        )


def print_event_table(title: str, rows: list[dict[str, object]]) -> None:
    print(f"\n=== {title} ===")
    print(
        f"{'Event':<20} | {'H':>3} | {'N':>5} | {'Hit%':>6} | "
        f"{'Gross_bps':>9} | {'NetMkr':>8} | {'NetTkr':>8} | {'t_stat':>6}"
    )
    print("-" * 82)
    for r in rows:
        print(
            f"{str(r['event']):<20} | {int(r['h']):>3} | {int(r['n']):>5} | "
            f"{float(r['hit_pct']):>5.1f}% | {float(r['gross_bps']):>+9.1f} | "
            f"{float(r['net_maker_bps']):>+8.1f} | {float(r['net_taker_bps']):>+8.1f} | "
            f"{float(r['t_stat']):>+6.2f}"
        )


def main() -> None:
    print("Loading local cached Binance Vision datasets...")
    coins_y1, _, v1_map, f1_map = load_vision_dir(DIR_2025, tf="1h", min_cov=0.98)
    coins_y2, _, v2_map, f2_map = load_vision_dir(DIR_2026, tf="1h", min_cov=0.98)
    coins_49 = sorted(set(coins_y1) & set(coins_y2))
    v_24m, f_24m = stitch_two_years(v1_map, f1_map, v2_map, f2_map, coins_49)
    cons_24m = load_constraints_map(v_24m)

    coins_18 = [c for c in COINS_18 if c in v2_map]
    v18_y2 = {c: v2_map[c] for c in coins_18}
    f18_y2 = {c: f2_map[c] for c in coins_18}
    cons_18 = load_constraints_map(v18_y2)

    v49_y1 = {c: v1_map[c] for c in coins_49}
    f49_y1 = {c: f1_map[c] for c in coins_49}
    v49_y2 = {c: v2_map[c] for c in coins_49}
    f49_y2 = {c: f2_map[c] for c in coins_49}

    # 15m Majors
    majors_15m: dict[str, pd.DataFrame] = {}
    for c in ("BTC", "ETH", "SOL", "BNB"):
        p15 = DIR_2026 / f"{c}_15m_merged.parquet"
        if p15.exists():
            majors_15m[c] = pd.read_parquet(p15).sort_index()

    print(
        f"Loaded 24m panel: {len(coins_49)} coins x {len(v_24m[coins_49[0]])} 1h bars | "
        f"Y2 18-coin derivs x {len(v18_y2[coins_18[0]])} 1h bars | "
        f"Y2 15m majors: {len(majors_15m)} coins x {len(majors_15m['BTC'])} bars"
    )

    # ------------------------------------------------------------------
    # Section 1: Forward-Return IC & Discrete Event Audit
    # ------------------------------------------------------------------
    pan18_y2 = build_panel_features(v18_y2, bars_per_day=24)
    pan49_y1 = build_panel_features(v49_y1, bars_per_day=24)
    pan49_y2 = build_panel_features(v49_y2, bars_per_day=24)
    pan49_24m = build_panel_features(v_24m, bars_per_day=24)

    ic_18 = non_overlapping_ic_audit(pan18_y2, factor_names=CONTINUOUS_WHALE_FACTORS)
    print_ic_table("SECTION 1A: Y2 18-Coin Core Derivatives IC (Non-Overlapping)", ic_18)

    ic_24m = non_overlapping_ic_audit(
        pan49_24m,
        factor_names=(
            "F0_NaiveFlow",
            "F1_Absorb4h",
            "F1b_Absorb12h",
            "F2_SpotLed",
            "F4_SweepSum24h",
        ),
    )
    print_ic_table("SECTION 1B: 24-Month 49-Coin IC (CVD + Basis + Sweep, Non-Overlapping)", ic_24m)

    ev_18 = event_forward_audit(pan18_y2, event_names=DISCRETE_WHALE_EVENTS)
    print_event_table("SECTION 1C: Y2 18-Coin Discrete Event Forward Returns", ev_18)

    ev_24m = event_forward_audit(
        pan49_24m,
        event_names=(
            "E0_NaiveChase",
            "E1_Absorption",
            "E2_SpotLed",
            "E4a_Sweep1h",
            "E4b_SweepFlush1h",
        ),
    )
    print_event_table("SECTION 1D: 24-Month 49-Coin Discrete Event Forward Returns", ev_24m)

    if majors_15m:
        pan15 = build_panel_features(majors_15m, bars_per_day=96)
        ev_15m = event_forward_audit(
            pan15,
            event_names=(
                "E0_NaiveChase",
                "E1_Absorption",
                "E2_SpotLed",
                "E4a_Sweep1h",
                "E4b_SweepFlush1h",
            ),
            horizons=(16, 48, 96),
            warmup=960,
        )
        print_event_table(
            "SECTION 1E: Y2 15m Majors (16=4h, 48=12h, 96=24h) Event Returns", ev_15m
        )

    # ------------------------------------------------------------------
    # Section 2: Full Directional Portfolio Backtests (Maker vs Taker)
    # ------------------------------------------------------------------
    cost_cfgs = make_cost_configs(bars_per_day=24)
    print("\n=== SECTION 2A: Y2 18-COIN DIRECTIONAL BACKTESTS (18-coin OI/LS + CVD + Basis) ===")
    dir_specs_18 = [
        (
            "S0_NaiveChase_24h",
            event_df_to_weights(pan18_y2["E0_NaiveChase"], pan18_y2["vol_24"], hold_bars=24),
        ),
        (
            "S1_AbsorbEv_24h",
            event_df_to_weights(pan18_y2["E1_Absorption"], pan18_y2["vol_24"], hold_bars=24),
        ),
        (
            "S1_AbsorbTS(+1)",
            continuous_ts_to_weights(pan18_y2["F1_Absorb4h"], pan18_y2["vol_24"], sign=1.0),
        ),
        (
            "S1_AbsorbTS(-1)",
            continuous_ts_to_weights(pan18_y2["F1_Absorb4h"], pan18_y2["vol_24"], sign=-1.0),
        ),
        (
            "S2_SpotLedEv_24h",
            event_df_to_weights(pan18_y2["E2_SpotLed"], pan18_y2["vol_24"], hold_bars=24),
        ),
        (
            "S2_SpotLedTS(+1)",
            continuous_ts_to_weights(pan18_y2["F2_SpotLed"], pan18_y2["vol_24"], sign=1.0),
        ),
        (
            "S3a_SmartSplit(+1)",
            continuous_ts_to_weights(pan18_y2["F3a_SmartSplit"], pan18_y2["vol_24"], sign=1.0),
        ),
        (
            "S3a_SmartSplit(-1)",
            continuous_ts_to_weights(pan18_y2["F3a_SmartSplit"], pan18_y2["vol_24"], sign=-1.0),
        ),
        (
            "S3c_QuietOISplit(+1)",
            event_df_to_weights(
                pan18_y2["E3c_QuietOI_Split"], pan18_y2["vol_24"], hold_bars=24, sign=1.0
            ),
        ),
        (
            "S3c_QuietOISplit(-1)",
            event_df_to_weights(
                pan18_y2["E3c_QuietOI_Split"], pan18_y2["vol_24"], hold_bars=24, sign=-1.0
            ),
        ),
        (
            "S4a_Sweep1h_24h",
            event_df_to_weights(pan18_y2["E4a_Sweep1h"], pan18_y2["vol_24"], hold_bars=24),
        ),
        (
            "S4b_SweepFlush_24h",
            event_df_to_weights(pan18_y2["E4b_SweepFlush1h"], pan18_y2["vol_24"], hold_bars=24),
        ),
    ]
    print(
        f"{'Strategy':<22} | {'Mode':<5} | {'Ret%':>7} | {'Sharpe':>6} | "
        f"{'MaxDD%':>7} | {'Trades':>6} | {'Cost%':>6}"
    )
    print("-" * 74)
    for name, w in dir_specs_18:
        for mode_lbl in ("Maker", "Taker"):
            st = eval_dir(name, v18_y2, w, cost_cfgs[mode_lbl], f18_y2, cons_18)
            print(
                f"{name:<22} | {mode_lbl:<5} | {st['ret']:>+6.1f}% | {st['sharpe']:>+6.2f} | "
                f"{st['dd']:>6.1f}% | {int(st['trades']):>6} | {st['cost_pct']:>5.1f}%"
            )

    print("\n=== SECTION 2B: 49-COIN Y1 & Y2 DIRECTIONAL BACKTESTS (MAKER) ===")
    dir_specs_49 = [
        ("S0_NaiveChase_24h", "E0_NaiveChase", "ev", 1.0),
        ("S1_AbsorbEv_24h", "E1_Absorption", "ev", 1.0),
        ("S2_SpotLedEv_24h", "E2_SpotLed", "ev", 1.0),
        ("S2_SpotLedTS(+1)", "F2_SpotLed", "ts", 1.0),
        ("S4a_Sweep1h_24h", "E4a_Sweep1h", "ev", 1.0),
        ("S4b_SweepFlush_24h", "E4b_SweepFlush1h", "ev", 1.0),
    ]
    print(
        f"{'Strategy':<20} | {'Y1 Ret%':>8} | {'Y1 Sh':>6} | {'Y2 Ret%':>8} | {'Y2 Sh':>6} | "
        f"{'24m Ret%':>8} | {'24m Sh':>6} | {'24m DD%':>7}"
    )
    print("-" * 86)
    for name, key, kind, sign in dir_specs_49:
        if kind == "ev":
            w1 = event_df_to_weights(pan49_y1[key], pan49_y1["vol_24"], hold_bars=24, sign=sign)
            w2 = event_df_to_weights(pan49_y2[key], pan49_y2["vol_24"], hold_bars=24, sign=sign)
            w24 = event_df_to_weights(pan49_24m[key], pan49_24m["vol_24"], hold_bars=24, sign=sign)
        else:
            w1 = continuous_ts_to_weights(pan49_y1[key], pan49_y1["vol_24"], sign=sign)
            w2 = continuous_ts_to_weights(pan49_y2[key], pan49_y2["vol_24"], sign=sign)
            w24 = continuous_ts_to_weights(pan49_24m[key], pan49_24m["vol_24"], sign=sign)
        st1 = eval_dir(name, v49_y1, w1, cost_cfgs["Maker"], f49_y1, cons_24m)
        st2 = eval_dir(name, v49_y2, w2, cost_cfgs["Maker"], f49_y2, cons_24m)
        st24 = eval_dir(name, v_24m, w24, cost_cfgs["Maker"], f_24m, cons_24m, warmup=504)
        print(
            f"{name:<20} | {st1['ret']:>+7.1f}% | {st1['sharpe']:>+6.2f} | "
            f"{st2['ret']:>+7.1f}% | {st2['sharpe']:>+6.2f} | "
            f"{st24['ret']:>+7.1f}% | {st24['sharpe']:>+6.2f} | {st24['dd']:>6.1f}%"
        )

    # ------------------------------------------------------------------
    # Section 3: Cross-Sectional Market-Neutral Alpha vs Pure4_Core
    # ------------------------------------------------------------------
    cs_cfg = CSNeutralConfig(stagger_slots=3, rebal_every=72, buffer=0.02, warmup=240)
    w_p4_24m = generate_cs_neutral_weights(v_24m, cs_cfg, funding_map=f_24m)
    st_p4_24m, _ = eval_mn("Pure4_Core_24m", v_24m, w_p4_24m, cost_cfgs["Maker"], f_24m, cons_24m)
    eq_p4 = run_futures_portfolio_backtest(
        v_24m, w_p4_24m, cost_cfgs["Maker"], funding_map=f_24m, constraints=cons_24m
    ).equity_curve
    p4_dret = eq_p4.iloc[504:].resample("1D").last().pct_change().dropna()

    print("\n=== SECTION 3A: 49-COIN 24M CROSS-SECTIONAL NEUTRAL VS PURE4_CORE (MAKER) ===")
    print(
        f"{'Factor':<22} | {'Ret%':>7} | {'Sharpe':>6} | "
        f"{'MaxDD%':>7} | {'Turn':>6} | {'Corr_P4':>7}"
    )
    print("-" * 70)
    print(
        f"{'Pure4_Core (W0)':<22} | {st_p4_24m.ret:>+6.1f}% | {st_p4_24m.sharpe:>+6.2f} | "
        f"{st_p4_24m.max_dd:>6.1f}% | {st_p4_24m.turnover:>6.1f} | {'1.00':>7}"
    )

    cs_specs_49 = [
        ("CS_F1_Absorb4h(+1)", pan49_24m["F1_Absorb4h"], 1.0),
        ("CS_F1b_Absorb12h(+1)", pan49_24m["F1b_Absorb12h"], 1.0),
        ("CS_F1b_Absorb12h(-1)", pan49_24m["F1b_Absorb12h"], -1.0),
        ("CS_F2_SpotLed(+1)", pan49_24m["F2_SpotLed"], 1.0),
        ("CS_F2_SpotLed(-1)", pan49_24m["F2_SpotLed"], -1.0),
        ("CS_F4_SweepSum(+1)", pan49_24m["F4_SweepSum24h"], 1.0),
        ("CS_F4_SweepSum(-1)", pan49_24m["F4_SweepSum24h"], -1.0),
    ]
    closes_49 = pan49_24m["close"]
    for cname, sc_df, sign in cs_specs_49:
        w_cs = cs_factor_to_weights(sc_df, closes_49, cfg=cs_cfg, sign=sign)
        st_cs, _ = eval_mn(
            cname, v_24m, w_cs, cost_cfgs["Maker"], f_24m, cons_24m, v5_daily_ret=p4_dret
        )
        print(
            f"{cname:<22} | {st_cs.ret:>+6.1f}% | {st_cs.sharpe:>+6.2f} | "
            f"{st_cs.max_dd:>6.1f}% | {st_cs.turnover:>6.1f} | {st_cs.corr_v5:>+7.2f}"
        )

    # Also evaluate Y2 18-coin CS (with F3a_SmartSplit & F3b_SmartDelta24h)
    cs_cfg_18 = CSNeutralConfig(
        stagger_slots=3, rebal_every=72, buffer=0.02, warmup=240, min_valid_coins=12
    )
    w_p4_18 = generate_cs_neutral_weights(v18_y2, cs_cfg_18, funding_map=f18_y2)
    st_p4_18, _ = eval_mn("Pure4_18_Y2", v18_y2, w_p4_18, cost_cfgs["Maker"], f18_y2, cons_18)
    eq_p4_18 = run_futures_portfolio_backtest(
        v18_y2, w_p4_18, cost_cfgs["Maker"], funding_map=f18_y2, constraints=cons_18
    ).equity_curve
    p4_18_dret = eq_p4_18.iloc[504:].resample("1D").last().pct_change().dropna()

    print("\n=== SECTION 3B: Y2 18-COIN CROSS-SECTIONAL NEUTRAL (INCL. OI & L/S SPLIT) ===")
    print(
        f"{'Factor':<22} | {'Ret%':>7} | {'Sharpe':>6} | "
        f"{'MaxDD%':>7} | {'Turn':>6} | {'Corr_P4':>7}"
    )
    print("-" * 70)
    print(
        f"{'Pure4_Core_18 (W0)':<22} | {st_p4_18.ret:>+6.1f}% | {st_p4_18.sharpe:>+6.2f} | "
        f"{st_p4_18.max_dd:>6.1f}% | {st_p4_18.turnover:>6.1f} | {'1.00':>7}"
    )
    closes_18 = pan18_y2["close"]
    for cname, sc_df, sign in (
        ("CS_F1b_Absorb12h(+1)", pan18_y2["F1b_Absorb12h"], 1.0),
        ("CS_F2_SpotLed(+1)", pan18_y2["F2_SpotLed"], 1.0),
        ("CS_F3a_SmartSplit(+1)", pan18_y2["F3a_SmartSplit"], 1.0),
        ("CS_F3a_SmartSplit(-1)", pan18_y2["F3a_SmartSplit"], -1.0),
        ("CS_F3b_SmartDelta(+1)", pan18_y2["F3b_SmartDelta24h"], 1.0),
        ("CS_F3b_SmartDelta(-1)", pan18_y2["F3b_SmartDelta24h"], -1.0),
    ):
        w_cs = cs_factor_to_weights(sc_df, closes_18, cfg=cs_cfg_18, sign=sign)
        st_cs, _ = eval_mn(
            cname, v18_y2, w_cs, cost_cfgs["Maker"], f18_y2, cons_18, v5_daily_ret=p4_18_dret
        )
        print(
            f"{cname:<22} | {st_cs.ret:>+6.1f}% | {st_cs.sharpe:>+6.2f} | "
            f"{st_cs.max_dd:>6.1f}% | {st_cs.turnover:>6.1f} | {st_cs.corr_v5:>+7.2f}"
        )

    # Test Pure4_Core blended 80/20 with top SpotLed / Absorb factor on 49-coin 24m
    print("\n=== SECTION 3C: BLENDING PURE4_CORE + STEALTH WHALE FACTOR (49-COIN 24M) ===")
    f2_neg_f1b = (pan49_24m["F2_SpotLed"] - pan49_24m["F1b_Absorb12h"]) * 0.5
    for label, f_df, sign, blend_w in (
        ("80% Pure4 + 20% F2_SpotLed(+1)", pan49_24m["F2_SpotLed"], 1.0, 0.20),
        ("80% Pure4 + 20% F1b_Absorb12h(-1)", pan49_24m["F1b_Absorb12h"], -1.0, 0.20),
        ("85% Pure4 + 15% (F2 - F1b)", f2_neg_f1b, 1.0, 0.15),
    ):
        w_addon = cs_factor_to_weights(f_df, closes_49, cfg=cs_cfg, sign=sign)
        w_blend = (1.0 - blend_w) * w_p4_24m + blend_w * w_addon
        st_b, _ = eval_mn(label, v_24m, w_blend, cost_cfgs["Maker"], f_24m, cons_24m)
        print(
            f"{label:<36} | Ret {st_b.ret:>+6.1f}% | Sh {st_b.sharpe:>+6.2f} | "
            f"DD {st_b.max_dd:>5.1f}% | Turn {st_b.turnover:>5.1f}"
        )

    # ------------------------------------------------------------------
    # Section 4: Strict Zero-Lookahead & Extension Invariance Proof
    # ------------------------------------------------------------------
    sub_18 = {c: v18_y2[c].iloc[:1200] for c in coins_18[:12]}

    def _sig_dir_all(dmap: dict[str, pd.DataFrame]) -> pd.DataFrame:
        p = build_panel_features(dmap, bars_per_day=24)
        return continuous_ts_to_weights(p["F2_SpotLed"], p["vol_24"], sign=1.0)

    def _sig_ev_all(dmap: dict[str, pd.DataFrame]) -> pd.DataFrame:
        p = build_panel_features(dmap, bars_per_day=24)
        return event_df_to_weights(p["E1_Absorption"], p["vol_24"], hold_bars=24)

    ok_zl_1 = verify_zero_lookahead(_sig_dir_all, sub_18, cutoff_ratio=0.65)
    ok_dv_1 = verify_derivatives_zero_lookahead(_sig_dir_all, sub_18, cutoff_ratio=0.65)
    ok_ex_1 = verify_extension_invariance(_sig_dir_all, sub_18, cut_fracs=(0.55, 0.75, 0.90))

    ok_zl_2 = verify_zero_lookahead(_sig_ev_all, sub_18, cutoff_ratio=0.65)
    ok_dv_2 = verify_derivatives_zero_lookahead(_sig_ev_all, sub_18, cutoff_ratio=0.65)
    ok_ex_2 = verify_extension_invariance(_sig_ev_all, sub_18, cut_fracs=(0.55, 0.75, 0.90))

    print("\n=== SECTION 4: STRICT CAUSALITY & EXTENSION INVARIANCE ===")
    print(
        f"F2_SpotLed_TS : zero_lookahead={ok_zl_1} | "
        f"deriv_mutation={ok_dv_1} | ext_inv={ok_ex_1}"
    )
    print(
        f"E1_Absorption : zero_lookahead={ok_zl_2} | "
        f"deriv_mutation={ok_dv_2} | ext_inv={ok_ex_2}"
    )
    if not (ok_zl_1 and ok_dv_1 and ok_ex_1 and ok_zl_2 and ok_dv_2 and ok_ex_2):
        raise SystemExit("Causality check failed!")


if __name__ == "__main__":
    main()
