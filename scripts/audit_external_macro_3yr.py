"""Strict T+1 / T+2 zero-lookahead 36-month external macro & liquidity empirical audit.

Uses locally cached `data/raw/macro/*.parquet` (DefiLlama stablecoins, Yahoo QQQ/VIX/DXY/
GLD/HYG/USO/US10Y, FRED Fed Net Liquidity & HY_OAS, Deribit BTC DVOL) aligned strictly
with realistic publication lags (`T+1 UTC 00:00` for daily closes/DefiLlama/DVOL;
`T+2 UTC 00:00` for weekly Wednesday Fed balance sheet WALCL/WTREGEN) against our 36-month
continuous crypto panel (`2023-12-01..2026-11-30`).

All `src/` files remain untouched.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from quant.backtest.futures_engine import (
    verify_extension_invariance,
    verify_zero_lookahead,
)
from quant.strategies.cs_neutral import CSNeutralConfig, generate_cs_neutral_weights
from quant.strategies.macro_trend import (
    MACRO_TREND_MAJORS,
    MacroTrendConfig,
    generate_macro_trend_weights,
)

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
MACRO_DIR = Path("data/raw/macro")

WARMUP_MT = 1080


def load_strict_causal_macro_hourly(hourly_idx: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load external macro series with strict publication-lag alignment onto `hourly_idx`.

    Returns:
      - `macro_1h`: hourly DataFrame strictly causal at every bar `t` (safe for strategy overlays)
      - `daily_raw`: raw daily closes (date D) for contemporaneous cross-asset correlation analysis
    """
    stab = pd.read_parquet(MACRO_DIR / "stablecoins_daily.parquet").sort_index()
    yah = pd.read_parquet(MACRO_DIR / "yahoo_macro_daily.parquet").sort_index()
    fred = pd.read_parquet(MACRO_DIR / "fred_liquidity_daily.parquet").sort_index()
    dvol = pd.read_parquet(MACRO_DIR / "deribit_dvol_daily.parquet").sort_index()

    # Build raw daily table for contemporaneous correlation diagnostics
    daily_raw = pd.concat(
        [
            yah[["QQQ", "SPY", "VIX", "DXY", "GLD", "HYG", "USO", "US10Y"]],
            stab[["total_stable_usd", "usdt_usdc_usd"]],
            fred[["WALCL", "WTREGEN", "RRPONTSYD", "HY_OAS", "VIXCLS"]],
            dvol[["btc_dvol"]],
        ],
        axis=1,
    ).sort_index()

    # Publication-lagged availability timestamps:
    # - Daily closes / DefiLlama / Deribit DVOL: available at D + 1 day, UTC 00:00 (T+1)
    # - Weekly Wed Fed balance sheet (WALCL / WTREGEN, released Thu 16:30 ET): D + 2 days UTC 00:00
    def _align_lag(s: pd.Series, lag_days: int) -> pd.Series:
        s_clean = s.dropna().copy()
        s_clean.index = pd.to_datetime(s_clean.index, utc=True).normalize() + pd.Timedelta(
            days=lag_days
        )
        s_clean = s_clean.loc[~s_clean.index.duplicated(keep="last")].sort_index()
        return s_clean.reindex(hourly_idx.union(s_clean.index)).sort_index().ffill().reindex(hourly_idx)

    # Compute daily features BEFORE reindexing to hourly (strictly causal on raw daily dates!)
    # Then shift the entire feature series by its publication lag!
    stab_tot = stab["total_stable_usd"].dropna().sort_index()
    stab_top2 = stab["usdt_usdc_usd"].dropna().sort_index()
    stab_7d = stab_tot.pct_change(7)
    stab_30d = stab_tot.pct_change(30)
    stab_top2_30d = stab_top2.pct_change(30)
    stab_accel = stab_7d * (30.0 / 7.0) - stab_30d

    qqq = yah["QQQ"].dropna().sort_index()
    qqq_20d = qqq.pct_change(20)
    qqq_60d = qqq.pct_change(60)
    qqq_above_ema60 = (qqq > qqq.ewm(span=60, adjust=False).mean()).astype(float)

    vix = yah["VIX"].dropna().sort_index()
    vix_5d_chg = vix.pct_change(5)
    vix_z60 = (vix - vix.rolling(60, min_periods=20).mean()) / vix.rolling(60, min_periods=20).std().clip(lower=0.5)

    dxy = yah["DXY"].dropna().sort_index()
    dxy_20d = dxy.pct_change(20)
    gld_20d = yah["GLD"].dropna().sort_index().pct_change(20)
    uso_20d = yah["USO"].dropna().sort_index().pct_change(20)
    hyg_20d = yah["HYG"].dropna().sort_index().pct_change(20)
    us10y_20d = yah["US10Y"].dropna().sort_index().diff(20)

    hy_oas = fred["HY_OAS"].dropna().sort_index()
    hy_oas_20d = hy_oas.diff(20)

    # Fed Net Liquidity (Billions USD) computed on strictly aligned publication timestamps!
    # WALCL & WTREGEN lagged T+2; RRPONTSYD lagged T+1 -> combine on daily calendar!
    cal = pd.date_range("2023-01-01", "2026-12-10", freq="1D", tz="UTC")
    walcl_b = (
        fred["WALCL"].dropna().set_axis(
            pd.to_datetime(fred["WALCL"].dropna().index, utc=True).normalize() + pd.Timedelta(days=2)
        )
        / 1000.0
    ).reindex(cal).ffill()
    tga_b = (
        fred["WTREGEN"].dropna().set_axis(
            pd.to_datetime(fred["WTREGEN"].dropna().index, utc=True).normalize() + pd.Timedelta(days=2)
        )
        / 1000.0
    ).reindex(cal).ffill()
    rrp_b = (
        fred["RRPONTSYD"].dropna().set_axis(
            pd.to_datetime(fred["RRPONTSYD"].dropna().index, utc=True).normalize() + pd.Timedelta(days=1)
        )
    ).reindex(cal).ffill()
    fed_liq_b = (walcl_b - tga_b - rrp_b).dropna()
    fed_liq_30d = fed_liq_b.diff(30)
    fed_liq_60d = fed_liq_b.diff(60)

    dv = dvol["btc_dvol"].dropna().sort_index()
    dvol_14d_chg = dv.diff(14)
    dvol_z60 = (dv - dv.rolling(60, min_periods=20).mean()) / dv.rolling(60, min_periods=20).std().clip(lower=1.0)

    # Assemble strictly causal hourly DataFrame (notice fed_liq_b already has T+2/T+1 baked in -> lag 0)
    macro_1h = pd.DataFrame(
        {
            "stab_7d": _align_lag(stab_7d, 1),
            "stab_30d": _align_lag(stab_30d, 1),
            "stab_top2_30d": _align_lag(stab_top2_30d, 1),
            "stab_accel": _align_lag(stab_accel, 1),
            "qqq_20d": _align_lag(qqq_20d, 1),
            "qqq_60d": _align_lag(qqq_60d, 1),
            "qqq_above_ema60": _align_lag(qqq_above_ema60, 1),
            "vix": _align_lag(vix, 1),
            "vix_5d_chg": _align_lag(vix_5d_chg, 1),
            "vix_z60": _align_lag(vix_z60, 1),
            "dxy_20d": _align_lag(dxy_20d, 1),
            "gld_20d": _align_lag(gld_20d, 1),
            "uso_20d": _align_lag(uso_20d, 1),
            "hyg_20d": _align_lag(hyg_20d, 1),
            "us10y_20d": _align_lag(us10y_20d, 1),
            "hy_oas": _align_lag(hy_oas, 1),
            "hy_oas_20d": _align_lag(hy_oas_20d, 1),
            "fed_liq_30d": _align_lag(fed_liq_30d, 0),
            "fed_liq_60d": _align_lag(fed_liq_60d, 0),
            "btc_dvol": _align_lag(dv, 1),
            "dvol_14d_chg": _align_lag(dvol_14d_chg, 1),
            "dvol_z60": _align_lag(dvol_z60, 1),
        },
        index=hourly_idx,
    )
    return macro_1h, daily_raw


def run_section1_correlations(
    btc_1h: pd.Series,
    eth_1h: pd.Series,
    sol_1h: pd.Series,
    mt_eq: pd.Series,
    cs_eq: pd.Series,
    daily_raw: pd.DataFrame,
) -> None:
    print("=" * 114)
    print("SECTION 1: REALIZED CROSS-ASSET CORRELATIONS (Daily Returns, 2023-12..2026-11, US Trading Days)")
    print("=" * 114)

    # Daily UTC 21:00 close aligns closely with US 16:00 ET close
    def _dret(s: pd.Series) -> pd.Series:
        d = s.resample("1D").last()
        d.index = d.index.normalize()
        return d.pct_change()

    c_df = pd.DataFrame(
        {
            "BTC": _dret(btc_1h),
            "ETH": _dret(eth_1h),
            "SOL": _dret(sol_1h),
            "MacroTrend": _dret(mt_eq.iloc[WARMUP_MT:]),
            "CS50": _dret(cs_eq.iloc[WARMUP_MT:]),
        }
    )
    ext_ret = pd.DataFrame(
        {
            "QQQ": daily_raw["QQQ"].dropna().pct_change(),
            "SPY": daily_raw["SPY"].dropna().pct_change(),
            "VIX": daily_raw["VIX"].dropna().pct_change(),
            "DXY": daily_raw["DXY"].dropna().pct_change(),
            "GLD": daily_raw["GLD"].dropna().pct_change(),
            "HYG": daily_raw["HYG"].dropna().pct_change(),
            "USO": daily_raw["USO"].dropna().pct_change(),
            "US10Y": daily_raw["US10Y"].dropna().diff(),
            "HY_OAS": daily_raw["HY_OAS"].dropna().diff(),
            "BTC_DVOL": daily_raw["btc_dvol"].dropna().diff(),
        }
    )
    vix_lvl = daily_raw["VIX"].reindex(c_df.index).ffill()
    joined = c_df.join(ext_ret, how="inner").loc["2024-01-15":"2026-11-30"]
    stress = vix_lvl.reindex(joined.index) > 22.0
    calm = ~stress
    y0 = joined.loc["2024-01-15":"2024-11-30"]
    y1 = joined.loc["2024-12-01":"2025-11-30"]
    y2 = joined.loc["2025-12-01":"2026-11-30"]

    print(
        f"  {'External':<10} | {'BTC(36m)':>8} {'Calm':>6} {'VIX>22':>7} | "
        f"{'BTC_Y0':>7} {'BTC_Y1':>7} {'BTC_Y2':>7} | {'ETH':>6} {'SOL':>6} {'MacroTr':>7} {'CS50':>6}"
    )
    print("  " + "-" * 100)
    for col in ["QQQ", "SPY", "VIX", "HYG", "HY_OAS", "DXY", "US10Y", "GLD", "USO", "BTC_DVOL"]:
        sub = joined[["BTC", "ETH", "SOL", "MacroTrend", "CS50", col]].dropna()
        c_all = float(sub["BTC"].corr(sub[col]))
        sub_c = sub.loc[calm.reindex(sub.index, fill_value=False)]
        sub_s = sub.loc[stress.reindex(sub.index, fill_value=False)]
        c_calm = float(sub_c["BTC"].corr(sub_c[col])) if len(sub_c) > 10 else float("nan")
        c_str = float(sub_s["BTC"].corr(sub_s[col])) if len(sub_s) > 10 else float("nan")
        c_y0 = float(y0["BTC"].corr(y0[col]))
        c_y1 = float(y1["BTC"].corr(y1[col]))
        c_y2 = float(y2["BTC"].corr(y2[col]))
        print(
            f"  {col:<10} | {c_all:+8.2f} {c_calm:+6.2f} {c_str:+7.2f} | "
            f"{c_y0:+7.2f} {c_y1:+7.2f} {c_y2:+7.2f} | "
            f"{float(sub['ETH'].corr(sub[col])):+6.2f} {float(sub['SOL'].corr(sub[col])):+6.2f} "
            f"{float(sub['MacroTrend'].corr(sub[col])):+7.2f} {float(sub['CS50'].corr(sub[col])):+6.2f}"
        )
    print(f"  (Sample: N={len(joined)} US trading days; Calm={int(calm.sum())}, Stress VIX>22={int(stress.sum())})")


def run_section2_predictive_ic(
    btc_1h: pd.Series,
    mt_eq: pd.Series,
    cs_eq: pd.Series,
    macro_1h: pd.DataFrame,
) -> None:
    print("\n" + "=" * 114)
    print("SECTION 2: STRICT T+1 / T+2 CAUSAL PREDICTIVE RANK IC (Signal at Day t -> Future 7d/14d/30d Return)")
    print("=" * 114)

    # Sample strictly at UTC 00:00 daily (non-overlapping horizon t-stat adjusted by sqrt(N_eff))
    d_idx = macro_1h.resample("1D").first().index
    feat_d = macro_1h.resample("1D").first().loc["2024-01-15":"2026-11-01"]
    btc_d = btc_1h.resample("1D").first().reindex(d_idx)
    mt_d = mt_eq.resample("1D").first().reindex(d_idx)
    cs_d = cs_eq.resample("1D").first().reindex(d_idx)

    fwd_targets = {
        "BTC_7d": btc_d.shift(-7) / btc_d - 1.0,
        "BTC_14d": btc_d.shift(-14) / btc_d - 1.0,
        "BTC_30d": btc_d.shift(-30) / btc_d - 1.0,
        "MT_14d": mt_d.shift(-14) / mt_d - 1.0,
        "MT_30d": mt_d.shift(-30) / mt_d - 1.0,
        "CS50_14d": cs_d.shift(-14) / cs_d - 1.0,
    }
    horizons = {"BTC_7d": 7, "BTC_14d": 14, "BTC_30d": 30, "MT_14d": 14, "MT_30d": 30, "CS50_14d": 14}

    print(
        f"  {'Feature (Strict T+1)':<18} | {'BTC_7d (t)':>12} | {'BTC_14d (t)':>12} | "
        f"{'BTC_30d (t)':>12} | {'MT_14d (t)':>12} | {'MT_30d (t)':>12} | {'CS50_14d':>10}"
    )
    print("  " + "-" * 106)

    for col in [
        "stab_7d",
        "stab_30d",
        "stab_top2_30d",
        "stab_accel",
        "fed_liq_30d",
        "fed_liq_60d",
        "vix",
        "vix_5d_chg",
        "vix_z60",
        "hy_oas",
        "hy_oas_20d",
        "hyg_20d",
        "qqq_20d",
        "qqq_60d",
        "dxy_20d",
        "us10y_20d",
        "gld_20d",
        "uso_20d",
        "btc_dvol",
        "dvol_14d_chg",
        "dvol_z60",
    ]:
        parts = []
        for tname, tser in fwd_targets.items():
            pair = pd.concat([feat_d[col], tser.reindex(feat_d.index)], axis=1).dropna()
            if len(pair) < 60:
                parts.append(f"{'n/a':>12}" if tname != "CS50_14d" else f"{'n/a':>10}")
                continue
            ic = float(spearmanr(pair.iloc[:, 0], pair.iloc[:, 1]).statistic)
            # Effective independent sample size = N / horizon (conservative non-overlapping t-stat!)
            n_eff = max(2.0, float(len(pair)) / float(horizons[tname]))
            t_stat = ic * math.sqrt(n_eff - 2.0) / math.sqrt(max(1e-6, 1.0 - ic * ic))
            if tname == "CS50_14d":
                parts.append(f"{ic:+5.2f}({t_stat:+4.1f})")
            else:
                parts.append(f"{ic:+5.2f}({t_stat:+5.1f})")
        print(f"  {col:<18} | " + " | ".join(parts))


def apply_macro_overlay(
    w_base: pd.DataFrame,
    macro_1h: pd.DataFrame,
    mode: str,
    *,
    max_gross: float = 1.25,
) -> pd.DataFrame:
    """Apply strictly causal T+1/T+2 external macro regime scaling to MacroTrend weights."""
    m = macro_1h.reindex(w_base.index).ffill()
    w = w_base.copy()
    n = len(w)
    long_mult = np.ones(n, dtype=float)
    short_mult = np.ones(n, dtype=float)

    if mode == "O1_Stab_Regime":
        # Strong stablecoin minting (>2%/30d) boosts longs & mutes shorts; contraction (<0%) flips cautious
        s30 = m["stab_30d"].fillna(0.0).to_numpy(dtype=float)
        long_mult = np.where(s30 < 0.0, 0.45, np.where(s30 > 0.02, 1.15, 1.0))
        short_mult = np.where(s30 < 0.0, 1.35, np.where(s30 > 0.02, 0.35, 1.0))
    elif mode == "O2_Stab_BrakeOnly":
        # Pure reduce-only brake when 30d stablecoin supply is flat/shrinking (<0.5%/30d)
        s30 = m["stab_30d"].fillna(0.01).to_numpy(dtype=float)
        long_mult = np.where(s30 < 0.005, 0.50, 1.0)
    elif mode == "O3_VIX_Brake":
        # Risk-Off brake when VIX > 25 or 5-day VIX surge > 35%
        vix = m["vix"].fillna(18.0).to_numpy(dtype=float)
        v5 = m["vix_5d_chg"].fillna(0.0).to_numpy(dtype=float)
        risk_off = (vix > 25.0) | (v5 > 0.35)
        long_mult = np.where(risk_off, 0.45, 1.0)
    elif mode == "O4_HYOAS_Brake":
        # Credit stress brake: HY OAS widening > 0.35% over 20d
        oas20 = m["hy_oas_20d"].fillna(0.0).to_numpy(dtype=float)
        long_mult = np.where(oas20 > 0.35, 0.50, 1.0)
    elif mode == "O5_QQQ_Confirm":
        # Equity trend confirmation: halve longs when QQQ < EMA60
        q_ok = m["qqq_above_ema60"].fillna(1.0).to_numpy(dtype=float)
        long_mult = np.where(q_ok < 0.5, 0.50, 1.0)
        short_mult = np.where(q_ok < 0.5, 1.25, 0.50)
    elif mode == "O6_DVOL_Brake":
        # Implied volatility spike brake
        dv = m["btc_dvol"].fillna(55.0).to_numpy(dtype=float)
        dv14 = m["dvol_14d_chg"].fillna(0.0).to_numpy(dtype=float)
        stress = (dv > 72.0) | (dv14 > 15.0)
        long_mult = np.where(stress, 0.55, 1.0)
        short_mult = np.where(stress, 0.75, 1.0)
    elif mode == "O7_FedLiq_Tilt":
        # Fed Net Liquidity 60d expansion vs contraction
        fl60 = m["fed_liq_60d"].fillna(0.0).to_numpy(dtype=float)
        long_mult = np.where(fl60 < -100.0, 0.60, np.where(fl60 > 100.0, 1.15, 1.0))
    elif mode == "O8_Combo_StabVIX":
        s30 = m["stab_30d"].fillna(0.01).to_numpy(dtype=float)
        vix = m["vix"].fillna(18.0).to_numpy(dtype=float)
        v5 = m["vix_5d_chg"].fillna(0.0).to_numpy(dtype=float)
        lm = np.where(s30 < 0.005, 0.55, np.where(s30 > 0.02, 1.15, 1.0))
        lm = np.where((vix > 25.0) | (v5 > 0.35), lm * 0.55, lm)
        long_mult = lm
        short_mult = np.where(s30 < 0.0, 1.25, np.where(s30 > 0.02, 0.40, 1.0))
    elif mode == "O9_Combo_StabQQQ":
        s30 = m["stab_30d"].fillna(0.01).to_numpy(dtype=float)
        q_ok = m["qqq_above_ema60"].fillna(1.0).to_numpy(dtype=float)
        lm = np.where(s30 < 0.005, 0.55, 1.0) * np.where(q_ok < 0.5, 0.60, 1.0)
        long_mult = lm
        short_mult = np.where((s30 < 0.0) & (q_ok < 0.5), 1.40, 1.0)

    arr = w.to_numpy(dtype=float)
    scaled = np.where(arr > 0.0, arr * long_mult[:, None], arr * short_mult[:, None])
    gross = np.sum(np.abs(scaled), axis=1)
    cap = np.where(gross > max_gross, max_gross / np.maximum(gross, 1e-12), 1.0)
    scaled = scaled * cap[:, None]
    return pd.DataFrame(scaled, index=w.index, columns=w.columns)


def main() -> None:
    c0, _, v0, f0 = load_vision_dir(DIR_2024)
    c1, _, v1, f1 = load_vision_dir(DIR_2025)
    c2, _, v2, f2 = load_vision_dir(DIR_2026)

    coins_44 = sorted(set(c0) & set(c1) & set(c2))
    n0 = len(v0[coins_44[0]])
    n1 = len(v1[coins_44[0]])
    v36, f36 = stitch_two_years(v0, f0, v1, f1, coins_44)
    v36, f36 = stitch_two_years(v36, f36, v2, f2, coins_44)
    idx = v36[coins_44[0]].index
    mid_y0, mid_y1 = n0, n0 + n1

    ohlcv_44 = {c: v36[c][["open", "high", "low", "close", "volume"]].copy() for c in coins_44}
    ohlcv_4 = {c: ohlcv_44[c] for c in MACRO_TREND_MAJORS}
    f_4 = {c: f36[c] for c in MACRO_TREND_MAJORS}
    cons_44 = load_constraints_map(coins_44)
    cons_4 = {c: cons_44[c] for c in MACRO_TREND_MAJORS}
    costs = make_cost_configs(24)

    macro_1h, daily_raw = load_strict_causal_macro_hourly(idx)

    # Production baselines (zero tuning)
    cfg_mt = MacroTrendConfig(short_scale=0.40)
    w_mt_4 = generate_macro_trend_weights(ohlcv_4, cfg_mt)
    w_cs50 = generate_cs_neutral_weights(v36, CSNeutralConfig(), funding_map=f36).reindex(
        columns=coins_44, fill_value=0.0
    )

    _, res_mt_base = eval_mn("MT_Base", ohlcv_4, w_mt_4, costs["Maker"], f_4, cons_4)
    _, res_cs_base = eval_mn("CS50_Base", ohlcv_44, w_cs50, costs["Maker"], f36, cons_44)

    # Section 1 & 2
    run_section1_correlations(
        ohlcv_4["BTC"]["close"],
        ohlcv_4["ETH"]["close"],
        ohlcv_4["SOL"]["close"],
        res_mt_base.equity_curve,
        res_cs_base.equity_curve,
        daily_raw,
    )
    run_section2_predictive_ic(
        ohlcv_4["BTC"]["close"],
        res_mt_base.equity_curve,
        res_cs_base.equity_curve,
        macro_1h,
    )

    # Causality audit on macro overlay
    sub_4 = {c: ohlcv_4[c].iloc[:1500] for c in MACRO_TREND_MAJORS}
    assert verify_zero_lookahead(
        lambda d: apply_macro_overlay(
            generate_macro_trend_weights(d, cfg_mt),
            macro_1h.reindex(d["BTC"].index),
            "O8_Combo_StabVIX",
        ),
        sub_4,
        cutoff_ratio=0.82,
    )
    assert verify_extension_invariance(
        lambda d: apply_macro_overlay(
            generate_macro_trend_weights(d, cfg_mt),
            macro_1h.reindex(d["BTC"].index),
            "O8_Combo_StabVIX",
        ),
        sub_4,
        cut_fracs=(0.78, 0.88),
    )
    print("\nOverlay Causality Audit: verify_zero_lookahead=PASS, extension_invariance=PASS (<1e-12)")

    # Section 3: External Macro Overlays on Production MacroTrend (36m Maker & Taker)
    modes = [
        "Base_MacroTrend",
        "O1_Stab_Regime",
        "O2_Stab_BrakeOnly",
        "O3_VIX_Brake",
        "O4_HYOAS_Brake",
        "O5_QQQ_Confirm",
        "O6_DVOL_Brake",
        "O7_FedLiq_Tilt",
        "O8_Combo_StabVIX",
        "O9_Combo_StabQQQ",
    ]
    w_variants = {
        m: (w_mt_4 if m == "Base_MacroTrend" else apply_macro_overlay(w_mt_4, macro_1h, m))
        for m in modes
    }

    for clbl in ("Maker", "Taker"):
        bt_c = costs[clbl]
        print(f"\n=== SECTION 3: External Macro Overlays on MacroTrend [{clbl}] (36m, 4 Majors) ===")
        print(
            f"  {'Variant':<20} | {'Y0(23-24)':>12} | {'Y1(24-25)':>12} | {'Y2(25-26)':>12} | "
            f"{'36mCum':>8} {'CAGR':>6} {'Sh':>5} {'DD':>5} {'Cal':>5} {'TO':>4} {'PosQ':>5} {'p(>B)':>6}"
        )
        print("  " + "-" * 120)
        base_eq = None
        for mname, wm in w_variants.items():
            st, res = eval_mn(mname, ohlcv_4, wm, bt_c, f_4, cons_4)
            eq = res.equity_curve
            y0 = slice_metrics(eq, WARMUP_MT, mid_y0, "Y0")
            y1 = slice_metrics(eq, mid_y0, mid_y1, "Y1")
            y2 = slice_metrics(eq, mid_y1, None, "Y2")
            cagr, cal = annual_cagr_calmar(eq, st, warmup=WARMUP_MT)
            pos_q, _ = eval_quarter_stats(eq, n_q=12, warmup=WARMUP_MT)
            if base_eq is None:
                base_eq = eq
                p_str = "  ref "
            else:
                bt_d = block_bootstrap_sharpe_ci(eq, ref_eq=base_eq, warmup=WARMUP_MT)
                p_str = f"{bt_d['p_diff_le_zero']:6.3f}"
            print(
                f"  {mname:<20} | "
                f"{y0.ret_pct:+5.1f}%/{y0.sharpe:4.2f} | "
                f"{y1.ret_pct:+5.1f}%/{y1.sharpe:4.2f} | "
                f"{y2.ret_pct:+5.1f}%/{y2.sharpe:4.2f} | "
                f"{st.ret:+7.1f}% {cagr:+5.1f}% {st.sharpe:5.2f} {st.max_dd:4.1f}% "
                f"{cal:5.2f} {st.turnover:4.0f} {pos_q:>2}/12 {p_str}"
            )

    # Section 4: Check 25% MacroTrend(Overlay) + 75% CS50 AND Macro Brake on pure CS50
    print("\n=== SECTION 4: Portfolio Impact on 25% MacroTrend + 75% CS50 & Pure CS50 [Maker] ===")
    print(
        f"  {'Portfolio':<26} | {'Y0(23-24)':>12} | {'Y1(24-25)':>12} | {'Y2(25-26)':>12} | "
        f"{'36mCum':>8} {'CAGR':>6} {'Sh':>5} {'DD':>5} {'Cal':>5} {'PosQ':>5} {'p(>B)':>6}"
    )
    print("  " + "-" * 120)
    # CS50 with VIX/DVOL risk-off de-leveraging check
    vix_s = macro_1h["vix"].fillna(18.0).to_numpy()
    cs_vix_brake = w_cs50.mul(np.where(vix_s > 25.0, 0.5, 1.0), axis=0)

    port_list = [
        ("100% CS50 (Base)", w_cs50),
        ("100% CS50 + VIX>25 Brake", cs_vix_brake),
        ("25% MT_Base + 75% CS50", 0.25 * w_mt_4.reindex(columns=coins_44, fill_value=0.0) + 0.75 * w_cs50),
        ("25% MT_StabReg + 75% CS50", 0.25 * w_variants["O1_Stab_Regime"].reindex(columns=coins_44, fill_value=0.0) + 0.75 * w_cs50),
        ("25% MT_VIXBrk  + 75% CS50", 0.25 * w_variants["O3_VIX_Brake"].reindex(columns=coins_44, fill_value=0.0) + 0.75 * w_cs50),
        ("25% MT_QQQConf + 75% CS50", 0.25 * w_variants["O5_QQQ_Confirm"].reindex(columns=coins_44, fill_value=0.0) + 0.75 * w_cs50),
        ("25% MT_StabVIX + 75% CS50", 0.25 * w_variants["O8_Combo_StabVIX"].reindex(columns=coins_44, fill_value=0.0) + 0.75 * w_cs50),
    ]
    ref_blend_eq = None
    for pname, wp in port_list:
        st, res = eval_mn(pname, ohlcv_44, wp, costs["Maker"], f36, cons_44)
        eq = res.equity_curve
        y0 = slice_metrics(eq, WARMUP_MT, mid_y0, "Y0")
        y1 = slice_metrics(eq, mid_y0, mid_y1, "Y1")
        y2 = slice_metrics(eq, mid_y1, None, "Y2")
        cagr, cal = annual_cagr_calmar(eq, st, warmup=WARMUP_MT)
        pos_q, _ = eval_quarter_stats(eq, n_q=12, warmup=WARMUP_MT)
        if pname == "25% MT_Base + 75% CS50":
            ref_blend_eq = eq
            p_str = " refB "
        elif pname.startswith("100% CS50"):
            p_str = (
                " refC "
                if pname == "100% CS50 (Base)"
                else f"{block_bootstrap_sharpe_ci(eq, ref_eq=res_cs_base.equity_curve, warmup=WARMUP_MT)['p_diff_le_zero']:6.3f}"
            )
        else:
            assert ref_blend_eq is not None
            p_str = f"{block_bootstrap_sharpe_ci(eq, ref_eq=ref_blend_eq, warmup=WARMUP_MT)['p_diff_le_zero']:6.3f}"
        print(
            f"  {pname:<26} | "
            f"{y0.ret_pct:+5.1f}%/{y0.sharpe:4.2f} | "
            f"{y1.ret_pct:+5.1f}%/{y1.sharpe:4.2f} | "
            f"{y2.ret_pct:+5.1f}%/{y2.sharpe:4.2f} | "
            f"{st.ret:+7.1f}% {cagr:+5.1f}% {st.sharpe:5.2f} {st.max_dd:4.1f}% "
            f"{cal:5.2f} {pos_q:>2}/12 {p_str}"
        )


if __name__ == "__main__":
    main()
