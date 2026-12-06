"""Strict zero-lookahead empirical audit of #4 Medium-Horizon Beta-Neutral Multi-Factor.

Tests whether expanding breadth from 18 coins (`U_18`) to 50 liquid Binance USDT-M
perpetuals (`U_ALL`) and blending medium-horizon orthogonal factors (`ResidMom`,
`DistHigh`, `TakerCVD`, `SkipMom`, `SharpeMom`, `Carry`, `Prem`) improves standalone
Market-Neutral Sharpe and lifts the production `B1_V5_Prod` portfolio (`mkt_all_5m` +
`4h RSI < 35`) vs static scaling (`ConstScale_75pct`).

All `src/` files remain untouched.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from audit_derivatives_alpha import (
    COINS_18,
    load_funding_and_constraints,
    load_vision_universe,
    make_cost_configs,
)
from audit_market_neutral_alphas import (
    MNStats,
    build_cs_weights,
    compute_causal_beta_and_residuals,
    eval_mn,
    print_mn_table,
)

from quant.backtest.futures_engine import (
    FuturesSymbolConstraints,
    verify_extension_invariance,
    verify_zero_lookahead,
)
from quant.strategies.futures_pro import (
    FuturesProConfig,
    _chandelier_direction_with_stops,
    align_causal_funding,
    compute_crowding_scores,
    generate_futures_pro_weights,
)

VISION_DIR = Path("data/raw/binance_vision")


@dataclass
class BlendAuditStats:
    name: str
    ret: float
    sharpe: float
    max_dd: float
    calmar: float
    corr_v5: float
    pos_5: int
    pos_10: int
    turnover: float
    fund_pct: float
    cost_pct: float


def discover_full_universe(min_cov: float = 0.98) -> list[str]:
    """Return sorted coins in `data/raw/binance_vision` meeting >= min_cov bar coverage."""
    files = sorted(VISION_DIR.glob("*_1h_merged.parquet"))
    lengths: dict[str, int] = {}
    for f in files:
        coin = f.name.replace("_1h_merged.parquet", "")
        if not (VISION_DIR / f"{coin}_funding.parquet").exists():
            continue
        df = pd.read_parquet(f, columns=["close"])
        lengths[coin] = len(df)
    if not lengths:
        raise RuntimeError("No merged vision files found.")
    max_bars = max(lengths.values())
    kept = [c for c, n in lengths.items() if n >= int(max_bars * min_cov)]
    return sorted(kept)


def cs_zscore(df: pd.DataFrame, clip: float = 3.0) -> pd.DataFrame:
    """Strictly causal bar-by-bar cross-sectional z-score."""
    mean = df.mean(axis=1)
    std = df.std(axis=1).replace(0.0, np.nan)
    z = df.sub(mean, axis=0).div(std, axis=0)
    return z.clip(lower=-clip, upper=clip).fillna(0.0)


def cs_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal bar-by-bar cross-sectional percentile rank centered at 0."""
    return (df.rank(axis=1, pct=True) - 0.5).fillna(0.0)


def build_factor_library(
    v_map: dict[str, pd.DataFrame],
    funding: dict[str, pd.Series],
    coins: list[str],
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """Compute strictly causal medium-horizon cross-sectional factors on `coins`."""
    idx = v_map[coins[0]].index
    closes = pd.DataFrame(
        {c: v_map[c]["close"].reindex(idx).ffill() for c in coins}, index=idx
    )
    highs = pd.DataFrame(
        {c: v_map[c]["high"].reindex(idx).ffill() for c in coins}, index=idx
    )
    rets = closes.pct_change()
    daily_vol = (
        rets.ewm(span=48, min_periods=24, adjust=False).std() * math.sqrt(24.0)
    ).clip(lower=1e-4)

    betas_ew, resid_ew = compute_causal_beta_and_residuals(
        rets, beta_win=168, mkt_mode="ew18"
    )

    cvd = pd.DataFrame(
        {c: v_map[c]["cvd_usd"].reindex(idx).fillna(0.0) for c in coins}, index=idx
    )
    qvol = pd.DataFrame(
        {c: v_map[c]["quote_volume"].reindex(idx).clip(lower=1.0).fillna(1.0) for c in coins},
        index=idx,
    )
    prem = pd.DataFrame(
        {c: v_map[c]["premium_close"].reindex(idx).ffill().fillna(0.0) for c in coins},
        index=idx,
    )
    fund_al = align_causal_funding(funding, coins, idx)
    fund = pd.DataFrame({c: fund_al[c].reindex(idx).fillna(0.0) for c in coins}, index=idx)

    factors: dict[str, pd.DataFrame] = {}

    # F1: Residual Momentum
    for w in (72, 120, 168, 240, 336):
        factors[f"F1_ResidMom_{w}h"] = (
            resid_ew.rolling(w, min_periods=max(48, w // 2)).sum() / daily_vol
        )

    # F2: Distance to Rolling High (George-Hwang breakout strength)
    for w in (168, 336, 720):
        roll_hi = highs.rolling(w, min_periods=max(72, w // 3)).max().clip(lower=1e-12)
        factors[f"F2_DistHigh_{w}h"] = (closes / roll_hi - 1.0) / daily_vol

    # F3: Taker Order-Flow CVD Ratio Momentum
    for w in (72, 168):
        cvd_s = cvd.rolling(w, min_periods=24).sum()
        qv_s = qvol.rolling(w, min_periods=24).sum().clip(lower=1.0)
        factors[f"F3_TakerCVD_{w}h"] = cvd_s / qv_s

    # F4: Skip-Hour Residual Momentum (omits most recent 12h/24h reversal noise)
    for w, skip in ((168, 12), (336, 24)):
        win = w - skip
        factors[f"F4_SkipMom_{w}_{skip}"] = (
            resid_ew.shift(skip).rolling(win, min_periods=max(48, win // 2)).sum() / daily_vol
        )

    # F5: Risk-Adjusted Price Momentum (Sharpe Momentum)
    for w in (168, 336):
        mp = max(48, w // 2)
        mu = rets.rolling(w, min_periods=mp).mean()
        sd = rets.rolling(w, min_periods=mp).std().clip(lower=1e-4)
        factors[f"F5_SharpeMom_{w}h"] = mu / sd

    # F6: Funding Carry & Perp Basis (contrarian short crowded longs)
    for w in (72, 168):
        factors[f"F6_Carry_{w}h"] = -fund.rolling(w, min_periods=8).mean()
    for w in (24, 72):
        factors[f"F6_Prem_{w}h"] = -prem.rolling(w, min_periods=6).mean()

    return factors, daily_vol, betas_ew


def n_fold_positive(eq: pd.Series, n_folds: int = 10, warmup: int = 504) -> int:
    sub = eq.iloc[warmup:]
    edges = np.linspace(0, len(sub), n_folds + 1, dtype=int)
    pos = 0
    for k in range(n_folds):
        seg = sub.iloc[edges[k] : edges[k + 1]]
        r = seg.pct_change().dropna()
        if len(r) >= 24 and float(r.mean()) > 0.0:
            pos += 1
    return pos


def block_bootstrap_sharpe_ci(
    eq: pd.Series,
    ref_eq: pd.Series | None = None,
    *,
    warmup: int = 504,
    block_bars: int = 120,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """5,000x 5-day (120h) block bootstrap of annualized Sharpe & Sharpe diff vs ref."""
    r = eq.iloc[warmup:].pct_change().dropna().to_numpy(dtype=float)
    n = len(r)
    n_blocks = max(1, math.ceil(n / block_bars))
    rng = np.random.default_rng(seed)
    max_start = max(1, n - block_bars + 1)

    r_ref = (
        ref_eq.iloc[warmup:].pct_change().dropna().to_numpy(dtype=float)
        if ref_eq is not None
        else None
    )
    if r_ref is not None and len(r_ref) != n:
        m = min(n, len(r_ref))
        r = r[-m:]
        r_ref = r_ref[-m:]
        n = m
        n_blocks = max(1, math.ceil(n / block_bars))
        max_start = max(1, n - block_bars + 1)

    sh_boot = np.empty(n_boot, dtype=float)
    diff_boot = np.empty(n_boot, dtype=float)
    ann = math.sqrt(8760.0)

    for b in range(n_boot):
        starts = rng.integers(0, max_start, size=n_blocks)
        idx_arr = np.concatenate([np.arange(s, s + block_bars) for s in starts])[:n]
        samp = r[idx_arr]
        sd = float(np.std(samp))
        sh_b = (float(np.mean(samp)) / sd) * ann if sd > 1e-12 else 0.0
        sh_boot[b] = sh_b
        if r_ref is not None:
            samp_ref = r_ref[idx_arr]
            sd_ref = float(np.std(samp_ref))
            sh_r = (float(np.mean(samp_ref)) / sd_ref) * ann if sd_ref > 1e-12 else 0.0
            diff_boot[b] = sh_b - sh_r

    out = {
        "sh_med": float(np.median(sh_boot)),
        "sh_ci_lo": float(np.quantile(sh_boot, 0.025)),
        "sh_ci_hi": float(np.quantile(sh_boot, 0.975)),
        "p_le_zero": float(np.mean(sh_boot <= 0.0)),
    }
    if r_ref is not None:
        out["diff_med"] = float(np.median(diff_boot))
        out["diff_ci_lo"] = float(np.quantile(diff_boot, 0.025))
        out["diff_ci_hi"] = float(np.quantile(diff_boot, 0.975))
        out["p_diff_le_zero"] = float(np.mean(diff_boot <= 0.0))
    return out


def print_breadth_comparison(
    rows_18: list[MNStats],
    rows_50: list[MNStats],
    mode_lbl: str,
) -> None:
    print(f"\n=== Section 1: Standalone Factor Breadth Comparison (U_18 vs U_50) [{mode_lbl}] ===")
    print(
        f"{'Factor':<18} | {'U18 Ret%':>8} {'U18 Sh':>6} {'U18 DD':>6} {'CorV5':>5} | "
        f"{'U50 Ret%':>8} {'U50 Sh':>6} {'U50 DD':>6} {'Cal':>5} {'TO':>6} {'PosF':>5} {'CorV5':>5}"
    )
    print("-" * 116)
    map18 = {r.name: r for r in rows_18}
    for r50 in rows_50:
        r18 = map18[r50.name]
        print(
            f"{r50.name:<18} | {r18.ret:>+7.2f}% {r18.sharpe:>6.2f} "
            f"{r18.max_dd:>5.2f}% {r18.corr_v5:>+5.2f} | "
            f"{r50.ret:>+7.2f}% {r50.sharpe:>6.2f} {r50.max_dd:>5.2f}% "
            f"{r50.calmar:>5.2f} {r50.turnover:>6.1f} {r50.pos_folds:>2}/5  {r50.corr_v5:>+5.2f}"
        )


def run_section4_causal_audit(
    v_all: dict[str, pd.DataFrame],
    ohlcv_all: dict[str, pd.DataFrame],
    funding_all: dict[str, pd.Series],
    coins_all: list[str],
) -> None:
    print("\n=== Section 4: Strict Zero-Lookahead & Extension-Invariance Audit (U_50) ===")

    def _mf_from_ohlcv(ohlcv_sub: dict[str, pd.DataFrame]) -> pd.DataFrame:
        c_df = pd.DataFrame({c: ohlcv_sub[c]["close"] for c in coins_all}).sort_index().ffill()
        h_df = pd.DataFrame({c: ohlcv_sub[c]["high"] for c in coins_all}).sort_index().ffill()
        r_df = c_df.pct_change()
        vol_df = (r_df.ewm(span=48, min_periods=24, adjust=False).std() * math.sqrt(24.0)).clip(
            lower=1e-4
        )
        betas, resid = compute_causal_beta_and_residuals(r_df, beta_win=168, mkt_mode="ew18")
        f_resid = resid.rolling(168, min_periods=84).sum() / vol_df
        f_dist = (c_df / h_df.rolling(336, min_periods=112).max().clip(lower=1e-12) - 1.0) / vol_df
        f_sh = (
            r_df.rolling(336, min_periods=168).mean()
            / r_df.rolling(336, min_periods=168).std().clip(lower=1e-4)
        )
        sig = (cs_zscore(f_resid) + cs_zscore(f_dist) + cs_zscore(f_sh)) / 3.0
        return build_cs_weights(
            sig,
            mode="rank",
            vol_df=vol_df,
            beta_df=betas,
            gross_target=1.0,
            max_single=0.08,
            rebal_every=48,
            buffer=0.02,
            warmup=240,
        )

    verify_zero_lookahead(_mf_from_ohlcv, ohlcv_all)
    verify_extension_invariance(_mf_from_ohlcv, ohlcv_all)
    print("  PASS verify_zero_lookahead & verify_extension_invariance (<1e-12): MF_OHLCV_50")

    # Mutate CVD, premium, and funding strictly after cutoff and verify <= cutoff weights identical
    idx_full = v_all[coins_all[0]].index
    cutoff = 5000
    cut_ts = idx_full[cutoff]

    def _full_mf_weights(
        v_map: dict[str, pd.DataFrame], fund_map: dict[str, pd.Series]
    ) -> pd.DataFrame:
        facs, dvol, betas = build_factor_library(v_map, fund_map, coins_all)
        sig = (
            cs_zscore(facs["F1_ResidMom_168h"])
            + cs_zscore(facs["F2_DistHigh_336h"])
            + cs_zscore(facs["F3_TakerCVD_168h"])
            + cs_zscore(facs["F6_Carry_168h"])
        ) / 4.0
        return build_cs_weights(
            sig,
            mode="rank",
            vol_df=dvol,
            beta_df=betas,
            gross_target=1.0,
            max_single=0.08,
            rebal_every=48,
            buffer=0.02,
            warmup=240,
        )

    w_full = _full_mf_weights(v_all, funding_all)
    v_mut: dict[str, pd.DataFrame] = {}
    for c, df in v_all.items():
        d2 = df.copy()
        after = d2.index > cut_ts
        d2.loc[after, ["open", "high", "low", "close", "volume"]] *= 2.3
        d2.loc[after, "cvd_usd"] = -d2.loc[after, "cvd_usd"] * 9.0
        d2.loc[after, "premium_close"] = -d2.loc[after, "premium_close"] * 5.0
        v_mut[c] = d2
    f_mut = {c: s.where(s.index <= cut_ts, -s * 5.0) for c, s in funding_all.items()}
    w_mut = _full_mf_weights(v_mut, f_mut)
    pd.testing.assert_frame_equal(
        w_full.iloc[: cutoff + 1], w_mut.iloc[: cutoff + 1], rtol=1e-10, atol=1e-12
    )
    print(
        "  PASS future OHLCV + CVD + Premium + Funding mutation invariance (<1e-12): MF_All4_50"
    )


def main() -> None:
    coins_all = discover_full_universe(min_cov=0.98)
    print(f"Discovered {len(coins_all)} eligible 1h coins (>=98% coverage): {coins_all}")
    if len(coins_all) < 35:
        raise RuntimeError(f"Need >=35 coins, found only {len(coins_all)}")

    v_all = load_vision_universe("1h", coins_all)
    v_18 = {c: v_all[c] for c in COINS_18}
    funding_all, raw_constraints = load_funding_and_constraints(coins_all)
    constraints_all: dict[str, FuturesSymbolConstraints] = {
        c: raw_constraints.get(c, FuturesSymbolConstraints()) for c in coins_all
    }
    constraints_18 = {c: constraints_all[c] for c in COINS_18}
    ohlcv_all = {
        c: df[["open", "high", "low", "close", "volume"]].copy() for c, df in v_all.items()
    }
    ohlcv_18 = {c: ohlcv_all[c] for c in COINS_18}

    costs = make_cost_configs(24)
    print(
        "Cost presets: "
        f"Taker(fee={costs['Taker'].taker_fee * 1e4:.1f}bps, "
        f"slip={costs['Taker'].slippage * 1e4:.1f}bps, "
        f"alt_mult={costs['Taker'].alt_slippage_mult}) | "
        f"Maker(fee={costs['Maker'].taker_fee * 1e4:.1f}bps, "
        f"slip={costs['Maker'].slippage * 1e4:.1f}bps, "
        f"alt_mult={costs['Maker'].alt_slippage_mult})"
    )

    # ---- Production B1_V5_Prod baseline (COINS_18, mkt_all_5m + 4h RSI<35) ---
    idx = ohlcv_18["BTC"].index
    cfg_prod = FuturesProConfig()
    cs_5m = compute_crowding_scores(v_18, idx, funding_all, coins=COINS_18)
    _, chand_stops = _chandelier_direction_with_stops(ohlcv_18, cfg_prod)
    w_v5 = generate_futures_pro_weights(ohlcv_18, cfg_prod, crowding_scores=cs_5m)

    b1_t, res_v5_t = eval_mn(
        "B1_V5_Prod",
        ohlcv_18,
        w_v5,
        costs["Taker"],
        funding_all,
        constraints_18,
        stop_levels=chand_stops,
    )
    b1_m, res_v5_m = eval_mn(
        "B1_V5_Prod",
        ohlcv_18,
        w_v5,
        costs["Maker"],
        funding_all,
        constraints_18,
        stop_levels=chand_stops,
    )
    v5_dret_t = res_v5_t.equity_curve.iloc[504:].resample("1D").last().pct_change().dropna()
    v5_dret_m = res_v5_m.equity_curve.iloc[504:].resample("1D").last().pct_change().dropna()
    b1_t.corr_v5 = 1.0
    b1_m.corr_v5 = 1.0

    # ---- Build causal factor libraries on U_18 and U_ALL --------------------
    fac_18, dvol_18, betas_18 = build_factor_library(v_18, funding_all, COINS_18)
    fac_50, dvol_50, betas_50 = build_factor_library(v_all, funding_all, coins_all)

    # ---- Section 1: Standalone Single-Factor Audit (U_18 vs U_ALL) ----------
    s1_t_18: list[MNStats] = []
    s1_m_18: list[MNStats] = []
    s1_t_50: list[MNStats] = []
    s1_m_50: list[MNStats] = []

    for fname in fac_50:
        w18 = build_cs_weights(
            fac_18[fname],
            mode="rank",
            vol_df=dvol_18,
            beta_df=betas_18,
            gross_target=1.0,
            max_single=0.20,
            rebal_every=48,
            buffer=0.02,
            warmup=240,
        )
        w50 = build_cs_weights(
            fac_50[fname],
            mode="rank",
            vol_df=dvol_50,
            beta_df=betas_50,
            gross_target=1.0,
            max_single=0.08,
            rebal_every=48,
            buffer=0.02,
            warmup=240,
        )
        st18_t, _ = eval_mn(
            fname,
            ohlcv_18,
            w18,
            costs["Taker"],
            funding_all,
            constraints_18,
            v5_daily_ret=v5_dret_t,
        )
        st18_m, _ = eval_mn(
            fname,
            ohlcv_18,
            w18,
            costs["Maker"],
            funding_all,
            constraints_18,
            v5_daily_ret=v5_dret_m,
        )
        st50_t, _ = eval_mn(
            fname,
            ohlcv_all,
            w50,
            costs["Taker"],
            funding_all,
            constraints_all,
            v5_daily_ret=v5_dret_t,
        )
        st50_m, _ = eval_mn(
            fname,
            ohlcv_all,
            w50,
            costs["Maker"],
            funding_all,
            constraints_all,
            v5_daily_ret=v5_dret_m,
        )
        s1_t_18.append(st18_t)
        s1_m_18.append(st18_m)
        s1_t_50.append(st50_t)
        s1_m_50.append(st50_m)

    print_breadth_comparison(s1_t_18, s1_t_50, "Taker")
    print_breadth_comparison(s1_m_18, s1_m_50, "Maker")

    # ---- Section 2: Multi-Factor Blends & Execution Grid on U_ALL -----------
    z50 = {k: cs_zscore(df) for k, df in fac_50.items()}
    r50 = {k: cs_rank(df) for k, df in fac_50.items()}

    combo_signals: dict[str, pd.DataFrame] = {
        "MF_All4_Z": (
            z50["F1_ResidMom_168h"]
            + z50["F2_DistHigh_336h"]
            + z50["F3_TakerCVD_168h"]
            + z50["F6_Carry_168h"]
        )
        / 4.0,
        "MF_3MomFlow_Z": (
            z50["F1_ResidMom_168h"] + z50["F2_DistHigh_336h"] + z50["F3_TakerCVD_168h"]
        )
        / 3.0,
        "MF_3MomFlow_Rank": (
            r50["F1_ResidMom_168h"] + r50["F2_DistHigh_336h"] + r50["F3_TakerCVD_168h"]
        )
        / 3.0,
        "MF_SkipFlow_Z": (
            z50["F4_SkipMom_336_24"]
            + z50["F5_SharpeMom_336h"]
            + z50["F3_TakerCVD_168h"]
            + z50["F2_DistHigh_336h"]
        )
        / 4.0,
        "MF_Resid_CVD_Z": (z50["F1_ResidMom_168h"] + z50["F3_TakerCVD_168h"]) / 2.0,
        "MF_Resid_High_Z": (z50["F1_ResidMom_168h"] + z50["F2_DistHigh_336h"]) / 2.0,
        "MF_Carry_CVD_Resid_Z": (
            z50["F1_ResidMom_240h"] + z50["F3_TakerCVD_168h"] + z50["F6_Carry_168h"]
        )
        / 3.0,
    }

    s2_weights: dict[str, pd.DataFrame] = {}
    s2_t: list[MNStats] = []
    s2_m: list[MNStats] = []
    pos10_map: dict[str, tuple[int, int]] = {}

    for cname, sig in combo_signals.items():
        w_c = build_cs_weights(
            sig,
            mode="rank",
            vol_df=dvol_50,
            beta_df=betas_50,
            gross_target=1.0,
            max_single=0.08,
            rebal_every=48,
            buffer=0.02,
            warmup=240,
        )
        s2_weights[cname] = w_c
        st_t, res_t = eval_mn(
            cname,
            ohlcv_all,
            w_c,
            costs["Taker"],
            funding_all,
            constraints_all,
            v5_daily_ret=v5_dret_t,
        )
        st_m, res_m = eval_mn(
            cname,
            ohlcv_all,
            w_c,
            costs["Maker"],
            funding_all,
            constraints_all,
            v5_daily_ret=v5_dret_m,
        )
        s2_t.append(st_t)
        s2_m.append(st_m)
        pos10_map[cname] = (
            n_fold_positive(res_t.equity_curve, 10),
            n_fold_positive(res_m.equity_curve, 10),
        )

    # Parameter grid on top combo (ranked by Maker Sharpe in Part 2A)
    best_base_name = max(s2_m, key=lambda x: x.sharpe).name
    best_base_sig = combo_signals[best_base_name]
    print(f"\nTop base combo (Maker Sharpe) for execution sweep: {best_base_name}")

    grid_specs = [
        ("rank", 24, 0.02, 10),
        ("rank", 72, 0.02, 10),
        ("rank", 96, 0.02, 10),
        ("zscore", 48, 0.02, 10),
        ("top_k", 48, 0.02, 10),
        ("rank", 48, 0.00, 10),
        ("rank", 48, 0.04, 10),
        ("rank", 72, 0.04, 10),
    ]
    for mode, reb, buf, kl in grid_specs:
        lbl = f"{best_base_name[:12]}_{mode}_r{reb}_b{int(buf*100)}"
        w_g = build_cs_weights(
            best_base_sig,
            mode=mode,
            k_legs=kl,
            vol_df=dvol_50,
            beta_df=betas_50,
            gross_target=1.0,
            max_single=0.08,
            rebal_every=reb,
            buffer=buf,
            warmup=240,
        )
        s2_weights[lbl] = w_g
        st_t, res_t = eval_mn(
            lbl,
            ohlcv_all,
            w_g,
            costs["Taker"],
            funding_all,
            constraints_all,
            v5_daily_ret=v5_dret_t,
        )
        st_m, res_m = eval_mn(
            lbl,
            ohlcv_all,
            w_g,
            costs["Maker"],
            funding_all,
            constraints_all,
            v5_daily_ret=v5_dret_m,
        )
        s2_t.append(st_t)
        s2_m.append(st_m)
        pos10_map[lbl] = (
            n_fold_positive(res_t.equity_curve, 10),
            n_fold_positive(res_m.equity_curve, 10),
        )

    print_mn_table("Section 2A+2B: U_50 Multi-Factor Blends & Grid [Taker]", s2_t)
    print_mn_table("Section 2A+2B: U_50 Multi-Factor Blends & Grid [Maker]", s2_m)
    print("\n10-Fold Positive Months/Periods (out of 10):")
    for k, (p10_t, p10_m) in pos10_map.items():
        print(f"  {k:<28} | Taker={p10_t}/10 | Maker={p10_m}/10")

    # Select winning MF sleeve (by Maker Sharpe, and verify Taker robustness)
    best_mf_name = max(s2_m, key=lambda x: x.sharpe).name
    w_mf_best = s2_weights[best_mf_name]
    print(f"\nWinning MF50 Sleeve: {best_mf_name}")

    # ---- Section 3: Portfolio Blend with B1_V5_Prod -------------------------
    w_v5_50 = w_v5.reindex(columns=coins_all, fill_value=0.0)
    sec3_specs: dict[str, tuple[pd.DataFrame, dict[str, pd.DataFrame] | None]] = {
        "ConstScale_75pct": (0.75 * w_v5_50, chand_stops),
        f"MF50_{best_mf_name[:18]}": (w_mf_best, None),
        "V5_75 + MF50_25": (0.75 * w_v5_50 + 0.25 * w_mf_best, chand_stops),
        "V5_70 + MF50_30": (0.70 * w_v5_50 + 0.30 * w_mf_best, chand_stops),
        "V5_60 + MF50_40": (0.60 * w_v5_50 + 0.40 * w_mf_best, chand_stops),
        "V5_Add40_MF50": ((w_v5_50 + 0.40 * w_mf_best).clip(lower=-0.5, upper=0.5), chand_stops),
    }

    eq_store: dict[str, dict[str, pd.Series]] = {"Taker": {}, "Maker": {}}
    for mode_lbl, b1, dret, res_v5 in [
        ("Taker", b1_t, v5_dret_t, res_v5_t),
        ("Maker", b1_m, v5_dret_m, res_v5_m),
    ]:
        eq_store[mode_lbl]["B1_V5_Prod"] = res_v5.equity_curve
        rows3 = [b1]
        for lbl, (wv, stp) in sec3_specs.items():
            st, res = eval_mn(
                lbl,
                ohlcv_all,
                wv,
                costs[mode_lbl],
                funding_all,
                constraints_all,
                stop_levels=stp,
                v5_daily_ret=dret,
                v5_ref=b1,
            )
            rows3.append(st)
            eq_store[mode_lbl][lbl] = res.equity_curve
        print_mn_table(
            f"Section 3 (Portfolio Blend vs B1_V5_Prod & ConstScale_75pct) [{mode_lbl}]",
            rows3,
            compare_v5=True,
        )

    # ---- Section 4: Causal Audit + 5,000x 5-day Block Bootstrap -------------
    run_section4_causal_audit(v_all, ohlcv_all, funding_all, coins_all)

    print("\n=== Block Bootstrap Significance (5,000x 5-day / 120h blocks) ===")
    mf_key = f"MF50_{best_mf_name[:18]}"
    for mode_lbl in ("Maker", "Taker"):
        eq_v5 = eq_store[mode_lbl]["B1_V5_Prod"]
        eq_mf = eq_store[mode_lbl][mf_key]
        eq_b25 = eq_store[mode_lbl]["V5_75 + MF50_25"]
        eq_add = eq_store[mode_lbl]["V5_Add40_MF50"]
        bt_mf = block_bootstrap_sharpe_ci(eq_mf)
        bt_b25 = block_bootstrap_sharpe_ci(eq_b25, ref_eq=eq_v5)
        bt_add = block_bootstrap_sharpe_ci(eq_add, ref_eq=eq_v5)
        print(
            f"  [{mode_lbl}] {mf_key}: Sh_med={bt_mf['sh_med']:.2f} "
            f"CI95=[{bt_mf['sh_ci_lo']:.2f}, {bt_mf['sh_ci_hi']:.2f}] "
            f"P(Sh<=0)={bt_mf['p_le_zero']:.4f}"
        )
        print(
            f"  [{mode_lbl}] V5_75+MF50_25 vs V5: dSh_med={bt_b25['diff_med']:+.2f} "
            f"CI95=[{bt_b25['diff_ci_lo']:+.2f}, {bt_b25['diff_ci_hi']:+.2f}] "
            f"P(dSh<=0)={bt_b25['p_diff_le_zero']:.4f}"
        )
        print(
            f"  [{mode_lbl}] V5_Add40_MF50 vs V5: dSh_med={bt_add['diff_med']:+.2f} "
            f"CI95=[{bt_add['diff_ci_lo']:+.2f}, {bt_add['diff_ci_hi']:+.2f}] "
            f"P(dSh<=0)={bt_add['p_diff_le_zero']:.4f}"
        )


if __name__ == "__main__":
    main()
