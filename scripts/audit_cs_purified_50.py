"""Purified 50-coin beta-neutral multi-factor OOS & stress audit.

Removes negative `TakerCVD` and slow `336h+` momentum, evaluates clean orthogonal
breakout/residual-momentum/carry/premium blends, and tests H1/H2, quarterly, monthly,
blind walk-forward factor selection, rebalance clock phase, ex-Top5 concentration,
universe splits (`U_18` vs `U_32_Mid`), harsh slippage stress, portfolio blends with
production `B1_V5_Prod`, strict zero-lookahead (<1e-12), and 5,000x 5-day block bootstrap.

All `src/` files remain 100% untouched.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
from audit_cs_multifactor_50 import (
    block_bootstrap_sharpe_ci,
    build_factor_library,
    cs_zscore,
    discover_full_universe,
)
from audit_derivatives_alpha import (
    COINS_18,
    load_funding_and_constraints,
    load_vision_universe,
    make_cost_configs,
)
from audit_market_neutral_alphas import (
    MNStats,
    _neutralize_vec,
    build_cs_weights,
    compute_causal_beta_and_residuals,
    eval_mn,
    print_mn_table,
)

from quant.backtest.futures_engine import (
    FuturesBacktestConfig,
    FuturesSymbolConstraints,
    verify_extension_invariance,
    verify_zero_lookahead,
)
from quant.strategies.futures_pro import (
    FuturesProConfig,
    _chandelier_direction_with_stops,
    compute_crowding_scores,
    generate_futures_pro_weights,
)


@dataclass
class PeriodMetrics:
    label: str
    ret_pct: float
    sharpe: float
    max_dd_pct: float
    calmar: float
    bars: int


def slice_metrics(eq: pd.Series, start_bar: int, end_bar: int | None, label: str) -> PeriodMetrics:
    """Compute exact return, annualized Sharpe, MaxDD, and Calmar on `[start_bar:end_bar]`."""
    sub = eq.iloc[start_bar:end_bar]
    r = sub.pct_change().dropna()
    if len(r) < 24 or float(sub.iloc[0]) <= 0.0:
        return PeriodMetrics(label, 0.0, 0.0, 0.0, 0.0, len(sub))
    tot = (float(sub.iloc[-1]) / float(sub.iloc[0]) - 1.0) * 100.0
    sd = float(r.std())
    sh = (float(r.mean()) / sd) * math.sqrt(8760.0) if sd > 1e-12 else 0.0
    dd = float(((sub.cummax() - sub) / sub.cummax().replace(0.0, np.nan)).max()) * 100.0
    years = max(len(r) / 8760.0, 1e-6)
    ann_ret = (float(sub.iloc[-1]) / float(sub.iloc[0])) ** (1.0 / years) - 1.0
    cal = (ann_ret * 100.0) / dd if dd > 1e-9 else 0.0
    return PeriodMetrics(label, tot, sh, dd, cal, len(sub))


def split_h1_h2(eq: pd.Series, warmup: int = 504) -> tuple[PeriodMetrics, PeriodMetrics]:
    n_post = len(eq) - warmup
    mid = warmup + n_post // 2
    return (
        slice_metrics(eq, warmup, mid, "H1"),
        slice_metrics(eq, mid, None, "H2"),
    )


def pos_subperiods(eq: pd.Series, n_splits: int = 12, warmup: int = 504) -> int:
    sub = eq.iloc[warmup:]
    edges = np.linspace(0, len(sub), n_splits + 1, dtype=int)
    pos = 0
    for k in range(n_splits):
        seg = sub.iloc[edges[k] : edges[k + 1]]
        if len(seg) >= 24 and float(seg.iloc[-1]) > float(seg.iloc[0]):
            pos += 1
    return pos


def build_cs_weights_offset(
    signal_df: pd.DataFrame,
    *,
    mode: str = "rank",
    vol_df: pd.DataFrame | None = None,
    beta_df: pd.DataFrame | None = None,
    gross_target: float = 1.0,
    max_single: float = 0.08,
    rebal_every: int = 24,
    rebal_offset: int = 0,
    buffer: float = 0.02,
    warmup: int = 240,
) -> pd.DataFrame:
    """Identical to `build_cs_weights` with configurable UTC hour phase `rebal_offset`."""
    idx = signal_df.index
    cols = list(signal_df.columns)
    n_rows, n_cols = signal_df.shape
    raw_mat = signal_df.to_numpy(dtype=float)
    vol_mat = vol_df.reindex(idx).to_numpy(dtype=float) if vol_df is not None else None
    beta_mat = beta_df.reindex(idx).to_numpy(dtype=float) if beta_df is not None else None

    epoch = pd.Timestamp("1970-01-01", tz=idx.tz)
    epoch_hours = ((idx - epoch) // pd.Timedelta(hours=1)).to_numpy(dtype=np.int64)
    out = np.zeros((n_rows, n_cols), dtype=float)
    cur = np.zeros(n_cols, dtype=float)

    for t in range(max(1, warmup), n_rows):
        if (int(epoch_hours[t]) - rebal_offset) % rebal_every != 0 and t != max(1, warmup):
            out[t] = cur
            continue

        row = raw_mat[t]
        valid = np.isfinite(row)
        if int(np.sum(valid)) < 6:
            out[t] = cur
            continue

        vals = np.where(valid, row, np.nanmedian(row[valid]))
        if mode == "rank":
            raw_w = pd.Series(vals).rank(pct=True).to_numpy(dtype=float) - 0.5
        elif mode == "zscore":
            sd = float(np.std(vals))
            raw_w = (vals - np.mean(vals)) / sd if sd > 1e-12 else np.zeros(n_cols)
            raw_w = np.clip(raw_w, -2.5, 2.5)
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        if vol_mat is not None:
            v_t = np.clip(np.where(np.isfinite(vol_mat[t]), vol_mat[t], 0.03), 0.005, 0.25)
            raw_w = raw_w / v_t

        b_t = beta_mat[t] if beta_mat is not None else None
        tgt = _neutralize_vec(raw_w, betas=b_t, gross_target=gross_target, max_single=max_single)
        if buffer > 0.0:
            moved = np.abs(tgt - cur) >= buffer
            cur = np.where(moved, tgt, cur)
            s_abs = float(np.abs(cur).sum())
            if s_abs > gross_target * 1.05:
                cur = cur * (gross_target / s_abs)
        else:
            cur = tgt
        out[t] = cur

    return pd.DataFrame(out, index=idx, columns=cols)


def make_purified_candidates(z_map: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Build the 6 pre-specified purified orthogonal composites + old MF3 anchor."""
    return {
        "Pure2_Dist_Carry": (z_map["F2_DistHigh_168h"] + z_map["F6_Carry_72h"]) / 2.0,
        "Pure2_Dist_Prem": (z_map["F2_DistHigh_168h"] + z_map["F6_Prem_72h"]) / 2.0,
        "Pure3_Dist_Resid_Carry": (
            z_map["F2_DistHigh_168h"] + z_map["F1_ResidMom_72h"] + z_map["F6_Carry_72h"]
        )
        / 3.0,
        "Pure3_Dist_Resid_Prem": (
            z_map["F2_DistHigh_168h"] + z_map["F1_ResidMom_72h"] + z_map["F6_Prem_72h"]
        )
        / 3.0,
        "Pure4_Core": (
            z_map["F2_DistHigh_168h"]
            + z_map["F1_ResidMom_72h"]
            + z_map["F6_Carry_72h"]
            + z_map["F6_Prem_72h"]
        )
        / 4.0,
        "Pure4_Slow": (
            z_map["F2_DistHigh_168h"]
            + z_map["F1_ResidMom_120h"]
            + z_map["F6_Carry_168h"]
            + z_map["F6_Prem_72h"]
        )
        / 4.0,
        "Anchor_OldMF3": (
            z_map["F1_ResidMom_168h"] + z_map["F2_DistHigh_336h"] + z_map["F3_TakerCVD_168h"]
        )
        / 3.0,
    }


def parse_cand_and_rebal(best_key: str) -> tuple[str, int, float]:
    """Extract (candidate_name, rebal_every, buffer) from Grid row label."""
    parts = best_key.rsplit("_", 2)
    cand = parts[0]
    reb = int(parts[1].lstrip("r"))
    buf = float(int(parts[2].lstrip("b"))) / 100.0
    return cand, reb, buf


def build_walkforward_blind_weights(
    v_map: dict[str, pd.DataFrame],
    funding: dict[str, pd.Series],
    coins: list[str],
    *,
    rebal_every: int,
    train_win: int = 2160,
    select_every: int = 168,
    top_k: int = 4,
    cost_proxy_bps: float = 4.0,
) -> tuple[pd.DataFrame, Counter[str]]:
    """Strictly causal 90d trailing-Sharpe top-K factor selector rebalanced every 7d."""
    facs, dvol, betas = build_factor_library(v_map, funding, coins)
    idx = dvol.index
    closes = pd.DataFrame({c: v_map[c]["close"].reindex(idx).ffill() for c in coins}, index=idx)
    rets = closes.pct_change().fillna(0.0)
    z_facs = {k: cs_zscore(df) for k, df in facs.items()}
    max_single = 0.08 if len(coins) > 25 else 0.20

    # Causal net-of-cost proxy return stream for each standalone factor
    cost_rate = cost_proxy_bps * 1e-4
    fac_names = list(facs.keys())
    net_rets: dict[str, np.ndarray] = {}
    for fname in fac_names:
        wf = build_cs_weights(
            facs[fname],
            mode="rank",
            vol_df=dvol,
            beta_df=betas,
            gross_target=1.0,
            max_single=max_single,
            rebal_every=rebal_every,
            buffer=0.02,
            warmup=240,
        )
        gross_r = (wf.shift(1).fillna(0.0) * rets).sum(axis=1)
        to_r = wf.diff().abs().fillna(0.0).sum(axis=1) * cost_rate
        net_rets[fname] = (gross_r - to_r).to_numpy(dtype=float)

    n_rows = len(idx)
    wf_sig = pd.DataFrame(0.0, index=idx, columns=coins, dtype=float)
    pick_counts: Counter[str] = Counter()
    active_picks: list[str] = []

    for t in range(train_win, n_rows):
        if (t - train_win) % select_every == 0:
            scores: list[tuple[float, str]] = []
            start_tr = max(240, t - train_win + 1)
            for fname in fac_names:
                seg = net_rets[fname][start_tr : t + 1]
                sd = float(np.std(seg))
                sh = (float(np.mean(seg)) / sd) * math.sqrt(8760.0) if sd > 1e-12 else -99.0
                if sh > 0.0:
                    scores.append((sh, fname))
            scores.sort(reverse=True)
            active_picks = [nm for _, nm in scores[:top_k]]
            for nm in active_picks:
                pick_counts[nm] += 1
        if active_picks:
            agg = np.zeros(len(coins), dtype=float)
            for nm in active_picks:
                agg += z_facs[nm].iloc[t].to_numpy(dtype=float)
            wf_sig.iloc[t] = agg / float(len(active_picks))

    w_wf = build_cs_weights(
        wf_sig,
        mode="rank",
        vol_df=dvol,
        beta_df=betas,
        gross_target=1.0,
        max_single=max_single,
        rebal_every=rebal_every,
        buffer=0.02,
        warmup=train_win,
    )
    return w_wf, pick_counts


def run_section5_invariance(
    v_all: dict[str, pd.DataFrame],
    ohlcv_all: dict[str, pd.DataFrame],
    funding_all: dict[str, pd.Series],
    coins_all: list[str],
    best_cand: str,
    rebal_every: int,
    buffer: float,
) -> None:
    print("\n=== Section 5: Strict Zero-Lookahead & Extension-Invariance Audit ===")

    def _pure_ohlcv_fn(ohlcv_sub: dict[str, pd.DataFrame]) -> pd.DataFrame:
        c_df = pd.DataFrame({c: ohlcv_sub[c]["close"] for c in coins_all}).sort_index().ffill()
        h_df = pd.DataFrame({c: ohlcv_sub[c]["high"] for c in coins_all}).sort_index().ffill()
        r_df = c_df.pct_change()
        vol_df = (r_df.ewm(span=48, min_periods=24, adjust=False).std() * math.sqrt(24.0)).clip(
            lower=1e-4
        )
        betas, resid = compute_causal_beta_and_residuals(r_df, beta_win=168, mkt_mode="ew18")
        f_dist = (c_df / h_df.rolling(168, min_periods=72).max().clip(lower=1e-12) - 1.0) / vol_df
        f_resid = resid.rolling(72, min_periods=48).sum() / vol_df
        sig = (cs_zscore(f_dist) + cs_zscore(f_resid)) / 2.0
        return build_cs_weights(
            sig,
            mode="rank",
            vol_df=vol_df,
            beta_df=betas,
            gross_target=1.0,
            max_single=0.08,
            rebal_every=rebal_every,
            buffer=buffer,
            warmup=240,
        )

    verify_zero_lookahead(_pure_ohlcv_fn, ohlcv_all)
    verify_extension_invariance(_pure_ohlcv_fn, ohlcv_all)
    print("  PASS verify_zero_lookahead & extension_invariance (<1e-12): Pure_OHLCV")

    idx_full = v_all[coins_all[0]].index
    cutoff = 5000
    cut_ts = idx_full[cutoff]

    def _full_pure_w(
        v_map: dict[str, pd.DataFrame], fund_map: dict[str, pd.Series]
    ) -> pd.DataFrame:
        facs, dvol, betas = build_factor_library(v_map, fund_map, coins_all)
        z_m = {k: cs_zscore(df) for k, df in facs.items()}
        sig = make_purified_candidates(z_m)[best_cand]
        return build_cs_weights(
            sig,
            mode="rank",
            vol_df=dvol,
            beta_df=betas,
            gross_target=1.0,
            max_single=0.08,
            rebal_every=rebal_every,
            buffer=buffer,
            warmup=240,
        )

    v_mut: dict[str, pd.DataFrame] = {}
    for c, df in v_all.items():
        d2 = df.copy()
        after = d2.index > cut_ts
        d2.loc[after, ["open", "high", "low", "close", "volume"]] *= 2.3
        d2.loc[after, "cvd_usd"] = -d2.loc[after, "cvd_usd"] * 9.0
        d2.loc[after, "premium_close"] = -d2.loc[after, "premium_close"] * 5.0
        v_mut[c] = d2
    f_mut = {c: s.where(s.index <= cut_ts, -s * 5.0) for c, s in funding_all.items()}

    w_full = _full_pure_w(v_all, funding_all)
    w_mut = _full_pure_w(v_mut, f_mut)
    pd.testing.assert_frame_equal(
        w_full.iloc[: cutoff + 1], w_mut.iloc[: cutoff + 1], rtol=1e-10, atol=1e-12
    )
    print(f"  PASS 4-way future mutation invariance (<1e-12): {best_cand}")

    # Also verify Walk-Forward Blind Causal Selector obeys 4-way future-mutation invariance
    w_wf_full, _ = build_walkforward_blind_weights(
        v_all, funding_all, coins_all, rebal_every=rebal_every
    )
    w_wf_mut, _ = build_walkforward_blind_weights(
        v_mut, f_mut, coins_all, rebal_every=rebal_every
    )
    pd.testing.assert_frame_equal(
        w_wf_full.iloc[: cutoff + 1], w_wf_mut.iloc[: cutoff + 1], rtol=1e-10, atol=1e-12
    )
    print("  PASS 4-way future mutation invariance (<1e-12): WF_Blind_Top4")


def main() -> None:
    coins_all = discover_full_universe(min_cov=0.98)
    coins_mid32 = [c for c in coins_all if c not in set(COINS_18)]
    print(f"Universe: U_50={len(coins_all)} (U_18={len(COINS_18)}, U_32_Mid={len(coins_mid32)})")

    v_all = load_vision_universe("1h", coins_all)
    funding_all, raw_constraints = load_funding_and_constraints(coins_all)
    constraints_all: dict[str, FuturesSymbolConstraints] = {
        c: raw_constraints.get(c, FuturesSymbolConstraints()) for c in coins_all
    }
    ohlcv_all = {
        c: df[["open", "high", "low", "close", "volume"]].copy() for c, df in v_all.items()
    }
    ohlcv_18 = {c: ohlcv_all[c] for c in COINS_18}
    constraints_18 = {c: constraints_all[c] for c in COINS_18}

    base_costs = make_cost_configs(24)
    costs: dict[str, FuturesBacktestConfig] = {
        "Taker": base_costs["Taker"],
        "Taker_Harsh": base_costs["Taker"].model_copy(
            update={"slippage": 0.0005, "alt_slippage_mult": 1.5}
        ),
        "Maker": base_costs["Maker"],
        "Maker_Cons": base_costs["Maker"].model_copy(
            update={"slippage": 0.0002, "alt_slippage_mult": 1.2}
        ),
    }
    for cname, cfg_c in costs.items():
        print(
            f"  Cost[{cname:<11}]: fee={cfg_c.taker_fee * 1e4:.1f}bps, "
            f"slip={cfg_c.slippage * 1e4:.1f}bps, alt_mult={cfg_c.alt_slippage_mult}"
        )

    # Production B1_V5_Prod baseline across all 4 cost presets
    idx = ohlcv_18["BTC"].index
    cfg_prod = FuturesProConfig()
    v_18 = {c: v_all[c] for c in COINS_18}
    cs_5m = compute_crowding_scores(v_18, idx, funding_all, coins=COINS_18)
    _, chand_stops = _chandelier_direction_with_stops(ohlcv_18, cfg_prod)
    w_v5 = generate_futures_pro_weights(ohlcv_18, cfg_prod, crowding_scores=cs_5m)

    b1_stats: dict[str, MNStats] = {}
    b1_eq: dict[str, pd.Series] = {}
    v5_dret: dict[str, pd.Series] = {}
    for clbl, bt_c in costs.items():
        st_b, res_b = eval_mn(
            "B1_V5_Prod", ohlcv_18, w_v5, bt_c, funding_all, constraints_18, stop_levels=chand_stops
        )
        st_b.corr_v5 = 1.0
        b1_stats[clbl] = st_b
        b1_eq[clbl] = res_b.equity_curve
        v5_dret[clbl] = res_b.equity_curve.iloc[504:].resample("1D").last().pct_change().dropna()

    # Build factor library on U_50
    fac_50, dvol_50, betas_50 = build_factor_library(v_all, funding_all, coins_all)
    z_50 = {k: cs_zscore(df) for k, df in fac_50.items()}

    # ---- Section 1: Factor Pairwise PnL Correlation Matrix (U_50 Maker r48_b2) ----
    corr_factors = [
        "F2_DistHigh_168h",
        "F1_ResidMom_72h",
        "F1_ResidMom_120h",
        "F6_Carry_72h",
        "F6_Carry_168h",
        "F6_Prem_72h",
        "F5_SharpeMom_168h",
    ]
    dret_df = pd.DataFrame(index=v5_dret["Maker"].index)
    for fname in corr_factors:
        wf = build_cs_weights(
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
        _, res_f = eval_mn(
            fname, ohlcv_all, wf, costs["Maker"], funding_all, constraints_all,
            v5_daily_ret=v5_dret["Maker"],
        )
        dret_df[fname] = res_f.equity_curve.iloc[504:].resample("1D").last().pct_change()
    dret_df["B1_V5_Prod"] = v5_dret["Maker"]
    corr_mat = dret_df.dropna().corr()
    print("\n=== Section 1: Pairwise Daily Return Correlation Matrix (U_50 Maker r48_b2) ===")
    print(corr_mat.round(2).to_string())

    # ---- Section 2: Purified Multi-Factor Candidates & Rebalance Grid ----
    cands = make_purified_candidates(z_50)
    grid_configs: list[tuple[str, str, int, float]] = []
    for cname in cands:
        for reb in (24, 48, 72):
            grid_configs.append((f"{cname}_r{reb}_b2", cname, reb, 0.02))
    for cname in ("Pure3_Dist_Resid_Carry", "Pure4_Core"):
        grid_configs.append((f"{cname}_r48_b4", cname, 48, 0.04))

    s2_weights: dict[str, pd.DataFrame] = {}
    s2_t: list[MNStats] = []
    s2_m: list[MNStats] = []
    s2_eq_t: dict[str, pd.Series] = {}
    s2_eq_m: dict[str, pd.Series] = {}

    for lbl, cname, reb, buf in grid_configs:
        w_c = build_cs_weights(
            cands[cname],
            mode="rank",
            vol_df=dvol_50,
            beta_df=betas_50,
            gross_target=1.0,
            max_single=0.08,
            rebal_every=reb,
            buffer=buf,
            warmup=240,
        )
        s2_weights[lbl] = w_c
        st_t, res_t = eval_mn(
            lbl, ohlcv_all, w_c, costs["Taker"], funding_all, constraints_all,
            v5_daily_ret=v5_dret["Taker"],
        )
        st_m, res_m = eval_mn(
            lbl, ohlcv_all, w_c, costs["Maker"], funding_all, constraints_all,
            v5_daily_ret=v5_dret["Maker"],
        )
        s2_t.append(st_t)
        s2_m.append(st_m)
        s2_eq_t[lbl] = res_t.equity_curve
        s2_eq_m[lbl] = res_m.equity_curve

    print_mn_table("Section 2: Purified Multi-Factor Grid (U_50) [Taker]", s2_t)
    print_mn_table("Section 2: Purified Multi-Factor Grid (U_50) [Maker]", s2_m)

    print("\n=== Section 2B: H1 / H2 Split & Monthly Positive Count (post-504h) ===")
    print(
        f"{'Variant':<30} | {'T_H1%':>6} {'T_H2%':>6} {'TH1Sh':>5} {'TH2Sh':>5} {'Tm12':>5} | "
        f"{'M_H1%':>6} {'M_H2%':>6} {'MH1Sh':>5} {'MH2Sh':>5} {'Mm12':>5}"
    )
    print("-" * 108)
    pure_eligible: list[tuple[float, float, str]] = []
    t_map = {s.name: s for s in s2_t}
    for lbl, _, _, _ in grid_configs:
        th1, th2 = split_h1_h2(s2_eq_t[lbl])
        mh1, mh2 = split_h1_h2(s2_eq_m[lbl])
        tm12 = pos_subperiods(s2_eq_t[lbl], 12)
        mm12 = pos_subperiods(s2_eq_m[lbl], 12)
        print(
            f"{lbl:<30} | {th1.ret_pct:>+5.1f}% {th2.ret_pct:>+5.1f}% "
            f"{th1.sharpe:>5.2f} {th2.sharpe:>5.2f} {tm12:>2}/12 | "
            f"{mh1.ret_pct:>+5.1f}% {mh2.ret_pct:>+5.1f}% "
            f"{mh1.sharpe:>5.2f} {mh2.sharpe:>5.2f} {mm12:>2}/12"
        )
        if lbl.startswith("Pure"):
            both_pos = th1.sharpe > 0 and th2.sharpe > 0 and mh1.sharpe > 0 and mh2.sharpe > 0
            min_sh = min(th1.sharpe, th2.sharpe, mh1.sharpe, mh2.sharpe)
            pure_eligible.append((1.0 if both_pos else 0.0, t_map[lbl].sharpe, lbl))
            _ = min_sh

    pure_eligible.sort(reverse=True)
    best_pure_key = pure_eligible[0][2]
    best_cand, best_reb, best_buf = parse_cand_and_rebal(best_pure_key)
    w_best_pure = s2_weights[best_pure_key]
    print(
        f"\nSelected Primary Purified Sleeve (H1&H2>0 + Max Taker Sharpe): "
        f"{best_pure_key} (cand={best_cand}, rebal={best_reb}h, buf={best_buf:.2f})"
    )

    # ---- Section 3: Anti-Overfitting & Robustness Stress Tests ----
    # 3A: Sub-period Quarterly + H1/H2 Breakdown
    inspect_keys = [best_pure_key]
    for k_alt in ("Pure3_Dist_Resid_Carry_r48_b2", "Pure4_Core_r48_b2", "Anchor_OldMF3_r24_b2"):
        if k_alt in s2_weights and k_alt not in inspect_keys:
            inspect_keys.append(k_alt)

    print("\n=== Section 3A: Quarterly (Q1..Q4) & H1/H2 Breakdown ===")
    for k_ins in inspect_keys:
        for mlbl, eq_map in (("Taker", s2_eq_t), ("Maker", s2_eq_m)):
            eq = eq_map[k_ins]
            edges = np.linspace(504, len(eq), 5, dtype=int)
            q_strs = []
            for qi in range(4):
                pm = slice_metrics(eq, int(edges[qi]), int(edges[qi + 1]), f"Q{qi + 1}")
                q_strs.append(f"Q{qi + 1}:{pm.ret_pct:>+5.1f}%(Sh {pm.sharpe:>4.2f})")
            h1, h2 = split_h1_h2(eq)
            print(
                f"  [{mlbl:<5}] {k_ins:<29} | H1:{h1.ret_pct:>+5.1f}%({h1.sharpe:>4.2f}) "
                f"H2:{h2.ret_pct:>+5.1f}%({h2.sharpe:>4.2f}) | " + " ".join(q_strs)
            )

    # 3B: Walk-Forward Blind Causal Factor Selector (Zero Hindsight, 9m OOS iloc[2160:])
    print("\n=== Section 3B: Walk-Forward Blind Causal Top-4 Selector (9m OOS post-2160h) ===")
    w_wf, pick_counts = build_walkforward_blind_weights(
        v_all, funding_all, coins_all, rebal_every=best_reb, train_win=2160, select_every=168
    )
    print(f"  Top picked factors by blind 90d trailing Sharpe: {pick_counts.most_common(8)}")
    for mlbl in ("Taker", "Maker"):
        st_full, res_wf = eval_mn(
            f"WF_Blind_Top4_r{best_reb}", ohlcv_all, w_wf, costs[mlbl], funding_all,
            constraints_all, v5_daily_ret=v5_dret[mlbl],
        )
        oos = slice_metrics(res_wf.equity_curve, 2160, None, "OOS_9m")
        m_pos = pos_subperiods(res_wf.equity_curve, n_splits=9, warmup=2160)
        print(
            f"  [{mlbl:<5}] 9m Blind OOS (bars 2160..8760): Ret={oos.ret_pct:>+6.2f}% "
            f"Sharpe={oos.sharpe:>5.2f} MaxDD={oos.max_dd_pct:>5.2f}% "
            f"Calmar={oos.calmar:>5.2f} PosMonths={m_pos}/9 (FullYrSh={st_full.sharpe:.2f})"
        )

    # 3C: Rebalance Clock Phase Sensitivity
    print(f"\n=== Section 3C: Rebalance Clock Phase Sensitivity ({best_pure_key}) ===")
    step = max(1, best_reb // 4)
    offsets = [0, step, 2 * step, 3 * step]
    ph_t: list[MNStats] = []
    ph_m: list[MNStats] = []
    for off in offsets:
        w_off = build_cs_weights_offset(
            cands[best_cand],
            mode="rank",
            vol_df=dvol_50,
            beta_df=betas_50,
            gross_target=1.0,
            max_single=0.08,
            rebal_every=best_reb,
            rebal_offset=off,
            buffer=best_buf,
            warmup=240,
        )
        st_pt, _ = eval_mn(
            f"Phase_off_{off}h", ohlcv_all, w_off, costs["Taker"], funding_all,
            constraints_all, v5_daily_ret=v5_dret["Taker"],
        )
        st_pm, _ = eval_mn(
            f"Phase_off_{off}h", ohlcv_all, w_off, costs["Maker"], funding_all,
            constraints_all, v5_daily_ret=v5_dret["Maker"],
        )
        ph_t.append(st_pt)
        ph_m.append(st_pm)
    print_mn_table("Phase Sensitivity [Taker]", ph_t)
    print_mn_table("Phase Sensitivity [Maker]", ph_m)

    # 3D: Concentration Ex-Top5 & Cohort Split (U_18 vs U_32_Mid)
    print(f"\n=== Section 3D: Ex-Top5 Concentration & Cohort Split ({best_pure_key}) ===")
    closes_50 = pd.DataFrame({c: ohlcv_all[c]["close"] for c in coins_all}).sort_index().ffill()
    rets_50 = closes_50.pct_change().fillna(0.0)
    coin_pnl = (w_best_pure.shift(1).fillna(0.0) * rets_50).iloc[504:].sum(axis=0).sort_values(
        ascending=False
    )
    tot_gross_pnl = float(coin_pnl.sum())
    top5 = list(coin_pnl.head(5).index)
    top5_sum = float(coin_pnl.head(5).sum())
    top5_str = ", ".join(f"{c}({coin_pnl[c] * 100:+.2f}%)" for c in top5)
    print(
        f"  Top-5 gross PnL contributors ({top5_sum * 100:+.2f}% of {tot_gross_pnl * 100:+.2f}%): "
        f"{top5_str}"
    )

    coins_45 = [c for c in coins_all if c not in set(top5)]
    cohort_rows_t: list[MNStats] = []
    cohort_rows_m: list[MNStats] = []
    for clbl, sub_coins in (
        ("U_50_All", coins_all),
        ("U_45_ExTop5", coins_45),
        ("U_18_Majors", list(COINS_18)),
        ("U_32_MidOnly", coins_mid32),
    ):
        v_sub = {c: v_all[c] for c in sub_coins}
        o_sub = {c: ohlcv_all[c] for c in sub_coins}
        c_sub = {c: constraints_all[c] for c in sub_coins}
        f_sub, dv_sub, b_sub = build_factor_library(v_sub, funding_all, sub_coins)
        z_sub = {k: cs_zscore(df) for k, df in f_sub.items()}
        sig_sub = make_purified_candidates(z_sub)[best_cand]
        ms = 0.08 if len(sub_coins) > 25 else 0.20
        w_sub = build_cs_weights(
            sig_sub,
            mode="rank",
            vol_df=dv_sub,
            beta_df=b_sub,
            gross_target=1.0,
            max_single=ms,
            rebal_every=best_reb,
            buffer=best_buf,
            warmup=240,
        )
        st_ct, _ = eval_mn(
            clbl, o_sub, w_sub, costs["Taker"], funding_all, c_sub, v5_daily_ret=v5_dret["Taker"]
        )
        st_cm, _ = eval_mn(
            clbl, o_sub, w_sub, costs["Maker"], funding_all, c_sub, v5_daily_ret=v5_dret["Maker"]
        )
        cohort_rows_t.append(st_ct)
        cohort_rows_m.append(st_cm)
    print_mn_table("Cohort & Ex-Top5 Stress [Taker]", cohort_rows_t)
    print_mn_table("Cohort & Ex-Top5 Stress [Maker]", cohort_rows_m)

    # 3E: Cost & Slippage Stress Matrix
    cost_stress_rows: list[MNStats] = []
    for clbl in ("Maker", "Maker_Cons", "Taker", "Taker_Harsh"):
        st_cs, _ = eval_mn(
            f"{best_cand}_{clbl}", ohlcv_all, w_best_pure, costs[clbl], funding_all,
            constraints_all, v5_daily_ret=v5_dret[clbl],
        )
        cost_stress_rows.append(st_cs)
    print_mn_table(f"Section 3E: Cost & Slippage Stress Matrix ({best_pure_key})", cost_stress_rows)

    # ---- Section 4: Portfolio Blend with B1_V5_Prod vs ConstScale_75pct ----
    w_v5_50 = w_v5.reindex(columns=coins_all, fill_value=0.0)
    blend_specs: dict[str, tuple[pd.DataFrame, dict[str, pd.DataFrame] | None]] = {
        "ConstScale_75pct": (0.75 * w_v5_50, chand_stops),
        "Pure50_Solo": (w_best_pure, None),
        "V5_75 + Pure50_25": (0.75 * w_v5_50 + 0.25 * w_best_pure, chand_stops),
        "V5_70 + Pure50_30": (0.70 * w_v5_50 + 0.30 * w_best_pure, chand_stops),
        "V5_60 + Pure50_40": (0.60 * w_v5_50 + 0.40 * w_best_pure, chand_stops),
        "V5_Add40_Pure50": (
            (w_v5_50 + 0.40 * w_best_pure).clip(lower=-0.5, upper=0.5),
            chand_stops,
        ),
    }

    eq_store: dict[str, dict[str, pd.Series]] = {k: {} for k in costs}
    for clbl, bt_c in costs.items():
        eq_store[clbl]["B1_V5_Prod"] = b1_eq[clbl]
        rows4 = [b1_stats[clbl]]
        for lbl, (wv, stp) in blend_specs.items():
            st_p, res_p = eval_mn(
                lbl, ohlcv_all, wv, bt_c, funding_all, constraints_all,
                stop_levels=stp, v5_daily_ret=v5_dret[clbl], v5_ref=b1_stats[clbl],
            )
            rows4.append(st_p)
            eq_store[clbl][lbl] = res_p.equity_curve
        print_mn_table(
            f"Section 4: Portfolio Blend vs B1_V5_Prod [{clbl}]",
            rows4,
            compare_v5=True,
        )

    # ---- Section 5: Causal Audit + 5,000x Block Bootstrap ----
    run_section5_invariance(
        v_all, ohlcv_all, funding_all, coins_all, best_cand, best_reb, best_buf
    )

    print("\n=== Section 5B: Block Bootstrap Significance (5,000x 5-day / 120h blocks) ===")
    for clbl in ("Maker", "Maker_Cons", "Taker", "Taker_Harsh"):
        eq_v5 = eq_store[clbl]["B1_V5_Prod"]
        eq_solo = eq_store[clbl]["Pure50_Solo"]
        eq_b25 = eq_store[clbl]["V5_75 + Pure50_25"]
        eq_add = eq_store[clbl]["V5_Add40_Pure50"]
        bt_s = block_bootstrap_sharpe_ci(eq_solo)
        bt_25 = block_bootstrap_sharpe_ci(eq_b25, ref_eq=eq_v5)
        bt_ad = block_bootstrap_sharpe_ci(eq_add, ref_eq=eq_v5)
        print(
            f"  [{clbl:<11}] Solo: Sh_med={bt_s['sh_med']:.2f} "
            f"CI95=[{bt_s['sh_ci_lo']:.2f}, {bt_s['sh_ci_hi']:.2f}] "
            f"P(Sh<=0)={bt_s['p_le_zero']:.4f}"
        )
        print(
            f"  [{clbl:<11}] V5_75+Pure25 vs V5: dSh={bt_25['diff_med']:+.2f} "
            f"CI95=[{bt_25['diff_ci_lo']:+.2f}, {bt_25['diff_ci_hi']:+.2f}] "
            f"P(dSh<=0)={bt_25['p_diff_le_zero']:.4f}"
        )
        print(
            f"  [{clbl:<11}] V5_Add40 vs V5:     dSh={bt_ad['diff_med']:+.2f} "
            f"CI95=[{bt_ad['diff_ci_lo']:+.2f}, {bt_ad['diff_ci_hi']:+.2f}] "
            f"P(dSh<=0)={bt_ad['p_diff_le_zero']:.4f}"
        )


if __name__ == "__main__":
    main()
