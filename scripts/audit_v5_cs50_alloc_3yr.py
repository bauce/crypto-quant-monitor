"""Strict zero-lookahead 36-month audit: static V5 / CS50 capital-allocation sweep.

Sweeps fixed capital splits `alpha * FuturesPro V5 + (1-alpha) * CS-Neutral 50`
(alpha in {1.0, 0.9, ..., 0.0}) over the continuous 36-month panel
`2023-12-01..2026-11-30`, and also compares per-bar rebalancing vs a
buy-and-hold (drifting) mix for the reference splits.

Universe: coins with >=98% hourly coverage in ALL three yearly directories
(2023-12..2024-11, 2024-12..2025-11, 2025-12..2026-11). Coins listed during
2024 (ENA/JUP/ONDO/TAO/TON/WIF) are excluded -> survivorship-bias caveat applies.

All `src/` files remain untouched.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from quant.backtest.futures_engine import (
    FuturesBacktestConfig,
    verify_extension_invariance,
    verify_zero_lookahead,
)
from quant.strategies.cs_neutral import CSNeutralConfig, generate_cs_neutral_weights
from quant.strategies.futures_pro import (
    FuturesProConfig,
    _chandelier_direction_with_stops,
    generate_futures_pro_weights,
)

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from audit_cs_factor_weights_2yr import annual_cagr_calmar, eval_quarter_stats, stitch_two_years  # noqa: E402
from audit_cs_multifactor_50 import block_bootstrap_sharpe_ci  # noqa: E402
from audit_cs_purified_50 import slice_metrics  # noqa: E402
from audit_derivatives_alpha import COINS_18, make_cost_configs  # noqa: E402
from audit_market_neutral_alphas import MNStats, eval_mn  # noqa: E402
from audit_v5_cs50_dynamic_meta import build_all_meta_alphas  # noqa: E402
from verify_cs_neutral_2025_oos import load_constraints_map, load_vision_dir  # noqa: E402

DIR_2024 = Path("data/raw/binance_vision_2024")
DIR_2025 = Path("data/raw/binance_vision_2025")
DIR_2026 = Path("data/raw/binance_vision")

WARMUP = 504
ALPHAS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]


def main() -> None:
    c0, sk0, v0, f0 = load_vision_dir(DIR_2024)
    c1, sk1, v1, f1 = load_vision_dir(DIR_2025)
    c2, sk2, v2, f2 = load_vision_dir(DIR_2026)
    coins = sorted(set(c0) & set(c1) & set(c2))
    print(
        f"Per-dir kept: Y0={len(c0)} (skipped {sk0}) | Y1={len(c1)} (skipped {sk1}) | "
        f"Y2={len(c2)} (skipped {sk2})"
    )
    print(f"36m Intersection Universe: {len(coins)} coins "
          f"(dropped vs Y1+Y2 50-panel: {sorted(set(c1) - set(coins))})")

    n0 = len(v0[coins[0]])
    n1 = len(v1[coins[0]])
    v36, f36 = stitch_two_years(v0, f0, v1, f1, coins)
    v36, f36 = stitch_two_years(v36, f36, v2, f2, coins)
    idx = v36[coins[0]].index
    mid_y0, mid_y1 = n0, n0 + n1
    print(f"36m Continuous Panel: {len(coins)} coins x {len(idx)} bars "
          f"[{idx[0]} -> {idx[-1]}] splits=({mid_y0},{mid_y1})")

    ohlcv_36 = {c: v36[c][["open", "high", "low", "close", "volume"]].copy() for c in coins}
    cons = load_constraints_map(coins)
    coins_18 = [c for c in COINS_18 if c in ohlcv_36]
    ohlcv_18 = {c: ohlcv_36[c] for c in coins_18}

    # Fixed underlying sleeves (ZERO re-tuning, production configs)
    cfg_v5 = FuturesProConfig(crowding_scope="off")
    _, stops_v5 = _chandelier_direction_with_stops(ohlcv_18, cfg_v5)
    w_v5_18 = generate_futures_pro_weights(ohlcv_18, cfg_v5)
    w_v5 = w_v5_18.reindex(columns=coins, fill_value=0.0)

    cfg_cs = CSNeutralConfig()  # production W0 25/25/25/25, Stagger3_Raw
    w_cs = generate_cs_neutral_weights(v36, cfg_cs, funding_map=f36).reindex(
        columns=coins, fill_value=0.0
    )

    meta_keys = (
        "M1_ER_Regime",
        "M3_VolParity",
        "M4_VolTarget25",
        "M5_V5_DDBrake",
        "M6_Combo_ER_DD",
    )
    meta_alphas = build_all_meta_alphas(ohlcv_18, w_v5_18, w_cs, ohlcv_36, idx)
    dyn_portfolios: dict[str, tuple[pd.DataFrame, float]] = {}
    for mname in meta_keys:
        a_ser = meta_alphas[mname]
        w_m = w_v5.mul(a_ser, axis=0) + w_cs.mul(1.0 - a_ser, axis=0)
        dyn_portfolios[mname] = (w_m, float(a_ser.iloc[WARMUP:].mean()))

    base_costs = make_cost_configs(24)
    costs: dict[str, FuturesBacktestConfig] = {
        "Maker": base_costs["Maker"],
        "Maker_Cons": base_costs["Maker"].model_copy(
            update={"slippage": 0.0002, "alt_slippage_mult": 1.2}
        ),
        "Taker": base_costs["Taker"],
    }

    eq_store: dict[str, dict[str, pd.Series]] = {k: {} for k in costs}
    stats_store: dict[str, dict[str, MNStats]] = {k: {} for k in costs}

    for clbl, bt_c in costs.items():
        # Reference V5 sleeve first for corr/fold stats
        st_v5, res_v5 = eval_mn(
            "a1.00_V5_100", ohlcv_36, w_v5, bt_c, f36, cons, stop_levels=stops_v5
        )
        v5_dret = res_v5.equity_curve.iloc[WARMUP:].resample("1D").last().pct_change().dropna()
        st_v5.corr_v5 = 1.0
        eq_store[clbl]["a1.00_V5_100"] = res_v5.equity_curve
        stats_store[clbl]["a1.00_V5_100"] = st_v5

        print(f"\n=== 36-Month Static Allocation Sweep [{clbl}] (alpha = V5 weight) ===")
        print(
            f"{'Portfolio':<14} | {'Y0(23-24)':>13} | {'Y1(24-25)':>13} | {'Y2(25-26)':>13} | "
            f"{'36m_Cum':>8} {'CAGR':>6} {'Sh':>5} {'DD':>5} "
            f"{'Cal':>5} {'TO':>5} {'PosQ':>4} {'WrstQ':>6}"
        )
        print("-" * 132)

        rows: list[tuple[str, MNStats, pd.Series]] = [("", st_v5, res_v5.equity_curve)]
        for a in ALPHAS[1:]:
            name = f"a{a:.2f}"
            wp = a * w_v5 + (1.0 - a) * w_cs
            stp = stops_v5 if a > 0.0 else None
            st, res = eval_mn(
                name,
                ohlcv_36,
                wp,
                bt_c,
                f36,
                cons,
                stop_levels=stp,
                v5_daily_ret=v5_dret,
                v5_ref=st_v5,
            )
            eq_store[clbl][name] = res.equity_curve
            stats_store[clbl][name] = st
            rows.append((name, st, res.equity_curve))

        for name, st, eq in rows:
            y0 = slice_metrics(eq, WARMUP, mid_y0, "Y0")
            y1 = slice_metrics(eq, mid_y0, mid_y1, "Y1")
            y2 = slice_metrics(eq, mid_y1, None, "Y2")
            cagr, cal = annual_cagr_calmar(eq, st, warmup=WARMUP)
            pos_q, wrst_q = eval_quarter_stats(eq, n_q=12, warmup=WARMUP)
            lbl = name or "SleeveV5"
            print(
                f"{lbl:<14} | {y0.ret_pct:>+6.1f}%({y0.sharpe:>4.2f}) | "
                f"{y1.ret_pct:>+6.1f}%({y1.sharpe:>4.2f}) | "
                f"{y2.ret_pct:>+6.1f}%({y2.sharpe:>4.2f}) | "
                f"{st.ret:>+7.1f}% {cagr:>+5.1f}% {st.sharpe:>5.2f} {st.max_dd:>4.1f}% "
                f"{cal:>5.2f} {st.turnover:>5.0f} {pos_q:>2}/12 {wrst_q:>+5.1f}%"
            )

        print("-" * 132)
        for mname, (wp_dyn, avg_a) in dyn_portfolios.items():
            st_d, res_d = eval_mn(
                mname,
                ohlcv_36,
                wp_dyn,
                bt_c,
                f36,
                cons,
                stop_levels=stops_v5,
                v5_daily_ret=v5_dret,
                v5_ref=st_v5,
            )
            eq_d = res_d.equity_curve
            eq_store[clbl][mname] = eq_d
            stats_store[clbl][mname] = st_d
            y0 = slice_metrics(eq_d, WARMUP, mid_y0, "Y0")
            y1 = slice_metrics(eq_d, mid_y0, mid_y1, "Y1")
            y2 = slice_metrics(eq_d, mid_y1, None, "Y2")
            cagr, cal = annual_cagr_calmar(eq_d, st_d, warmup=WARMUP)
            pos_q, wrst_q = eval_quarter_stats(eq_d, n_q=12, warmup=WARMUP)
            lbl_m = f"{mname[:10]}@{avg_a:.2f}"
            print(
                f"{lbl_m:<14} | {y0.ret_pct:>+6.1f}%({y0.sharpe:>4.2f}) | "
                f"{y1.ret_pct:>+6.1f}%({y1.sharpe:>4.2f}) | "
                f"{y2.ret_pct:>+6.1f}%({y2.sharpe:>4.2f}) | "
                f"{st_d.ret:>+7.1f}% {cagr:>+5.1f}% {st_d.sharpe:>5.2f} {st_d.max_dd:>4.1f}% "
                f"{cal:>5.2f} {st_d.turnover:>5.0f} {pos_q:>2}/12 {wrst_q:>+5.1f}%"
            )

    # Sleeve-only curve for buy-and-hold (drift) mix comparison
    eq_v5_m = eq_store["Maker"]["a1.00_V5_100"]
    eq_cs_m = eq_store["Maker"]["a0.00"]
    cs_stats = stats_store["Maker"]["a0.00"]
    y0 = slice_metrics(eq_cs_m, WARMUP, mid_y0, "Y0")
    y1 = slice_metrics(eq_cs_m, mid_y0, mid_y1, "Y1")
    y2 = slice_metrics(eq_cs_m, mid_y1, None, "Y2")
    cagr, cal = annual_cagr_calmar(eq_cs_m, cs_stats, warmup=WARMUP)
    pos_q, wrst_q = eval_quarter_stats(eq_cs_m, n_q=12, warmup=WARMUP)
    print(
        f"{'SleeveCS50':<14} | {y0.ret_pct:>+6.1f}%({y0.sharpe:>4.2f}) | "
        f"{y1.ret_pct:>+6.1f}%({y1.sharpe:>4.2f}) | {y2.ret_pct:>+6.1f}%({y2.sharpe:>4.2f}) | "
        f"{cs_stats.ret:>+7.1f}% {cagr:>+5.1f}% {cs_stats.sharpe:>5.2f} {cs_stats.max_dd:>4.1f}% "
        f"{cal:>5.2f} {cs_stats.turnover:>5.0f} {pos_q:>2}/12 {wrst_q:>+5.1f}%   [Maker]"
    )

    # Best static alpha per cost model by 36m Sharpe
    static_keys = [k for k in stats_store["Maker"] if k.startswith("a")]
    best_by_cost = {
        cl: max(static_keys, key=lambda k: stats_store[cl][k].sharpe) for cl in costs
    }
    print(f"\nBest static split by 36m Sharpe: {best_by_cost}")

    # Rebalanced vs drifting (buy-and-hold) mix, Maker costs
    print("\n=== Rebalanced (per-bar) vs Drifting (no-rebalance) Mix [Maker] ===")
    v5n = eq_v5_m / float(eq_v5_m.iloc[0])
    cs_norm = eq_cs_m / float(eq_cs_m.iloc[0])
    for a in (0.7, 0.6, 0.5, 0.4):
        eq_drift = a * v5n + (1.0 - a) * cs_norm
        eq_reb = eq_store["Maker"][f"a{a:.2f}"]
        r_d = eq_drift.iloc[WARMUP:].pct_change().dropna()
        r_r = eq_reb.iloc[WARMUP:].pct_change().dropna()
        sh_d = float(r_d.mean()) / float(r_d.std()) * (8760.0 ** 0.5)
        sh_r = float(r_r.mean()) / float(r_r.std()) * (8760.0 ** 0.5)
        dd_d = float(((eq_drift.cummax() - eq_drift) / eq_drift.cummax()).max()) * 100.0
        dd_r = float(((eq_reb.cummax() - eq_reb) / eq_reb.cummax()).max()) * 100.0
        print(
            f"  a={a:.1f}: Drift Sh={sh_d:.2f} DD={dd_d:.1f}% | "
            f"Rebal Sh={sh_r:.2f} DD={dd_r:.1f}%"
        )

    # Block bootstrap significance for best split vs pure sleeves / mid mixes
    print("\n=== Block Bootstrap Significance (5,000x 5-day / 120h blocks, Maker) ===")
    best = best_by_cost["Maker"]
    refs = ["a1.00_V5_100", "a0.60", "a0.50", "a0.20", "a0.00"]
    for cand in dict.fromkeys([best, "M3_VolParity", "M1_ER_Regime", "a0.60", "a0.50", "a0.20"]):
        eq_c = eq_store["Maker"][cand]
        bt_self = block_bootstrap_sharpe_ci(eq_c, warmup=WARMUP)
        parts = [
            f"Sh_med={bt_self['sh_med']:.2f} "
            f"CI=[{bt_self['sh_ci_lo']:.2f},{bt_self['sh_ci_hi']:.2f}]"
        ]
        for rname in refs:
            if rname == cand:
                continue
            bt_d = block_bootstrap_sharpe_ci(eq_c, ref_eq=eq_store["Maker"][rname], warmup=WARMUP)
            parts.append(f"vs {rname}: dSh={bt_d['diff_med']:+.2f}(p={bt_d['p_diff_le_zero']:.4f})")
        print(f"  {cand:<14} | " + " | ".join(parts))

    # Causality audit on the best static blend
    print(f"\n=== Zero-Lookahead / Extension Invariance ({best}) ===")

    def _blend_fn(sub_v: dict[str, pd.DataFrame]) -> pd.DataFrame:
        o18 = {c: sub_v[c][["open", "high", "low", "close", "volume"]].copy() for c in coins_18}
        wv = generate_futures_pro_weights(o18, cfg_v5).reindex(columns=coins, fill_value=0.0)
        wc = generate_cs_neutral_weights(sub_v, cfg_cs, funding_map=f36).reindex(
            columns=coins, fill_value=0.0
        )
        wc = wc.reindex(sub_v[coins[0]].index)
        a = float(best[1:5])
        return a * wv + (1.0 - a) * wc

    o36 = {c: v36[c][["open", "high", "low", "close", "volume"]].copy() for c in coins}
    verify_zero_lookahead(_blend_fn, o36)
    verify_extension_invariance(_blend_fn, o36, cut_fracs=(0.5, 0.75))

    def _m3_fn(sub_v: dict[str, pd.DataFrame]) -> pd.DataFrame:
        o36_s = {c: sub_v[c][["open", "high", "low", "close", "volume"]].copy() for c in coins}
        o18 = {c: o36_s[c] for c in coins_18}
        wv_18 = generate_futures_pro_weights(o18, cfg_v5)
        wc = generate_cs_neutral_weights(sub_v, cfg_cs, funding_map=f36).reindex(
            columns=coins, fill_value=0.0
        )
        i_sub = o36_s[coins[0]].index
        als = build_all_meta_alphas(o18, wv_18, wc, o36_s, i_sub)
        a_sel = als["M3_VolParity"]
        wv = wv_18.reindex(columns=coins, fill_value=0.0)
        return wv.mul(a_sel, axis=0) + wc.mul(1.0 - a_sel, axis=0)

    verify_zero_lookahead(_m3_fn, o36)
    verify_extension_invariance(_m3_fn, o36, cut_fracs=(0.5, 0.75))
    print(f"  PASS verify_zero_lookahead & extension_invariance (<1e-12): {best} & M3_VolParity")


if __name__ == "__main__":
    main()
