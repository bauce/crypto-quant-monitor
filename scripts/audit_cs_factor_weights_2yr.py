"""Two-year (2024-12-01..2026-11-30) Carry-tilt factor weight ablation on 50 coins.

Evaluates 7 pre-specified round-number factor weight presets across:
  - Year 1 (`2024-12-01..2025-11-30`, choppy / trend-hostile year)
  - Year 2 (`2025-12-01..2026-11-30`, trend-dispersion year)
  - Full Stitched 24 Months (`2024-12-01..2026-11-30`, 17,520 consecutive 1h bars)

Covers Section 1 (`W0..W6` across 4 cost presets + 8 quarters), Section 2 (`Slot1` vs
`Stagger3` + Clock Phase), Section 3 (`ExTop5` on 24m), Section 4 (`B1_V5_NoCrowd`
24m portfolio blend + 5,000x 5-day Block Bootstrap), and Section 5 (<1e-12 causality).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from audit_cs_multifactor_50 import block_bootstrap_sharpe_ci
from audit_derivatives_alpha import COINS_18, make_cost_configs
from audit_market_neutral_alphas import MNStats, eval_mn, print_mn_table
from verify_cs_neutral_2025_oos import load_constraints_map, load_vision_dir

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

DIR_2025 = Path("data/raw/binance_vision_2025")
DIR_2026 = Path("data/raw/binance_vision")

WEIGHT_PRESETS: dict[str, tuple[float, float, float, float]] = {
    "W0_Eq_25_25_25_25": (0.25, 0.25, 0.25, 0.25),
    "W1_C45_20_15_45_20": (0.20, 0.15, 0.45, 0.20),
    "W2_C50_20_10_50_20": (0.20, 0.10, 0.50, 0.20),
    "W3_C55_15_10_55_20": (0.15, 0.10, 0.55, 0.20),
    "W4_3F_20_00_60_20": (0.20, 0.00, 0.60, 0.20),
    "W5_D75_15_10_45_30": (0.15, 0.10, 0.45, 0.30),
    "W6_PureCarry_100": (0.00, 0.00, 1.00, 0.00),
}


def stitch_two_years(
    v1: dict[str, pd.DataFrame],
    f1: dict[str, pd.Series],
    v2: dict[str, pd.DataFrame],
    f2: dict[str, pd.Series],
    coins: list[str],
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.Series]]:
    """Concatenate Year 1 and Year 2 cleanly across exact boundary without duplicates."""
    v_out: dict[str, pd.DataFrame] = {}
    f_out: dict[str, pd.Series] = {}
    for c in coins:
        df = pd.concat([v1[c], v2[c]])
        df = df.loc[~df.index.duplicated(keep="last")].sort_index()
        v_out[c] = df
        fs = pd.concat([f1[c], f2[c]])
        fs = fs.loc[~fs.index.duplicated(keep="last")].sort_index()
        f_out[c] = fs

    # Verify contiguous 1h timeline on first coin
    idx0 = v_out[coins[0]].index
    diffs = pd.Series(idx0).diff().dropna()
    bad_gaps = diffs[diffs != pd.Timedelta(hours=1)]
    if not bad_gaps.empty:
        raise RuntimeError(f"Non-1h gaps detected in stitched 24m timeline: {bad_gaps}")
    return v_out, f_out


def eval_quarter_stats(eq: pd.Series, n_q: int = 8, warmup: int = 504) -> tuple[int, float]:
    """Return (positive_quarters_count, worst_quarter_ret_pct) over `n_q` slices."""
    sub = eq.iloc[warmup:]
    edges = np.linspace(0, len(sub), n_q + 1, dtype=int)
    rets: list[float] = []
    for i in range(n_q):
        seg = sub.iloc[edges[i] : edges[i + 1]]
        r = (float(seg.iloc[-1]) / float(seg.iloc[0]) - 1.0) * 100.0
        rets.append(r)
    return sum(1 for r in rets if r > 0.0), float(min(rets))


def annual_cagr_calmar(eq: pd.Series, st: MNStats, warmup: int = 504) -> tuple[float, float]:
    """Return (annualized_ret_pct, cagr_over_maxdd) over `eq.iloc[warmup:]`."""
    sub = eq.iloc[warmup:]
    years = max(len(sub) / 8760.0, 1e-6)
    tot = float(sub.iloc[-1]) / float(sub.iloc[0])
    cagr = (tot ** (1.0 / years) - 1.0) * 100.0
    cal = cagr / st.max_dd if st.max_dd > 1e-9 else 0.0
    return cagr, cal


def make_cfg(
    weights: tuple[float, float, float, float],
    *,
    stagger_slots: int = 3,
    renorm: bool = False,
) -> CSNeutralConfig:
    wd, wr, wc, wp = weights
    return CSNeutralConfig(
        w_dist_high=wd,
        w_resid_mom=wr,
        w_carry=wc,
        w_prem=wp,
        stagger_slots=stagger_slots,
        renormalize_stagger=renorm,
    )


def main() -> None:
    c1, _, v25, f25 = load_vision_dir(DIR_2025)
    c2, _, v26, f26 = load_vision_dir(DIR_2026)
    coins = sorted(set(c1) & set(c2))
    print(f"Common 50-Coin Universe across 24 months: {len(coins)} coins")
    v24, f24 = stitch_two_years(v25, f25, v26, f26, coins)

    ohlcv_25 = {c: v25[c][["open", "high", "low", "close", "volume"]].copy() for c in coins}
    ohlcv_26 = {c: v26[c][["open", "high", "low", "close", "volume"]].copy() for c in coins}
    ohlcv_24 = {c: v24[c][["open", "high", "low", "close", "volume"]].copy() for c in coins}
    cons = load_constraints_map(coins)

    coins_18 = [c for c in COINS_18 if c in ohlcv_24]
    ohlcv_18_24 = {c: ohlcv_24[c] for c in coins_18}
    cons_18 = {c: cons[c] for c in coins_18}

    base_costs = make_cost_configs(24)
    costs: dict[str, FuturesBacktestConfig] = {
        "Maker": base_costs["Maker"],
        "Maker_Cons": base_costs["Maker"].model_copy(
            update={"slippage": 0.0002, "alt_slippage_mult": 1.2}
        ),
        "Taker": base_costs["Taker"],
        "Taker_Harsh": base_costs["Taker"].model_copy(
            update={"slippage": 0.0005, "alt_slippage_mult": 1.5}
        ),
    }

    # 24m B1_V5_NoCrowd benchmark
    cfg_v5 = FuturesProConfig(crowding_scope="off")
    _, stops_v5_24 = _chandelier_direction_with_stops(ohlcv_18_24, cfg_v5)
    w_v5_18 = generate_futures_pro_weights(ohlcv_18_24, cfg_v5)
    b1_stats: dict[str, MNStats] = {}
    b1_eq: dict[str, pd.Series] = {}
    v5_dret: dict[str, pd.Series] = {}
    for clbl, bt_c in costs.items():
        st_b, res_b = eval_mn(
            "B1_V5_NoCrowd", ohlcv_18_24, w_v5_18, bt_c, f24, cons_18, stop_levels=stops_v5_24
        )
        st_b.corr_v5 = 1.0
        b1_stats[clbl] = st_b
        b1_eq[clbl] = res_b.equity_curve
        v5_dret[clbl] = res_b.equity_curve.iloc[504:].resample("1D").last().pct_change().dropna()

    # ---- Section 1: Factor Weight Ablation (Y1 vs Y2 vs 24m) ----
    w25_map: dict[str, pd.DataFrame] = {}
    w26_map: dict[str, pd.DataFrame] = {}
    w24_map: dict[str, pd.DataFrame] = {}
    for wname, wtup in WEIGHT_PRESETS.items():
        cfg = make_cfg(wtup, stagger_slots=3, renorm=False)
        w25_map[wname] = generate_cs_neutral_weights(v25, cfg, funding_map=f25)
        w26_map[wname] = generate_cs_neutral_weights(v26, cfg, funding_map=f26)
        w24_map[wname] = generate_cs_neutral_weights(v24, cfg, funding_map=f24)

    s24_stats: dict[str, dict[str, MNStats]] = {k: {} for k in costs}
    eq24_map: dict[str, dict[str, pd.Series]] = {k: {} for k in costs}
    for clbl in ("Maker", "Maker_Cons", "Taker", "Taker_Harsh"):
        bt_c = costs[clbl]
        print(f"\n=== Section 1: Two-Year Factor Weight Ablation (Stagger3_Raw) [{clbl}] ===")
        print(
            f"{'Preset':<20} | {'Y1_24-25':>13} | {'Y2_25-26':>13} | "
            f"{'24m_Cum':>8} {'CAGR':>6} {'Sh':>5} {'DD':>5} {'Cal':>5} {'TO':>5} "
            f"{'Fnd%':>5} {'Cst%':>5} {'PosQ':>4} {'WrstQ':>6}"
        )
        print("-" * 126)
        for wname in WEIGHT_PRESETS:
            s1, _ = eval_mn(wname, ohlcv_25, w25_map[wname], bt_c, f25, cons)
            s2, _ = eval_mn(wname, ohlcv_26, w26_map[wname], bt_c, f26, cons)
            s24, res24 = eval_mn(
                wname, ohlcv_24, w24_map[wname], bt_c, f24, cons, v5_daily_ret=v5_dret[clbl]
            )
            s24_stats[clbl][wname] = s24
            eq24_map[clbl][wname] = res24.equity_curve
            pos_q, wrst_q = eval_quarter_stats(res24.equity_curve)
            cagr, cal24 = annual_cagr_calmar(res24.equity_curve, s24)
            print(
                f"{wname:<20} | {s1.ret:>+6.1f}%({s1.sharpe:>4.2f}) | "
                f"{s2.ret:>+6.1f}%({s2.sharpe:>4.2f}) | "
                f"{s24.ret:>+7.1f}% {cagr:>+5.1f}% {s24.sharpe:>5.2f} "
                f"{s24.max_dd:>4.1f}% {cal24:>5.2f} {s24.turnover:>5.0f} "
                f"{s24.fund_pct:>+4.1f}% {s24.cost_pct:>4.1f}% {pos_q:>2}/8 {wrst_q:>+5.1f}%"
            )

    # Pick top 2 multi-factor Carry-tilted presets by 24m Maker Sharpe (among W1..W5)
    mf_ranked = sorted(
        (k for k in WEIGHT_PRESETS if k not in ("W0_Eq_25_25_25_25", "W6_PureCarry_100")),
        key=lambda k: s24_stats["Maker"][k].sharpe,
        reverse=True,
    )
    top2_mf = mf_ranked[:2]
    best_w_name = top2_mf[0]
    print(f"\nTop-2 Carry-Tilted Multi-Factor Presets (24m Maker Sharpe): {top2_mf}")

    # ---- Section 2: Slot1 vs Stagger3 & Clock Phase Dispersion on 24m ----
    cmp_names = ["W0_Eq_25_25_25_25", *top2_mf]
    print("\n=== Section 2: 24m Slot1_off0 vs Stagger3_Raw ===")
    for clbl in ("Maker", "Taker", "Taker_Harsh"):
        rows2: list[MNStats] = []
        for nm in cmp_names:
            w_s1 = generate_cs_neutral_weights(
                v24, make_cfg(WEIGHT_PRESETS[nm], stagger_slots=1), funding_map=f24
            )
            st_s1, _ = eval_mn(
                f"{nm}_Slot1", ohlcv_24, w_s1, costs[clbl], f24, cons, v5_daily_ret=v5_dret[clbl]
            )
            st_s3 = s24_stats[clbl][nm]
            st_s3_lbl = MNStats(**{**st_s3.__dict__, "name": f"{nm}_Stag3"})
            rows2.extend([st_s1, st_s3_lbl])
        print_mn_table(f"24m Slot1 vs Stagger3 [{clbl}]", rows2)

    print("\n=== Section 2B: 24m Clock Phase Sensitivity (Stagger3_Raw, offset in {0,6,12,18}) ===")
    for clbl in ("Maker", "Taker"):
        for nm in ("W0_Eq_25_25_25_25", best_w_name):
            shs: list[float] = []
            rets: list[float] = []
            cfg_ph = make_cfg(WEIGHT_PRESETS[nm], stagger_slots=3)
            for off in (0, 6, 12, 18):
                w_ph = generate_cs_neutral_weights(v24, cfg_ph, funding_map=f24, base_offset=off)
                st_ph, _ = eval_mn(f"{nm}_o{off}", ohlcv_24, w_ph, costs[clbl], f24, cons)
                shs.append(st_ph.sharpe)
                rets.append(st_ph.ret)
            print(
                f"  [{clbl:<5}] {nm:<20} | Ret=[{min(rets):>+5.1f}%..{max(rets):>+5.1f}%] "
                f"Sharpe=[{min(shs):>4.2f}..{max(shs):>4.2f}] (spread={max(shs) - min(shs):.2f})"
            )

    # ---- Section 3: Ex-Top5 Concentration Stress on 24m ----
    print("\n=== Section 3: 24m Ex-Top5 Concentration Stress ===")
    closes_24 = pd.DataFrame({c: ohlcv_24[c]["close"] for c in coins}).sort_index().ffill()
    rets_24 = closes_24.pct_change().fillna(0.0)
    for nm in ("W0_Eq_25_25_25_25", best_w_name, "W6_PureCarry_100"):
        w = w24_map[nm]
        coin_pnl = (w.shift(1).fillna(0.0) * rets_24).iloc[504:].sum(axis=0).sort_values(
            ascending=False
        )
        top5 = list(coin_pnl.head(5).index)
        coins_45 = [c for c in coins if c not in set(top5)]
        v_45 = {c: v24[c] for c in coins_45}
        o_45 = {c: ohlcv_24[c] for c in coins_45}
        c_45 = {c: cons[c] for c in coins_45}
        w_45 = generate_cs_neutral_weights(
            v_45, make_cfg(WEIGHT_PRESETS[nm], stagger_slots=3), funding_map=f24
        )
        for clbl in ("Maker", "Taker"):
            st_45, res_45 = eval_mn(f"{nm}_Ex5", o_45, w_45, costs[clbl], f24, c_45)
            cagr_45, cal_45 = annual_cagr_calmar(res_45.equity_curve, st_45)
            print(
                f"  [{clbl:<5}] {nm:<20} drop={top5}: 24m={st_45.ret:>+6.2f}% "
                f"(CAGR {cagr_45:>+5.1f}%) Sh={st_45.sharpe:>5.2f} DD={st_45.max_dd:>5.2f}% "
                f"Cal={cal_45:>5.2f}"
            )

    # ---- Section 4: 24m Portfolio Blend with B1_V5_NoCrowd ----
    w_v5_24 = w_v5_18.reindex(columns=coins, fill_value=0.0)
    w_w0 = w24_map["W0_Eq_25_25_25_25"]
    w_best = w24_map[best_w_name]
    blend_specs: dict[str, tuple[pd.DataFrame, dict[str, pd.DataFrame] | None]] = {
        "ConstScale_75pct": (0.75 * w_v5_24, stops_v5_24),
        "V5_75 + W0_25": (0.75 * w_v5_24 + 0.25 * w_w0, stops_v5_24),
        f"V5_75 + {best_w_name[:9]}_25": (0.75 * w_v5_24 + 0.25 * w_best, stops_v5_24),
        f"V5_60 + {best_w_name[:9]}_40": (0.60 * w_v5_24 + 0.40 * w_best, stops_v5_24),
        f"V5_Add40_{best_w_name[:9]}": (
            (w_v5_24 + 0.40 * w_best).clip(lower=-0.5, upper=0.5),
            stops_v5_24,
        ),
    }
    b25_key = f"V5_75 + {best_w_name[:9]}_25"
    add_key = f"V5_Add40_{best_w_name[:9]}"

    for clbl in ("Maker", "Maker_Cons", "Taker"):
        rows4 = [b1_stats[clbl]]
        eq_b: dict[str, pd.Series] = {
            "B1_V5_NoCrowd": b1_eq[clbl],
            "W0_Solo": eq24_map[clbl]["W0_Eq_25_25_25_25"],
            "BestW_Solo": eq24_map[clbl][best_w_name],
        }
        for lbl, (wv, stp) in blend_specs.items():
            st_p, res_p = eval_mn(
                lbl, ohlcv_24, wv, costs[clbl], f24, cons,
                stop_levels=stp, v5_daily_ret=v5_dret[clbl], v5_ref=b1_stats[clbl],
            )
            rows4.append(st_p)
            eq_b[lbl] = res_p.equity_curve
        print_mn_table(
            f"Section 4: 24m Blend ({best_w_name}) vs V5 & W0 [{clbl}]", rows4, compare_v5=True
        )
        bt_best = block_bootstrap_sharpe_ci(eq_b["BestW_Solo"])
        bt_vs_w0 = block_bootstrap_sharpe_ci(eq_b["BestW_Solo"], ref_eq=eq_b["W0_Solo"])
        bt_b25 = block_bootstrap_sharpe_ci(eq_b[b25_key], ref_eq=eq_b["B1_V5_NoCrowd"])
        bt_add = block_bootstrap_sharpe_ci(eq_b[add_key], ref_eq=eq_b["B1_V5_NoCrowd"])
        print(
            f"  Bootstrap[{clbl:<10}]: BestW Solo Sh={bt_best['sh_med']:.2f} "
            f"(p={bt_best['p_le_zero']:.4f}) | BestW vs W0 dSh={bt_vs_w0['diff_med']:+.2f} "
            f"(p={bt_vs_w0['p_diff_le_zero']:.4f}) | 75/25 vs V5 dSh={bt_b25['diff_med']:+.2f} "
            f"(p={bt_b25['p_diff_le_zero']:.4f}) | Add40 vs V5 dSh={bt_add['diff_med']:+.2f} "
            f"(p={bt_add['p_diff_le_zero']:.4f})"
        )

    # ---- Section 5: 24m Zero-Lookahead Verification ----
    print("\n=== Section 5: 24m Zero-Lookahead & Extension-Invariance (<1e-12) ===")
    cfg_win = make_cfg(WEIGHT_PRESETS[best_w_name], stagger_slots=3)

    def _lib_24(sub: dict[str, pd.DataFrame]) -> pd.DataFrame:
        return generate_cs_neutral_weights(sub, cfg_win, funding_map=f24)

    verify_zero_lookahead(_lib_24, v24)
    verify_extension_invariance(_lib_24, v24)
    print(f"  PASS verify_zero_lookahead & extension_invariance (<1e-12): {best_w_name} (24m)")


if __name__ == "__main__":
    main()
