"""Empirical verification of `quant.strategies.cs_neutral` staggered 3-tranche model.

Compares `Slot1_off0` (single 72h clock) vs `Stagger3_Raw` & `Stagger3_Renorm`
(0/24/48h staggered 3-slot rebalancing) on the cached 50-coin 1-year Binance Vision
dataset:
  1. Full-year Taker, Taker_Harsh, Maker, Maker_Cons metrics
  2. Clock phase sensitivity across `base_offset in {0, 6, 12, 18}`
  3. H1/H2/Q1-Q4 split + Ex-Top5 concentration (`U_45_ExTop5`)
  4. Portfolio blend with `B1_V5_Prod` vs `ConstScale_75pct` + 5,000x 5d Block Bootstrap
  5. Strict zero-lookahead & extension invariance (`< 1e-12`)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from audit_cs_multifactor_50 import block_bootstrap_sharpe_ci, discover_full_universe
from audit_cs_purified_50 import pos_subperiods, slice_metrics, split_h1_h2
from audit_derivatives_alpha import (
    COINS_18,
    load_funding_and_constraints,
    load_vision_universe,
    make_cost_configs,
)
from audit_market_neutral_alphas import MNStats, eval_mn, print_mn_table

from quant.backtest.futures_engine import (
    FuturesBacktestConfig,
    FuturesSymbolConstraints,
    verify_extension_invariance,
    verify_zero_lookahead,
)
from quant.strategies.cs_neutral import CSNeutralConfig, generate_cs_neutral_weights
from quant.strategies.futures_pro import (
    FuturesProConfig,
    _chandelier_direction_with_stops,
    compute_crowding_scores,
    generate_futures_pro_weights,
)


def main() -> None:
    coins_all = discover_full_universe(min_cov=0.98)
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
    v_18 = {c: v_all[c] for c in COINS_18}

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

    # Production B1_V5_Prod baseline
    idx = ohlcv_18["BTC"].index
    cfg_prod = FuturesProConfig()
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

    # ---- 1. Compare Slot1_off0 vs Stagger3_Raw vs Stagger3_Renorm ----
    cfgs = {
        "Slot1_off0": CSNeutralConfig(stagger_slots=1, renormalize_stagger=False),
        "Stagger3_Raw": CSNeutralConfig(stagger_slots=3, renormalize_stagger=False),
        "Stagger3_Renorm": CSNeutralConfig(stagger_slots=3, renormalize_stagger=True),
    }
    w_map = {
        k: generate_cs_neutral_weights(v_all, c, funding_map=funding_all) for k, c in cfgs.items()
    }

    eq_map: dict[str, dict[str, pd.Series]] = {k: {} for k in costs}
    for clbl, bt_c in costs.items():
        rows: list[MNStats] = []
        for lbl, w in w_map.items():
            st, res = eval_mn(
                lbl, ohlcv_all, w, bt_c, funding_all, constraints_all, v5_daily_ret=v5_dret[clbl]
            )
            rows.append(st)
            eq_map[clbl][lbl] = res.equity_curve
        print_mn_table(f"Section 1: Production Library Comparison [{clbl}]", rows)

    print("\n=== Section 1B: H1 / H2 / Q1..Q4 Split (Taker & Maker) ===")
    for lbl in cfgs:
        for clbl in ("Taker", "Maker"):
            eq = eq_map[clbl][lbl]
            h1, h2 = split_h1_h2(eq)
            edges = np.linspace(504, len(eq), 5, dtype=int)
            qs = [
                slice_metrics(eq, int(edges[i]), int(edges[i + 1]), f"Q{i + 1}") for i in range(4)
            ]
            m12 = pos_subperiods(eq, 12)
            q_str = " ".join(f"{q.label}:{q.ret_pct:>+4.1f}%({q.sharpe:>4.2f})" for q in qs)
            print(
                f"  [{clbl:<5}] {lbl:<16} | H1:{h1.ret_pct:>+5.1f}%({h1.sharpe:>4.2f}) "
                f"H2:{h2.ret_pct:>+5.1f}%({h2.sharpe:>4.2f}) {m12:>2}/12 | {q_str}"
            )

    # ---- 2. Clock Phase Dispersion Comparison ----
    print("\n=== Section 2: Clock Phase Dispersion (base_offset in {0, 6, 12, 18}) ===")
    for clbl in ("Taker", "Maker"):
        print(f"  -- {clbl} --")
        for lbl, c in cfgs.items():
            shs: list[float] = []
            rets: list[float] = []
            for off in (0, 6, 12, 18):
                w_o = generate_cs_neutral_weights(
                    v_all, c, funding_map=funding_all, base_offset=off
                )
                st_o, _ = eval_mn(
                    f"{lbl}_o{off}", ohlcv_all, w_o, costs[clbl], funding_all, constraints_all,
                    v5_daily_ret=v5_dret[clbl],
                )
                shs.append(st_o.sharpe)
                rets.append(st_o.ret)
            print(
                f"    {lbl:<16} | Ret=[{min(rets):>+5.1f}%..{max(rets):>+5.1f}%] "
                f"Sharpe=[{min(shs):>4.2f}..{max(shs):>4.2f}] (spread={max(shs) - min(shs):.2f})"
            )

    # ---- 3. Ex-Top5 Stress on Stagger3_Renorm & Stagger3_Raw ----
    print("\n=== Section 3: Ex-Top5 Concentration Check ===")
    closes_50 = pd.DataFrame({c: ohlcv_all[c]["close"] for c in coins_all}).sort_index().ffill()
    rets_50 = closes_50.pct_change().fillna(0.0)
    for lbl in ("Stagger3_Raw", "Stagger3_Renorm"):
        w = w_map[lbl]
        coin_pnl = (w.shift(1).fillna(0.0) * rets_50).iloc[504:].sum(axis=0).sort_values(
            ascending=False
        )
        top5 = list(coin_pnl.head(5).index)
        coins_45 = [c for c in coins_all if c not in set(top5)]
        v_45 = {c: v_all[c] for c in coins_45}
        o_45 = {c: ohlcv_all[c] for c in coins_45}
        c_45 = {c: constraints_all[c] for c in coins_45}
        w_45 = generate_cs_neutral_weights(v_45, cfgs[lbl], funding_map=funding_all)
        for clbl in ("Taker", "Maker"):
            st_45, _ = eval_mn(
                f"{lbl}_ExTop5", o_45, w_45, costs[clbl], funding_all, c_45,
                v5_daily_ret=v5_dret[clbl],
            )
            print(
                f"  [{clbl:<5}] {lbl:<16} drop={top5}: Ret={st_45.ret:>+6.2f}% "
                f"Sh={st_45.sharpe:>5.2f} DD={st_45.max_dd:>5.2f}% Cal={st_45.calmar:>5.2f}"
            )

    # ---- 4. Portfolio Blend with B1_V5_Prod (choose higher Sharpe of Raw/Renorm on Taker) ----
    t_sh_raw = eval_mn(
        "raw", ohlcv_all, w_map["Stagger3_Raw"], costs["Taker"], funding_all, constraints_all
    )[0].sharpe
    t_sh_ren = eval_mn(
        "ren", ohlcv_all, w_map["Stagger3_Renorm"], costs["Taker"], funding_all, constraints_all
    )[0].sharpe
    best_stag_lbl = "Stagger3_Renorm" if t_sh_ren >= t_sh_raw else "Stagger3_Raw"
    w_stag = w_map[best_stag_lbl]
    print(f"\nSelected Stagger3 Variant for V5 Blend: {best_stag_lbl}")

    w_v5_50 = w_v5.reindex(columns=coins_all, fill_value=0.0)
    blend_specs: dict[str, tuple[pd.DataFrame, dict[str, pd.DataFrame] | None]] = {
        "ConstScale_75pct": (0.75 * w_v5_50, chand_stops),
        f"{best_stag_lbl}_Solo": (w_stag, None),
        "V5_75 + Stag3_25": (0.75 * w_v5_50 + 0.25 * w_stag, chand_stops),
        "V5_60 + Stag3_40": (0.60 * w_v5_50 + 0.40 * w_stag, chand_stops),
        "V5_Add40_Stag3": (
            (w_v5_50 + 0.40 * w_stag).clip(lower=-0.5, upper=0.5),
            chand_stops,
        ),
    }

    for clbl, bt_c in costs.items():
        rows4 = [b1_stats[clbl]]
        b_eq: dict[str, pd.Series] = {"B1_V5_Prod": b1_eq[clbl]}
        for lbl, (wv, stp) in blend_specs.items():
            st_p, res_p = eval_mn(
                lbl, ohlcv_all, wv, bt_c, funding_all, constraints_all,
                stop_levels=stp, v5_daily_ret=v5_dret[clbl], v5_ref=b1_stats[clbl],
            )
            rows4.append(st_p)
            b_eq[lbl] = res_p.equity_curve
        print_mn_table(f"Section 4: V5 + {best_stag_lbl} Blend [{clbl}]", rows4, compare_v5=True)
        bt_solo = block_bootstrap_sharpe_ci(b_eq[f"{best_stag_lbl}_Solo"])
        bt_b25 = block_bootstrap_sharpe_ci(b_eq["V5_75 + Stag3_25"], ref_eq=b_eq["B1_V5_Prod"])
        bt_add = block_bootstrap_sharpe_ci(b_eq["V5_Add40_Stag3"], ref_eq=b_eq["B1_V5_Prod"])
        print(
            f"  Bootstrap[{clbl:<11}]: Solo Sh={bt_solo['sh_med']:.2f} "
            f"(p={bt_solo['p_le_zero']:.4f}) | "
            f"75/25 dSh={bt_b25['diff_med']:+.2f} (p={bt_b25['p_diff_le_zero']:.4f}) | "
            f"Add40 dSh={bt_add['diff_med']:+.2f} (p={bt_add['p_diff_le_zero']:.4f})"
        )

    # ---- 5. Zero-Lookahead & Extension Invariance on Real 50-Coin Data ----
    print("\n=== Section 5: Production Library Zero-Lookahead Verification (50 Coins) ===")
    cfg_stag = cfgs[best_stag_lbl]

    def _lib_fn(ohlcv_sub: dict[str, pd.DataFrame]) -> pd.DataFrame:
        return generate_cs_neutral_weights(ohlcv_sub, cfg_stag, funding_map=funding_all)

    verify_zero_lookahead(_lib_fn, v_all)
    verify_extension_invariance(_lib_fn, v_all)
    print(f"  PASS verify_zero_lookahead & extension_invariance (<1e-12): {best_stag_lbl}")


if __name__ == "__main__":
    main()
