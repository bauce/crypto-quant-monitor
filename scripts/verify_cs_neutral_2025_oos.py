"""Prior-year strict out-of-sample verification (2024-12-01 to 2025-11-30).

Evaluates the exact production `quant.strategies.cs_neutral` library (ZERO parameter
edits) on a completely separate prior year of Binance Vision 1h USDT-M perpetuals
(`data/raw/binance_vision_2025/`), and compares side-by-side against `2025-12..2026-11`:
  1. Universe discovery (>=98% bar coverage + funding)
  2. Standalone 4 core factors (`F2_DistHigh_168h`, `F1_ResidMom_72h`, `F6_Carry_72h`,
     `F6_Prem_72h`) at `r72_b2` on Taker & Maker
  3. Production `Slot1_off0`, `Stagger3_Raw`, `Stagger3_Renorm` across 4 cost presets
     (`Maker`, `Maker_Cons`, `Taker`, `Taker_Harsh`), H1/H2/Q1-Q4, 12m, phase, Ex-Top5
  4. Portfolio blend with `B1_V5_NoCrowd` (`FuturesProConfig(crowding_scope="off")` + 4h RSI<35)
     vs `ConstScale_75pct` + 5,000x 5-day Block Bootstrap
  5. Strict zero-lookahead & extension invariance (<1e-12) on 2024-2025 data
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from audit_cs_multifactor_50 import block_bootstrap_sharpe_ci
from audit_cs_purified_50 import pos_subperiods, slice_metrics, split_h1_h2
from audit_derivatives_alpha import COINS_18, make_cost_configs
from audit_market_neutral_alphas import (
    MNStats,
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
from quant.strategies.cs_neutral import CSNeutralConfig, generate_cs_neutral_weights
from quant.strategies.futures_pro import (
    FuturesProConfig,
    _chandelier_direction_with_stops,
    align_causal_funding,
    generate_futures_pro_weights,
)

DIR_2025 = Path("data/raw/binance_vision_2025")
DIR_2026 = Path("data/raw/binance_vision")
FUTURES_DIR = Path("data/raw/futures")


def load_vision_dir(
    vision_dir: Path,
    *,
    tf: str = "1h",
    min_cov: float = 0.98,
) -> tuple[list[str], list[str], dict[str, pd.DataFrame], dict[str, pd.Series]]:
    """Discover >=98% covered coins in `vision_dir` and align on common index."""
    files = sorted(vision_dir.glob(f"*_{tf}_merged.parquet"))
    lengths: dict[str, int] = {}
    for f in files:
        coin = f.name.replace(f"_{tf}_merged.parquet", "")
        fpath = vision_dir / f"{coin}_funding.parquet"
        if not fpath.exists():
            continue
        df = pd.read_parquet(f, columns=["close"])
        fdf = pd.read_parquet(fpath)
        if len(fdf) == 0:
            continue
        lengths[coin] = len(df)
    if not lengths:
        raise RuntimeError(f"No valid merged files in {vision_dir}")

    max_bars = max(lengths.values())
    min_bars = int(max_bars * min_cov)
    kept = sorted(c for c, n in lengths.items() if n >= min_bars)
    skipped = sorted(c for c, n in lengths.items() if n < min_bars)

    raw: dict[str, pd.DataFrame] = {}
    funding: dict[str, pd.Series] = {}
    for c in kept:
        df = pd.read_parquet(vision_dir / f"{c}_{tf}_merged.parquet")
        df.index = pd.to_datetime(df.index, utc=True)
        raw[c] = df.sort_index()
        fdf = pd.read_parquet(vision_dir / f"{c}_funding.parquet")
        fdf.index = pd.to_datetime(fdf.index, utc=True)
        funding[c] = fdf["rate"].sort_index()

    start_ts = max(df.index[0] for df in raw.values())
    end_ts = min(df.index[-1] for df in raw.values())
    aligned = {c: df[(df.index >= start_ts) & (df.index <= end_ts)].copy() for c, df in raw.items()}
    return kept, skipped, aligned, funding


def load_constraints_map(coins: list[str]) -> dict[str, FuturesSymbolConstraints]:
    constraints: dict[str, FuturesSymbolConstraints] = {}
    cpath = FUTURES_DIR / "binance_usdtm_constraints.json"
    raw_c = json.loads(cpath.read_text(encoding="utf-8")) if cpath.exists() else {}
    for c in coins:
        item = raw_c.get(c)
        constraints[c] = (
            FuturesSymbolConstraints(**item)
            if isinstance(item, dict)
            else FuturesSymbolConstraints()
        )
    return constraints


def build_core4_factors(
    v_map: dict[str, pd.DataFrame],
    funding: dict[str, pd.Series],
    coins: list[str],
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    idx = v_map[coins[0]].index
    closes = pd.DataFrame({c: v_map[c]["close"].reindex(idx).ffill() for c in coins}, index=idx)
    highs = pd.DataFrame({c: v_map[c]["high"].reindex(idx).ffill() for c in coins}, index=idx)
    rets = closes.pct_change()
    dvol = (
        rets.ewm(span=48, min_periods=24, adjust=False).std() * math.sqrt(24.0)
    ).clip(lower=1e-4)
    betas, resid = compute_causal_beta_and_residuals(rets, beta_win=168, mkt_mode="ew18")

    prem = pd.DataFrame(
        {c: v_map[c]["premium_close"].reindex(idx).ffill().fillna(0.0) for c in coins},
        index=idx,
    )
    fund_al = align_causal_funding(funding, coins, idx)
    fund = pd.DataFrame({c: fund_al[c].reindex(idx).fillna(0.0) for c in coins}, index=idx)

    roll_hi = highs.rolling(168, min_periods=56).max().clip(lower=1e-12)
    facs = {
        "F2_DistHigh_168h": (closes / roll_hi - 1.0) / dvol,
        "F1_ResidMom_72h": resid.rolling(72, min_periods=36).sum() / dvol,
        "F6_Carry_72h": -fund.rolling(72, min_periods=8).mean(),
        "F6_Prem_72h": -prem.rolling(72, min_periods=6).mean(),
    }
    return facs, dvol, betas


def main() -> None:
    coins_25, skipped_25, v_25, fund_25 = load_vision_dir(DIR_2025)
    print(
        f"2024-2025 OOS Universe: {len(coins_25)} coins "
        f"[{v_25[coins_25[0]].index[0]} -> {v_25[coins_25[0]].index[-1]}] "
        f"(rows={len(v_25[coins_25[0]])}, skipped={skipped_25})"
    )
    if len(coins_25) < 30:
        raise RuntimeError(f"Expected >=30 coins in 2024-2025, got {len(coins_25)}")

    cons_25 = load_constraints_map(coins_25)
    ohlcv_25 = {c: df[["open", "high", "low", "close", "volume"]].copy() for c, df in v_25.items()}

    coins_18_25 = [c for c in COINS_18 if c in ohlcv_25]
    ohlcv_18_25 = {c: ohlcv_25[c] for c in coins_18_25}
    cons_18_25 = {c: cons_25[c] for c in coins_18_25}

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

    # Benchmark B1_V5_NoCrowd (crowding_scope="off" + 4h RSI < 35; no 5m metrics in 2025 data)
    cfg_v5_nc = FuturesProConfig(crowding_scope="off")
    _, chand_stops_25 = _chandelier_direction_with_stops(ohlcv_18_25, cfg_v5_nc)
    w_v5_25 = generate_futures_pro_weights(ohlcv_18_25, cfg_v5_nc)

    b1_stats: dict[str, MNStats] = {}
    b1_eq: dict[str, pd.Series] = {}
    v5_dret: dict[str, pd.Series] = {}
    for clbl, bt_c in costs.items():
        st_b, res_b = eval_mn(
            "B1_V5_NoCrowd",
            ohlcv_18_25,
            w_v5_25,
            bt_c,
            fund_25,
            cons_18_25,
            stop_levels=chand_stops_25,
        )
        st_b.corr_v5 = 1.0
        b1_stats[clbl] = st_b
        b1_eq[clbl] = res_b.equity_curve
        v5_dret[clbl] = res_b.equity_curve.iloc[504:].resample("1D").last().pct_change().dropna()

    # ---- 1. Standalone 4 Core Factors on 2024-2025 (r72_b2) ----
    fac_25, dvol_25, betas_25 = build_core4_factors(v_25, fund_25, coins_25)
    for clbl in ("Taker", "Maker"):
        f_rows: list[MNStats] = []
        for fn, fdf in fac_25.items():
            wf = build_cs_weights(
                fdf,
                mode="rank",
                vol_df=dvol_25,
                beta_df=betas_25,
                gross_target=1.0,
                max_single=0.08,
                rebal_every=72,
                buffer=0.02,
                warmup=240,
            )
            st_f, _ = eval_mn(
                fn, ohlcv_25, wf, costs[clbl], fund_25, cons_25, v5_daily_ret=v5_dret[clbl]
            )
            f_rows.append(st_f)
        print_mn_table(f"Section 1: 2024-2025 Standalone Core4 Factors r72_b2 [{clbl}]", f_rows)

    # ---- 2. Production CSNeutral Variants Across All 4 Cost Presets ----
    cfgs = {
        "Slot1_off0": CSNeutralConfig(stagger_slots=1, renormalize_stagger=False),
        "Stagger3_Raw": CSNeutralConfig(stagger_slots=3, renormalize_stagger=False),
        "Stagger3_Renorm": CSNeutralConfig(stagger_slots=3, renormalize_stagger=True),
    }
    w_25 = {
        k: generate_cs_neutral_weights(v_25, c, funding_map=fund_25) for k, c in cfgs.items()
    }
    eq_25: dict[str, dict[str, pd.Series]] = {k: {} for k in costs}
    stats_25: dict[str, dict[str, MNStats]] = {k: {} for k in costs}

    for clbl, bt_c in costs.items():
        rows2: list[MNStats] = []
        for lbl, w in w_25.items():
            st, res = eval_mn(
                lbl, ohlcv_25, w, bt_c, fund_25, cons_25, v5_daily_ret=v5_dret[clbl]
            )
            rows2.append(st)
            eq_25[clbl][lbl] = res.equity_curve
            stats_25[clbl][lbl] = st
        print_mn_table(f"Section 2: 2024-2025 Production Library [{clbl}]", rows2)

    print("\n=== Section 2B: 2024-2025 H1 / H2 / Q1..Q4 & Monthly Positive Split ===")
    for lbl in cfgs:
        for clbl in ("Taker", "Maker"):
            eq = eq_25[clbl][lbl]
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

    # ---- 3. Clock Phase & Ex-Top5 Stress (2024-2025) ----
    print("\n=== Section 3A: 2024-2025 Clock Phase Dispersion (base_offset in {0, 6, 12, 18}) ===")
    for clbl in ("Taker", "Maker"):
        print(f"  -- {clbl} --")
        for lbl, c in cfgs.items():
            shs: list[float] = []
            rets: list[float] = []
            for off in (0, 6, 12, 18):
                w_o = generate_cs_neutral_weights(
                    v_25, c, funding_map=fund_25, base_offset=off
                )
                st_o, _ = eval_mn(
                    f"{lbl}_o{off}", ohlcv_25, w_o, costs[clbl], fund_25, cons_25,
                    v5_daily_ret=v5_dret[clbl],
                )
                shs.append(st_o.sharpe)
                rets.append(st_o.ret)
            print(
                f"    {lbl:<16} | Ret=[{min(rets):>+5.1f}%..{max(rets):>+5.1f}%] "
                f"Sharpe=[{min(shs):>4.2f}..{max(shs):>4.2f}] (spread={max(shs) - min(shs):.2f})"
            )

    print("\n=== Section 3B: 2024-2025 Ex-Top5 Concentration Stress ===")
    closes_25 = pd.DataFrame({c: ohlcv_25[c]["close"] for c in coins_25}).sort_index().ffill()
    rets_25 = closes_25.pct_change().fillna(0.0)
    for lbl in ("Slot1_off0", "Stagger3_Raw"):
        w = w_25[lbl]
        coin_pnl = (w.shift(1).fillna(0.0) * rets_25).iloc[504:].sum(axis=0).sort_values(
            ascending=False
        )
        top5 = list(coin_pnl.head(5).index)
        coins_ex = [c for c in coins_25 if c not in set(top5)]
        v_ex = {c: v_25[c] for c in coins_ex}
        o_ex = {c: ohlcv_25[c] for c in coins_ex}
        c_ex = {c: cons_25[c] for c in coins_ex}
        w_ex = generate_cs_neutral_weights(v_ex, cfgs[lbl], funding_map=fund_25)
        for clbl in ("Taker", "Maker"):
            st_ex, _ = eval_mn(
                f"{lbl}_ExTop5", o_ex, w_ex, costs[clbl], fund_25, c_ex,
                v5_daily_ret=v5_dret[clbl],
            )
            print(
                f"  [{clbl:<5}] {lbl:<12} drop={top5}: Ret={st_ex.ret:>+6.2f}% "
                f"Sh={st_ex.sharpe:>5.2f} DD={st_ex.max_dd:>5.2f}% Cal={st_ex.calmar:>5.2f}"
            )

    # ---- 4. Portfolio Blend with B1_V5_NoCrowd (2024-2025) ----
    w_v5_full = w_v5_25.reindex(columns=coins_25, fill_value=0.0)
    for stag_lbl in ("Stagger3_Raw", "Slot1_off0"):
        w_s = w_25[stag_lbl]
        specs: dict[str, tuple[pd.DataFrame, dict[str, pd.DataFrame] | None]] = {
            "ConstScale_75pct": (0.75 * w_v5_full, chand_stops_25),
            f"{stag_lbl}_Solo": (w_s, None),
            "V5_75 + CS50_25": (0.75 * w_v5_full + 0.25 * w_s, chand_stops_25),
            "V5_60 + CS50_40": (0.60 * w_v5_full + 0.40 * w_s, chand_stops_25),
            "V5_Add40_CS50": ((w_v5_full + 0.40 * w_s).clip(lower=-0.5, upper=0.5), chand_stops_25),
        }
        for clbl in ("Maker", "Taker"):
            rows4 = [b1_stats[clbl]]
            b_eq: dict[str, pd.Series] = {"B1_V5_NoCrowd": b1_eq[clbl]}
            for lbl, (wv, stp) in specs.items():
                st_p, res_p = eval_mn(
                    lbl, ohlcv_25, wv, costs[clbl], fund_25, cons_25,
                    stop_levels=stp, v5_daily_ret=v5_dret[clbl], v5_ref=b1_stats[clbl],
                )
                rows4.append(st_p)
                b_eq[lbl] = res_p.equity_curve
            print_mn_table(
                f"Section 4: 2024-2025 Blend ({stag_lbl}) vs B1_V5_NoCrowd [{clbl}]",
                rows4,
                compare_v5=True,
            )
            bt_solo = block_bootstrap_sharpe_ci(b_eq[f"{stag_lbl}_Solo"])
            bt_b25 = block_bootstrap_sharpe_ci(
                b_eq["V5_75 + CS50_25"], ref_eq=b_eq["B1_V5_NoCrowd"]
            )
            bt_add = block_bootstrap_sharpe_ci(
                b_eq["V5_Add40_CS50"], ref_eq=b_eq["B1_V5_NoCrowd"]
            )
            print(
                f"  Bootstrap[{clbl:<5}]: Solo Sh={bt_solo['sh_med']:.2f} "
                f"(p={bt_solo['p_le_zero']:.4f}) | "
                f"75/25 dSh={bt_b25['diff_med']:+.2f} (p={bt_b25['p_diff_le_zero']:.4f}) | "
                f"Add40 dSh={bt_add['diff_med']:+.2f} (p={bt_add['p_diff_le_zero']:.4f})"
            )

    # ---- 5. Zero-Lookahead Verification on 2024-2025 Data ----
    print("\n=== Section 5: Zero-Lookahead & Extension-Invariance (2024-2025) ===")

    def _lib_25(ohlcv_sub: dict[str, pd.DataFrame]) -> pd.DataFrame:
        return generate_cs_neutral_weights(ohlcv_sub, cfgs["Stagger3_Raw"], funding_map=fund_25)

    verify_zero_lookahead(_lib_25, v_25)
    verify_extension_invariance(_lib_25, v_25)
    print("  PASS verify_zero_lookahead & extension_invariance (<1e-12): 2024-2025 Stagger3_Raw")

    # ---- 6. Side-by-Side Two-Year Summary (2024-2025 vs 2025-2026) ----
    if DIR_2026.exists():
        coins_26, _, v_26, fund_26 = load_vision_dir(DIR_2026)
        cons_26 = load_constraints_map(coins_26)
        ohlcv_26 = {
            c: df[["open", "high", "low", "close", "volume"]].copy() for c, df in v_26.items()
        }
        w_26 = {
            k: generate_cs_neutral_weights(v_26, cfgs[k], funding_map=fund_26)
            for k in ("Slot1_off0", "Stagger3_Raw")
        }
        print("\n=== Section 6: Two-Year Side-by-Side Comparison (2024-2025 vs 2025-2026) ===")
        for lbl in ("Slot1_off0", "Stagger3_Raw"):
            for clbl in ("Maker", "Taker", "Taker_Harsh"):
                s25 = stats_25[clbl][lbl]
                s26, _ = eval_mn(lbl, ohlcv_26, w_26[lbl], costs[clbl], fund_26, cons_26)
                print(
                    f"  {lbl:<12} [{clbl:<11}] | "
                    f"2024-25: {s25.ret:>+6.2f}% Sh={s25.sharpe:>5.2f} DD={s25.max_dd:>5.2f}% | "
                    f"2025-26: {s26.ret:>+6.2f}% Sh={s26.sharpe:>5.2f} DD={s26.max_dd:>5.2f}%"
                )


if __name__ == "__main__":
    main()
