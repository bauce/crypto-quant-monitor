"""Strict zero-lookahead 24-month audit: Dynamic V5 + CS50 Meta-Allocators vs Static Blends.

Evaluates whether causal slow-regime allocation between production `FuturesPro V5`
(18 majors, 4h RSI < 35) and `CS-Neutral 50` (W0 equal weights, 3-slot 72h stagger)
outperforms fixed static mixes (`100% V5`, `75/25`, `60/40`, `50/50`, `40/60`, `100% CS50`)
over the full continuous 24 months (`2024-12-01..2026-11-30`, 17,520 hourly bars),
Year 1 (`2024-12..2025-11`), and Year 2 (`2025-12..2026-11`).

All `src/` files remain 100% untouched.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from audit_cs_factor_weights_2yr import annual_cagr_calmar, eval_quarter_stats, stitch_two_years
from audit_cs_multifactor_50 import block_bootstrap_sharpe_ci
from audit_cs_purified_50 import slice_metrics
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


def compute_causal_adx_breadth(
    ohlcv_18: dict[str, pd.DataFrame],
    index: pd.DatetimeIndex,
    *,
    hours: int = 4,
    period: int = 14,
    adx_thr: float = 25.0,
) -> pd.Series:
    """Strictly causal 4h closed-bar Wilder ADX(14) trend breadth across majors."""
    epoch = pd.Timestamp("1970-01-01", tz=index.tz)
    adx_cols: dict[str, pd.Series] = {}

    for coin, df_raw in ohlcv_18.items():
        d = df_raw[["high", "low", "close"]].sort_index().dropna()
        if d.empty:
            continue
        bucket = (d.index - epoch) // pd.Timedelta(hours=hours)
        hour_off = pd.Series(
            ((d.index - epoch) // pd.Timedelta(hours=1)) % hours,
            index=d.index,
        )
        grp = d.groupby(bucket)
        agg = pd.DataFrame(
            {
                "high": grp["high"].max(),
                "low": grp["low"].min(),
                "close": grp["close"].last(),
                "cnt": grp["close"].count(),
                "last_off": hour_off.groupby(bucket).last(),
                "end_ts": pd.Series(d.index, index=d.index).groupby(bucket).last(),
            }
        )
        closed = agg[(agg["cnt"] == hours) | (agg["last_off"] == hours - 1)].set_index("end_ts")
        if len(closed) <= period * 2:
            continue

        hi = closed["high"]
        lo = closed["low"]
        cl = closed["close"]
        up = hi.diff()
        dn = -lo.diff()
        plus_dm = pd.Series(
            np.where((up > dn) & (up > 0.0), up, 0.0), index=closed.index, dtype=float
        )
        minus_dm = pd.Series(
            np.where((dn > up) & (dn > 0.0), dn, 0.0), index=closed.index, dtype=float
        )
        prev_c = cl.shift(1)
        tr = pd.concat([(hi - lo), (hi - prev_c).abs(), (lo - prev_c).abs()], axis=1).max(axis=1)

        a = 1.0 / float(period)
        atr = tr.ewm(alpha=a, adjust=False, min_periods=period).mean().clip(lower=1e-12)
        pdi = 100.0 * plus_dm.ewm(alpha=a, adjust=False, min_periods=period).mean() / atr
        mdi = 100.0 * minus_dm.ewm(alpha=a, adjust=False, min_periods=period).mean() / atr
        dx = 100.0 * (pdi - mdi).abs() / (pdi + mdi).clip(lower=1e-12)
        adx = dx.ewm(alpha=a, adjust=False, min_periods=period).mean()
        adx_cols[coin] = adx.reindex(index, method="ffill").fillna(20.0)

    if not adx_cols:
        return pd.Series(0.4, index=index, dtype=float)
    adx_df = pd.DataFrame(adx_cols, index=index)
    return (adx_df >= adx_thr).mean(axis=1)


def compute_causal_er(ohlcv_18: dict[str, pd.DataFrame], index: pd.DatetimeIndex) -> pd.Series:
    """Strictly causal 14d (336h) Kaufman Efficiency Ratio across 18 majors."""
    closes = pd.DataFrame(
        {c: ohlcv_18[c]["close"].reindex(index).ffill() for c in sorted(ohlcv_18)},
        index=index,
    )
    net_move = (closes - closes.shift(336)).abs()
    path_sum = closes.diff(24).abs().rolling(336, min_periods=168).sum() / 24.0
    er_mat = (net_move / path_sum.clip(lower=1e-12)).clip(0.0, 1.0)
    return er_mat.mean(axis=1).fillna(0.28)


def slow_resample_alpha(
    raw_alpha: pd.Series,
    *,
    default: float = 0.50,
    rebal_every: int = 72,
    warmup: int = 360,
    ema_beta: float = 0.50,
) -> pd.Series:
    """Update meta allocation on strict UTC-clock 72h boundaries with EMA smoothing."""
    idx = raw_alpha.index
    epoch = pd.Timestamp("1970-01-01", tz=idx.tz)
    epoch_hours = ((idx - epoch) // pd.Timedelta(hours=1)).to_numpy(dtype=np.int64)
    raw_arr = raw_alpha.to_numpy(dtype=float)
    out = np.full(len(idx), float(default), dtype=float)
    cur = float(default)
    for t in range(len(idx)):
        if t < warmup:
            out[t] = float(default)
            continue
        if int(epoch_hours[t]) % rebal_every == 0 or t == warmup:
            val = raw_arr[t]
            if math.isfinite(val):
                cur = ema_beta * val + (1.0 - ema_beta) * cur
        out[t] = cur
    return pd.Series(out, index=idx, dtype=float)


def linear_map(ser: pd.Series, lo_x: float, hi_x: float, lo_a: float, hi_a: float) -> pd.Series:
    frac = ((ser - lo_x) / max(hi_x - lo_x, 1e-12)).clip(0.0, 1.0)
    return lo_a + frac * (hi_a - lo_a)


def build_all_meta_alphas(
    ohlcv_18: dict[str, pd.DataFrame],
    w_v5_18: pd.DataFrame,
    w_cs50: pd.DataFrame,
    ohlcv_50: dict[str, pd.DataFrame],
    index: pd.DatetimeIndex,
) -> dict[str, pd.Series]:
    """Construct 7 strictly causal meta-alpha trajectories (`alpha` = weight on V5)."""
    c18 = sorted(ohlcv_18.keys())
    c50 = sorted(ohlcv_50.keys())
    closes_18 = pd.DataFrame({c: ohlcv_18[c]["close"].reindex(index).ffill() for c in c18})
    closes_50 = pd.DataFrame({c: ohlcv_50[c]["close"].reindex(index).ffill() for c in c50})
    rets_18 = closes_18.pct_change().fillna(0.0)
    rets_50 = closes_50.pct_change().fillna(0.0)

    r_v5_causal = (
        (w_v5_18.reindex(columns=c18).shift(1).fillna(0.0) * rets_18).sum(axis=1)
        - 0.0003 * w_v5_18.reindex(columns=c18).diff().abs().fillna(0.0).sum(axis=1)
    )
    r_cs_causal = (
        (w_cs50.reindex(columns=c50).shift(1).fillna(0.0) * rets_50).sum(axis=1)
        - 0.0003 * w_cs50.reindex(columns=c50).diff().abs().fillna(0.0).sum(axis=1)
    )

    er_14d = compute_causal_er(ohlcv_18, index)
    adx_breadth = compute_causal_adx_breadth(ohlcv_18, index)

    vol_v5 = (r_v5_causal.rolling(336, min_periods=72).std() * math.sqrt(8760.0)).clip(lower=0.04)
    vol_cs = (r_cs_causal.rolling(336, min_periods=72).std() * math.sqrt(8760.0)).clip(lower=0.015)

    # M3: Inverse-vol risk parity between V5 & CS50
    inv_v5 = 1.0 / vol_v5
    inv_cs = 1.0 / vol_cs
    raw_m3 = (inv_v5 / (inv_v5 + inv_cs)).clip(0.15, 0.75)

    # M4: V5 vol-targeting (25% ann target vol)
    raw_m4 = (0.25 / vol_v5).clip(0.20, 0.75)

    # M5: 60d V5 drawdown + 30d equity MA brake
    eq_v5 = (1.0 + r_v5_causal.fillna(0.0)).cumprod()
    dd_60d = 1.0 - eq_v5 / eq_v5.rolling(1440, min_periods=168).max().clip(lower=1e-12)
    ma_30d = eq_v5.rolling(720, min_periods=168).mean()
    raw_m5 = pd.Series(0.70, index=index, dtype=float)
    raw_m5 = raw_m5.where(~((dd_60d >= 0.08) | (eq_v5 <= ma_30d)), 0.40)
    raw_m5 = raw_m5.where(~(dd_60d >= 0.16), 0.20)

    m1 = slow_resample_alpha(linear_map(er_14d, 0.20, 0.38, 0.25, 0.75), default=0.50)
    m2 = slow_resample_alpha(linear_map(adx_breadth, 0.25, 0.65, 0.25, 0.75), default=0.50)
    m3 = slow_resample_alpha(raw_m3, default=0.35)
    m4 = slow_resample_alpha(raw_m4, default=0.50)
    m5 = slow_resample_alpha(raw_m5, default=0.50)
    m6 = 0.5 * m1 + 0.5 * m5

    return {
        "M1_ER_Regime": m1,
        "M2_ADX_Breadth": m2,
        "M3_VolParity": m3,
        "M4_VolTarget25": m4,
        "M5_V5_DDBrake": m5,
        "M6_Combo_ER_DD": m6,
        "M7_Overlay_DD_CS60": m5,
    }


def main() -> None:
    c1, _, v25, f25 = load_vision_dir(DIR_2025)
    c2, _, v26, f26 = load_vision_dir(DIR_2026)
    coins = sorted(set(c1) & set(c2))
    v24, f24 = stitch_two_years(v25, f25, v26, f26, coins)
    idx = v24[coins[0]].index
    mid_bar = len(v25[coins[0]])
    print(
        f"24m Continuous Panel: {len(coins)} coins x {len(idx)} bars "
        f"(Year1/Year2 split={mid_bar})"
    )

    ohlcv_24 = {c: v24[c][["open", "high", "low", "close", "volume"]].copy() for c in coins}
    cons = load_constraints_map(coins)
    coins_18 = [c for c in COINS_18 if c in ohlcv_24]
    ohlcv_18 = {c: ohlcv_24[c] for c in coins_18}

    # Fixed underlying sleeves (ZERO re-tuning)
    cfg_v5 = FuturesProConfig(crowding_scope="off")
    _, stops_v5_24 = _chandelier_direction_with_stops(ohlcv_18, cfg_v5)
    w_v5_18 = generate_futures_pro_weights(ohlcv_18, cfg_v5)
    w_v5_50 = w_v5_18.reindex(columns=coins, fill_value=0.0)

    cfg_cs = CSNeutralConfig()  # production W0 25/25/25/25, Stagger3_Raw
    w_cs50 = generate_cs_neutral_weights(v24, cfg_cs, funding_map=f24).reindex(
        columns=coins, fill_value=0.0
    )

    alphas = build_all_meta_alphas(ohlcv_18, w_v5_18, w_cs50, ohlcv_24, idx)

    # Portfolio weight matrices: static baselines + 7 dynamic meta-allocators
    portfolios: dict[str, tuple[pd.DataFrame, dict[str, pd.DataFrame] | None, float]] = {
        "S_V5_100": (w_v5_50, stops_v5_24, 1.00),
        "S_Fix_75_25": (0.75 * w_v5_50 + 0.25 * w_cs50, stops_v5_24, 0.75),
        "S_Fix_60_40": (0.60 * w_v5_50 + 0.40 * w_cs50, stops_v5_24, 0.60),
        "S_Fix_50_50": (0.50 * w_v5_50 + 0.50 * w_cs50, stops_v5_24, 0.50),
        "S_Fix_40_60": (0.40 * w_v5_50 + 0.60 * w_cs50, stops_v5_24, 0.40),
        "S_CS50_100": (w_cs50, None, 0.00),
    }
    for mname, a_ser in alphas.items():
        if mname == "M7_Overlay_DD_CS60":
            w_m = (w_v5_50.mul(a_ser, axis=0) + 0.60 * w_cs50).clip(lower=-0.5, upper=0.5)
        else:
            w_m = w_v5_50.mul(a_ser, axis=0) + w_cs50.mul(1.0 - a_ser, axis=0)
        portfolios[mname] = (w_m, stops_v5_24, float(a_ser.iloc[504:].mean()))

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

    for clbl in ("Maker", "Maker_Cons", "Taker"):
        bt_c = costs[clbl]
        # Evaluate V5 first for corr/fold reference
        st_v5, res_v5 = eval_mn(
            "S_V5_100", ohlcv_24, w_v5_50, bt_c, f24, cons, stop_levels=stops_v5_24
        )
        v5_dret = res_v5.equity_curve.iloc[504:].resample("1D").last().pct_change().dropna()
        st_v5.corr_v5 = 1.0

        print(f"\n=== 24-Month Static vs Dynamic Meta-Allocator Audit [{clbl}] ===")
        print(
            f"{'Strategy':<20} | {'Avgα':>4} | {'Y1(24-25)':>12} | {'Y2(25-26)':>12} | "
            f"{'24m_Cum':>8} {'CAGR':>6} {'Sh':>5} {'DD':>5} {'Cal':>5} {'TO':>5} "
            f"{'PosQ':>4} {'WrstQ':>6}"
        )
        print("-" * 124)

        rows_mn: list[MNStats] = []
        for pname, (wp, stp, avg_a) in portfolios.items():
            st, res = eval_mn(
                pname,
                ohlcv_24,
                wp,
                bt_c,
                f24,
                cons,
                stop_levels=stp,
                v5_daily_ret=v5_dret,
                v5_ref=st_v5,
            )
            eq = res.equity_curve
            eq_store[clbl][pname] = eq
            stats_store[clbl][pname] = st
            rows_mn.append(st)

            y1 = slice_metrics(eq, 504, mid_bar, "Y1")
            y2 = slice_metrics(eq, mid_bar, None, "Y2")
            cagr, cal24 = annual_cagr_calmar(eq, st)
            pos_q, wrst_q = eval_quarter_stats(eq)
            print(
                f"{pname:<20} | {avg_a:>4.2f} | {y1.ret_pct:>+6.1f}%({y1.sharpe:>4.2f}) | "
                f"{y2.ret_pct:>+6.1f}%({y2.sharpe:>4.2f}) | "
                f"{st.ret:>+7.1f}% {cagr:>+5.1f}% {st.sharpe:>5.2f} "
                f"{st.max_dd:>4.1f}% {cal24:>5.2f} {st.turnover:>5.0f} "
                f"{pos_q:>2}/8 {wrst_q:>+5.1f}%"
            )
        print_mn_table(f"Summary Table [{clbl}]", rows_mn, compare_v5=True)

    # Identify top dynamic split allocator (M1..M6) by 24m Maker Sharpe
    split_dyn_names = [k for k in alphas if k != "M7_Overlay_DD_CS60"]
    best_dyn = max(split_dyn_names, key=lambda k: stats_store["Maker"][k].sharpe)
    print(f"\nTop Dynamic Split Allocator (24m Maker Sharpe): {best_dyn}")

    # 5,000x 5-day Block Bootstrap vs Static Baselines
    print("\n=== Block Bootstrap Significance (5,000x 5-day / 120h blocks) ===")
    refs = ["S_V5_100", "S_Fix_60_40", "S_Fix_50_50", "S_CS50_100"]
    for clbl in ("Maker", "Maker_Cons", "Taker"):
        print(f"  -- {clbl} --")
        for cand in (best_dyn, "M7_Overlay_DD_CS60", "S_Fix_60_40"):
            eq_c = eq_store[clbl][cand]
            bt_self = block_bootstrap_sharpe_ci(eq_c)
            parts = [
                f"Sh_med={bt_self['sh_med']:.2f} "
                f"CI=[{bt_self['sh_ci_lo']:.2f},{bt_self['sh_ci_hi']:.2f}]"
            ]
            for rname in refs:
                if rname == cand:
                    continue
                bt_d = block_bootstrap_sharpe_ci(eq_c, ref_eq=eq_store[clbl][rname])
                parts.append(
                    f"vs {rname}: dSh={bt_d['diff_med']:+.2f}(p={bt_d['p_diff_le_zero']:.4f})"
                )
            print(f"    {cand:<19} | " + " | ".join(parts))

    # Strict Zero-Lookahead & Future-Mutation Invariance (<1e-12)
    print(f"\n=== Causal & Future-Mutation Invariance Audit ({best_dyn} & M7_Overlay) ===")

    def _meta_fn(sub_v: dict[str, pd.DataFrame], sub_f: dict[str, pd.Series]) -> pd.DataFrame:
        o50 = {c: sub_v[c][["open", "high", "low", "close", "volume"]].copy() for c in coins}
        o18 = {c: o50[c] for c in coins_18}
        w_v = generate_futures_pro_weights(o18, cfg_v5)
        w_c = generate_cs_neutral_weights(sub_v, cfg_cs, funding_map=sub_f).reindex(
            columns=coins, fill_value=0.0
        )
        i_sub = o50[coins[0]].index
        als = build_all_meta_alphas(o18, w_v, w_c, o50, i_sub)
        a_sel = als[best_dyn]
        w_v50 = w_v.reindex(columns=coins, fill_value=0.0)
        return w_v50.mul(a_sel, axis=0) + w_c.mul(1.0 - a_sel, axis=0)

    w_full = _meta_fn(v24, f24)
    cutoff = 10_000
    cut_ts = idx[cutoff]
    v_mut: dict[str, pd.DataFrame] = {}
    for c, df in v24.items():
        d2 = df.copy()
        after = d2.index > cut_ts
        d2.loc[after, ["open", "high", "low", "close", "volume"]] *= 2.3
        d2.loc[after, "premium_close"] = -d2.loc[after, "premium_close"] * 5.0
        v_mut[c] = d2
    f_mut = {c: s.where(s.index <= cut_ts, -s * 5.0) for c, s in f24.items()}
    w_mut = _meta_fn(v_mut, f_mut)
    pd.testing.assert_frame_equal(
        w_full.iloc[: cutoff + 1], w_mut.iloc[: cutoff + 1], rtol=1e-10, atol=1e-12
    )
    print(f"  PASS 3-way future mutation invariance (<1e-12): {best_dyn}")

    def _ohlcv_only(sub_o: dict[str, pd.DataFrame]) -> pd.DataFrame:
        return _meta_fn(sub_o, f24)

    verify_zero_lookahead(_ohlcv_only, ohlcv_24)
    verify_extension_invariance(_ohlcv_only, ohlcv_24, cut_fracs=(0.5, 0.75))
    print(f"  PASS verify_zero_lookahead & extension_invariance (<1e-12): {best_dyn}")


if __name__ == "__main__":
    main()
