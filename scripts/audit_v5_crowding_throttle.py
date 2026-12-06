"""Zero-lookahead A/B audit of D1a crowding_score across all 18 V5 coins: Native vs Market Proxy.

Tests converting the D1a_CrowdingFade crowding_score into a strictly reduce-only risk-throttle
overlay on FuturesPro V5 across all 18 coins (5 majors + 13 altcoins), comparing:
  - Altcoin Native `crowding_score` (`all18_native`, `alt13_native_only`)
  - 5-Major Market Crowding Index (`hybrid_mkt`, `mkt_all_5m`, `alt13_mkt5m_only`)
  - All-18 Market Crowding Index (`mkt_all_18`, `alt13_mkt18_only`)
  - 50/50 Native + Market Index Blend (`blend_50_50`)

All production files under `src/` remain untouched. Uses cached datasets in
`data/raw/futures/` and `data/raw/binance_vision/`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from audit_derivatives_alpha import (
    COINS_5,
    COINS_18,
    MUTABLE_DERIV_COLS,
    _rolling_z,
    align_causal_funding,
    compute_causal_deriv_features,
    load_funding_and_constraints,
    load_futures_universe,
    load_vision_universe,
    make_cost_configs,
    verify_derivatives_zero_lookahead,
)
from scipy.stats import ttest_ind

from quant.backtest.futures_engine import (
    FuturesBacktestConfig,
    FuturesBacktestResult,
    FuturesSymbolConstraints,
    run_futures_portfolio_backtest,
    verify_extension_invariance,
)
from quant.strategies.futures_pro import (
    FuturesProConfig,
    _chandelier_direction_with_stops,
    generate_futures_pro_weights,
)

COINS_13 = [c for c in COINS_18 if c not in COINS_5]
COINS_5_SET = set(COINS_5)
COINS_13_SET = set(COINS_13)

DERIV_ONLY_COLS = tuple(
    c for c in MUTABLE_DERIV_COLS if c not in ("open", "high", "low", "close", "volume")
)


@dataclass(frozen=True)
class ThrottleConfig:
    name: str
    scope: str
    mode: str  # "none" | "latch_level" | "latch_rollover" | "smooth_ramp"
    enter_thr: float = 1.35
    exit_thr: float = 0.35
    cut_mult: float = 0.50
    max_hold: int = 48
    ramp_width: float = 1.0


@dataclass
class EvalMetrics:
    res: FuturesBacktestResult
    tot_ret: float
    sharpe: float
    max_dd: float
    calmar: float
    avg_gross: float
    ret_per_gross: float
    pct_throttled: float
    avg_mult_throttled: float
    n_trades: int
    cost_drag: float
    worst_day: float
    cvar_95: float
    fold_stats: list[tuple[float, float, float]]  # (ret, sharpe, max_dd)


def build_combined_18_universe(
    u18_raw: dict[str, pd.DataFrame],
    v18_raw: dict[str, pd.DataFrame],
) -> tuple[dict[str, pd.DataFrame], pd.Timestamp, pd.Timestamp]:
    """Align 18-coin futures OHLCV and 18-coin Vision data to their exact common UTC window.

    Preserves exact `data/raw/futures` OHLCV on all 18 coins so Baseline A matches production
    FuturesPro V5 1-to-1, and attaches non-OHLCV derivative columns from Binance Vision onto
    all 18 coins.
    """
    start_ts = max(
        max(df.index[0] for df in u18_raw.values()),
        max(df.index[0] for df in v18_raw.values()),
    )
    end_ts = min(
        min(df.index[-1] for df in u18_raw.values()),
        min(df.index[-1] for df in v18_raw.values()),
    )

    u18_combined: dict[str, pd.DataFrame] = {}
    for coin, df in u18_raw.items():
        sub = df[(df.index >= start_ts) & (df.index <= end_ts)].copy()
        if coin in v18_raw:
            vdf = v18_raw[coin].reindex(sub.index)
            for col in DERIV_ONLY_COLS:
                if col in vdf.columns:
                    sub[col] = vdf[col]
        u18_combined[coin] = sub

    return u18_combined, start_ts, end_ts


def compute_all_crowding_scores(
    data_map: dict[str, pd.DataFrame],
    funding_raw: dict[str, pd.Series] | None = None,
    coins: list[str] | None = None,
) -> dict[str, pd.Series]:
    """Compute strictly causal D1a crowding_score for every coin in `coins`."""
    target_coins = coins or [c for c in COINS_18 if c in data_map]
    ref_idx = data_map[target_coins[0]].index
    fund_aligned = align_causal_funding(funding_raw, target_coins, ref_idx)

    out: dict[str, pd.Series] = {}
    for coin in target_coins:
        df = data_map[coin].reindex(ref_idx)
        coin_oi = df["sum_open_interest"].ffill(limit=6)
        coin_oi_chg_4b = np.log(coin_oi.clip(lower=1e-9)).diff(4).clip(-0.5, 0.5).fillna(0.0)
        coin_oi_z_72b = _rolling_z(coin_oi_chg_4b, 72, 18, 1e-4)

        prem = df["premium_close"].ffill(limit=4).fillna(0.0)
        premium_z_72b = _rolling_z(prem, 72, 18, 1e-5)

        glb_ls = np.log(df["count_long_short_ratio"].ffill(limit=6).clip(lower=1e-4))
        global_ls_z = _rolling_z(glb_ls, 168, 36, 1e-4)

        funding_z = _rolling_z(fund_aligned[coin], 168, 24, 1e-5)
        out[coin] = 0.25 * (global_ls_z + premium_z_72b + coin_oi_z_72b + funding_z)
    return out


def _extract_crowding_bundle(
    data_map: dict[str, pd.DataFrame],
    funding_raw: dict[str, pd.Series],
    precomputed_cs: dict[str, pd.Series] | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    coins = [c for c in COINS_18 if c in data_map]
    cs_series = precomputed_cs or compute_all_crowding_scores(data_map, funding_raw, coins)
    cs_map = {c: cs_series[c].to_numpy(dtype=float) for c in coins if c in cs_series}

    c5 = [c for c in COINS_5 if c in cs_series]
    c18 = [c for c in COINS_18 if c in cs_series]
    mkt_cs_5m = pd.DataFrame({c: cs_series[c] for c in c5}).mean(axis=1).to_numpy(dtype=float)
    mkt_cs_18 = pd.DataFrame({c: cs_series[c] for c in c18}).mean(axis=1).to_numpy(dtype=float)
    return cs_map, mkt_cs_5m, mkt_cs_18


def _run_latch_throttle(
    w_col: np.ndarray,
    cs_col: np.ndarray,
    mode: str,
    enter_thr: float,
    exit_thr: float,
    cut_mult: float,
    max_hold: int,
    warmup_start: int = 200,
) -> np.ndarray:
    """Strictly causal hysteresis reduce-only multiplier for one coin."""
    n = len(w_col)
    mult = np.ones(n, dtype=float)
    latched_dir = 0
    hold = 0

    for t in range(max(1, warmup_start), n):
        c_val = cs_col[t]
        if not np.isfinite(c_val):
            c_val = 0.0
        c_prev = cs_col[t - 1]
        if not np.isfinite(c_prev):
            c_prev = c_val

        if latched_dir != 0:
            hold += 1
            rel_long = latched_dir == 1 and c_val <= exit_thr
            rel_short = latched_dir == -1 and c_val >= -exit_thr
            if rel_long or rel_short or (max_hold > 0 and hold >= max_hold):
                latched_dir = 0
                hold = 0

        if latched_dir == 0:
            if mode == "latch_level":
                if c_val > enter_thr:
                    latched_dir = 1
                    hold = 0
                elif c_val < -enter_thr:
                    latched_dir = -1
                    hold = 0
            elif mode == "latch_rollover":
                if c_val > enter_thr and c_val < c_prev:
                    latched_dir = 1
                    hold = 0
                elif c_val < -enter_thr and c_val > c_prev:
                    latched_dir = -1
                    hold = 0

        w_t = w_col[t]
        if latched_dir != 0 and w_t != 0.0 and (1 if w_t > 0.0 else -1) == latched_dir:
            mult[t] = cut_mult

    return mult


def _run_smooth_ramp_throttle(
    w_col: np.ndarray,
    cs_col: np.ndarray,
    enter_thr: float,
    ramp_width: float,
    cut_mult: float,
    warmup_start: int = 200,
) -> np.ndarray:
    """Continuous aligned crowding ramp with asymmetric fast-cut / slow-relax deadband."""
    n = len(w_col)
    mult = np.ones(n, dtype=float)
    m_cur = 1.0
    width = max(1e-6, ramp_width)

    for t in range(max(1, warmup_start), n):
        w_t = w_col[t]
        if abs(w_t) <= 1e-12:
            m_cur = 1.0
            mult[t] = 1.0
            continue

        c_val = cs_col[t] if np.isfinite(cs_col[t]) else 0.0
        aligned = (1.0 if w_t > 0.0 else -1.0) * c_val
        frac = min(1.0, max(0.0, (aligned - enter_thr) / width))
        m_tgt = 1.0 - (1.0 - cut_mult) * frac

        if (m_tgt >= 1.0 - 1e-9 and m_cur < 1.0) or m_tgt <= m_cur - 0.10 or m_tgt >= m_cur + 0.15:
            m_cur = m_tgt
        mult[t] = m_cur

    return mult


def _select_crowding_series(
    col: str,
    scope: str,
    cs_map: dict[str, np.ndarray],
    mkt_cs_5m: np.ndarray,
    mkt_cs_18: np.ndarray,
) -> np.ndarray | None:
    if scope == "5m_only":
        return cs_map.get(col) if col in COINS_5_SET else None
    if scope == "hybrid_mkt":
        return cs_map[col] if (col in COINS_5_SET and col in cs_map) else mkt_cs_5m
    if scope in ("all18_native", "all_native"):
        return cs_map.get(col)
    if scope == "mkt_all_5m":
        return mkt_cs_5m
    if scope == "mkt_all_18":
        return mkt_cs_18
    if scope == "blend_50_50":
        nat = cs_map.get(col)
        return (0.5 * nat + 0.5 * mkt_cs_5m) if nat is not None else mkt_cs_5m
    if scope == "alt13_native_only":
        return cs_map.get(col) if col in COINS_13_SET else None
    if scope == "alt13_mkt5m_only":
        return mkt_cs_5m if col in COINS_13_SET else None
    if scope == "alt13_mkt18_only":
        return mkt_cs_18 if col in COINS_13_SET else None
    raise ValueError(f"Unknown scope: {scope}")


def build_throttled_v5_weights(
    data_map: dict[str, pd.DataFrame],
    v5_cfg: FuturesProConfig,
    funding_raw: dict[str, pd.Series],
    tcfg: ThrottleConfig,
    precomputed_v5: pd.DataFrame | None = None,
    precomputed_cs: dict[str, pd.Series] | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Apply strictly causal reduce-only crowding throttle to FuturesPro V5 weights."""
    w_base = (
        precomputed_v5.copy()
        if precomputed_v5 is not None
        else generate_futures_pro_weights(data_map, v5_cfg)
    )
    if tcfg.scope == "none" or tcfg.mode == "none":
        return w_base, {"pct_throttled": 0.0, "avg_mult": 1.0}

    cs_map, mkt_cs_5m, mkt_cs_18 = _extract_crowding_bundle(
        data_map, funding_raw, precomputed_cs=precomputed_cs
    )
    w_out = w_base.copy()
    mult_df = pd.DataFrame(1.0, index=w_base.index, columns=w_base.columns, dtype=float)

    for col in w_base.columns:
        cs_col = _select_crowding_series(col, tcfg.scope, cs_map, mkt_cs_5m, mkt_cs_18)
        if cs_col is None:
            continue

        w_arr = w_base[col].to_numpy(dtype=float)
        if tcfg.mode in ("latch_level", "latch_rollover"):
            m_arr = _run_latch_throttle(
                w_arr,
                cs_col,
                mode=tcfg.mode,
                enter_thr=tcfg.enter_thr,
                exit_thr=tcfg.exit_thr,
                cut_mult=tcfg.cut_mult,
                max_hold=tcfg.max_hold,
            )
        elif tcfg.mode == "smooth_ramp":
            m_arr = _run_smooth_ramp_throttle(
                w_arr,
                cs_col,
                enter_thr=tcfg.enter_thr,
                ramp_width=tcfg.ramp_width,
                cut_mult=tcfg.cut_mult,
            )
        else:
            raise ValueError(f"Unknown mode: {tcfg.mode}")

        mult_df[col] = m_arr
        w_out[col] = w_arr * m_arr

    # Enforce strict reduce-only mathematical invariants
    w_b_arr = w_base.to_numpy(dtype=float)
    w_o_arr = w_out.to_numpy(dtype=float)
    assert np.all(np.abs(w_o_arr) <= np.abs(w_b_arr) + 1e-12), "Reduce-only cap violated"
    assert np.all(w_o_arr * w_b_arr >= -1e-12), "Sign flip invariant violated"

    active_mask = np.abs(w_b_arr) > 1e-6
    throt_mask = active_mask & (np.abs(w_o_arr) < np.abs(w_b_arr) - 1e-6)
    n_active = int(active_mask.sum())
    n_throt = int(throt_mask.sum())
    pct_throt = (n_throt / n_active) if n_active > 0 else 0.0
    m_arr_all = mult_df.to_numpy(dtype=float)
    avg_mult = float(m_arr_all[throt_mask].mean()) if n_throt > 0 else 1.0
    return w_out, {"pct_throttled": pct_throt, "avg_mult": avg_mult}


def verify_all_causality_gates(
    u18_combined: dict[str, pd.DataFrame],
    v5_cfg: FuturesProConfig,
    funding_raw: dict[str, pd.Series],
) -> None:
    """Assert zero-lookahead and extension invariance on combined 18-coin V5 + Throttle fns."""
    slice_18 = {c: df.iloc[:1500].copy() for c, df in u18_combined.items()}

    checks: list[tuple[str, ThrottleConfig]] = [
        (
            "18C_all18_native_latch",
            ThrottleConfig("c1", "all18_native", "latch_level", 1.35, 0.35, 0.50, 48),
        ),
        (
            "18C_hybrid_mkt_latch",
            ThrottleConfig("c2", "hybrid_mkt", "latch_level", 1.35, 0.35, 0.50, 48),
        ),
        (
            "18C_mkt_all_18_latch",
            ThrottleConfig("c3", "mkt_all_18", "latch_level", 0.90, 0.25, 0.50, 48),
        ),
        (
            "18C_blend_50_50_latch",
            ThrottleConfig("c4", "blend_50_50", "latch_level", 1.10, 0.30, 0.50, 48),
        ),
    ]

    print("\n=== Causality & Reduce-Only Invariant Gate (1,500-bar slice, cutoff=75%) ===")
    for label, tcfg in checks:

        def _fn(d: dict[str, pd.DataFrame], _tc: ThrottleConfig = tcfg) -> pd.DataFrame:
            w_res, _ = build_throttled_v5_weights(d, v5_cfg, funding_raw, _tc)
            return w_res

        w_sample = _fn(slice_18)
        prefix_gross = float(w_sample.iloc[:1125].abs().sum().sum())
        assert prefix_gross > 10.0, f"Vacuous causality check on {label}: gross={prefix_gross}"
        assert verify_derivatives_zero_lookahead(_fn, slice_18, cutoff_ratio=0.75)
        assert verify_extension_invariance(_fn, slice_18, cut_fracs=(0.5, 0.75, 0.9))
        print(
            f"  [PASS] {label:<22} | prefix_gross={prefix_gross:7.1f} | "
            "ZeroLookahead=PASS | ExtensionInv=PASS | ReduceOnly=PASS"
        )


def print_data_summary(
    u18_combined: dict[str, pd.DataFrame],
    cs_all: dict[str, pd.Series],
) -> None:
    print(
        "\n=== All-18 Binance Vision Coverage & Crowding Dispersion (Post-Warmup t>=200) ==="
    )
    for label, coins in [("5 Majors", COINS_5), ("13 Altcoins", COINS_13)]:
        oi_cov = [float(u18_combined[c]["sum_open_interest"].notna().mean()) for c in coins]
        prem_cov = [float(u18_combined[c]["premium_close"].notna().mean()) for c in coins]
        glb_cov = [float(u18_combined[c]["count_long_short_ratio"].notna().mean()) for c in coins]
        cs_vals = np.concatenate([cs_all[c].iloc[200:].to_numpy(dtype=float) for c in coins])
        print(
            f"  {label:<11} | cov min/med: oi={min(oi_cov):.1%}/{np.median(oi_cov):.1%}, "
            f"prem={min(prem_cov):.1%}/{np.median(prem_cov):.1%}, "
            f"glbLS={min(glb_cov):.1%}/{np.median(glb_cov):.1%} | "
            f"cs std={np.std(cs_vals):.3f}, p90={np.quantile(cs_vals, 0.90):.2f}, "
            f"p95={np.quantile(cs_vals, 0.95):.2f}"
        )

    mkt5 = pd.DataFrame({c: cs_all[c] for c in COINS_5}).mean(axis=1).iloc[200:].to_numpy()
    mkt18 = pd.DataFrame({c: cs_all[c] for c in COINS_18}).mean(axis=1).iloc[200:].to_numpy()
    blend = np.concatenate(
        [
            (0.5 * cs_all[c].iloc[200:].to_numpy(dtype=float) + 0.5 * mkt5)
            for c in COINS_18
        ]
    )
    print(
        f"  Market Indices  | mkt_cs_5m std={np.std(mkt5):.3f} "
        f"(p90={np.quantile(mkt5, 0.90):.2f}, p95={np.quantile(mkt5, 0.95):.2f}) | "
        f"mkt_cs_18 std={np.std(mkt18):.3f} "
        f"(p90={np.quantile(mkt18, 0.90):.2f}, p95={np.quantile(mkt18, 0.95):.2f}) | "
        f"blend50 std={np.std(blend):.3f} (p95={np.quantile(blend, 0.95):.2f})"
    )


def run_alt13_conditional_audit(
    u18_combined: dict[str, pd.DataFrame],
    w_v5_18: pd.DataFrame,
    cs_all: dict[str, pd.Series],
) -> None:
    """Section 1: Non-overlapping conditional directional forward returns on 13 ALTCOINS ONLY."""
    warmup = 504
    horizons = (4, 12, 24)
    idx = w_v5_18.index[warmup:]
    mkt_5m = pd.DataFrame({c: cs_all[c] for c in COINS_5}).mean(axis=1).loc[idx].to_numpy()
    mkt_18 = pd.DataFrame({c: cs_all[c] for c in COINS_18}).mean(axis=1).loc[idx].to_numpy()

    w_sub = w_v5_18.loc[idx, COINS_13]
    dir_mat = np.sign(w_sub.to_numpy(dtype=float))
    active_mat = np.abs(w_sub.to_numpy(dtype=float)) > 1e-6
    close_mat = np.column_stack(
        [u18_combined[c]["close"].loc[idx].to_numpy(dtype=float) for c in COINS_13]
    )
    cs_nat_mat = np.column_stack([cs_all[c].loc[idx].to_numpy(dtype=float) for c in COINS_13])
    cs_m5_mat = np.repeat(mkt_5m[:, None], len(COINS_13), axis=1)
    cs_m18_mat = np.repeat(mkt_18[:, None], len(COINS_13), axis=1)

    buckets_nat = [
        ("Opposing (<-1.0)", -99.0, -1.0),
        ("Neutral [-1.0,+1.0]", -1.0, 1.0),
        ("Elevated (+1.0,+1.35]", 1.0, 1.35),
        ("Extreme (>+1.35)", 1.35, 99.0),
    ]
    buckets_mkt = [
        ("Opposing (<-0.8)", -99.0, -0.8),
        ("Neutral [-0.8,+0.8]", -0.8, 0.8),
        ("Elevated (+0.8,+1.0]", 0.8, 1.0),
        ("Extreme (>+1.0)", 1.0, 99.0),
    ]

    for title, cs_mat, buckets in [
        ("13 Altcoins — Native Coin crowding_score", cs_nat_mat, buckets_nat),
        ("13 Altcoins — 5-Major Market Index (mkt_cs_5m)", cs_m5_mat, buckets_mkt),
        ("13 Altcoins — All-18 Market Index (mkt_cs_18)", cs_m18_mat, buckets_mkt),
    ]:
        print(f"\n=== Section 1: Conditional Active V5 Forward Returns ({title}) ===")
        print(
            f"{'Horiz':>5} | {'Bucket':<22} | {'N':>6} | {'MeanDirRet':>10} | "
            f"{'WinRate':>7} | {'TailCVaR5%':>10} | {'WelchT vs Neut':>14}"
        )
        print("-" * 88)
        for h in horizons:
            fwd = np.full_like(close_mat, np.nan)
            if len(idx) > h:
                fwd[:-h, :] = close_mat[h:, :] / np.maximum(close_mat[:-h, :], 1e-12) - 1.0
            rows = np.arange(0, len(idx) - h, h)
            act_s = active_mat[rows]
            aligned_s = (dir_mat[rows] * cs_mat[rows])[act_s]
            ret_s = (dir_mat[rows] * fwd[rows])[act_s]
            valid = np.isfinite(aligned_s) & np.isfinite(ret_s)
            aligned_s = aligned_s[valid]
            ret_s = ret_s[valid]

            neut_lo, neut_hi = buckets[1][1], buckets[1][2]
            neut_rets = ret_s[(aligned_s >= neut_lo) & (aligned_s <= neut_hi)]

            for b_name, lo, hi in buckets:
                mask = (
                    (aligned_s >= lo) & (aligned_s <= hi)
                    if b_name.startswith("Neutral")
                    else (aligned_s > lo) & (aligned_s <= hi)
                )
                sub_r = ret_s[mask]
                n_obs = len(sub_r)
                if n_obs < 10:
                    print(
                        f"{f'+{h}h':>5} | {b_name:<22} | {n_obs:>6d} | {'N/A':>10} | "
                        f"{'N/A':>7} | {'N/A':>10} | {'N/A':>14}"
                    )
                    continue
                mean_r = float(np.mean(sub_r))
                win_r = float(np.mean(sub_r > 0.0))
                k_tail = max(1, int(math.ceil(0.05 * n_obs)))
                cvar5 = float(np.mean(np.sort(sub_r)[:k_tail]))
                if b_name.startswith("Neutral") or len(neut_rets) < 10:
                    wt_s = "ref"
                else:
                    wt_s = f"{float(ttest_ind(sub_r, neut_rets, equal_var=False).statistic):>+6.2f}"
                print(
                    f"{f'+{h}h':>5} | {b_name:<22} | {n_obs:>6d} | {mean_r:>+9.3%} | "
                    f"{win_r:>6.1%} | {cvar5:>+9.2%} | {wt_s:>14}"
                )


def _evaluate_variant(
    data_map: dict[str, pd.DataFrame],
    w_df: pd.DataFrame,
    stops: dict[str, pd.DataFrame],
    bt_cfg: FuturesBacktestConfig,
    funding_raw: dict[str, pd.Series],
    constraints: dict[str, FuturesSymbolConstraints],
    fold_bounds: list[tuple[pd.Timestamp, pd.Timestamp]],
    t_stats: dict[str, float],
) -> EvalMetrics:
    res = run_futures_portfolio_backtest(
        data_map,
        w_df,
        bt_cfg,
        funding_map=funding_raw,
        stop_levels=stops,
        constraints=constraints,
    )
    m = res.metrics
    ann_ret = (1.0 + m.geom_daily_return) ** 365.0 - 1.0 if m.geom_daily_return > -1.0 else -1.0
    ret_per_gr = ann_ret / max(1e-6, m.avg_gross_leverage)

    dr = res.daily_returns.dropna()
    worst_d = float(dr.min()) if not dr.empty else 0.0
    k_tail = max(1, int(math.ceil(0.05 * len(dr)))) if not dr.empty else 1
    cvar_95 = float(dr.nsmallest(k_tail).mean()) if not dr.empty else 0.0

    fold_stats: list[tuple[float, float, float]] = []
    for s_ts, e_ts in fold_bounds:
        w_sl = w_df[(w_df.index >= s_ts) & (w_df.index <= e_ts)]
        d_sl = {c: df[(df.index >= s_ts) & (df.index <= e_ts)] for c, df in data_map.items()}
        st_sl = {c: sdf[(sdf.index >= s_ts) & (sdf.index <= e_ts)] for c, sdf in stops.items()}
        f_res = run_futures_portfolio_backtest(
            d_sl,
            w_sl,
            bt_cfg,
            funding_map=funding_raw,
            stop_levels=st_sl,
            constraints=constraints,
        )
        fm = f_res.metrics
        fold_stats.append((fm.total_return, fm.sharpe_ratio, fm.max_drawdown))

    return EvalMetrics(
        res=res,
        tot_ret=m.total_return,
        sharpe=m.sharpe_ratio,
        max_dd=m.max_drawdown,
        calmar=m.calmar_ratio,
        avg_gross=m.avg_gross_leverage,
        ret_per_gross=ret_per_gr,
        pct_throttled=t_stats["pct_throttled"],
        avg_mult_throttled=t_stats["avg_mult"],
        n_trades=len(res.trades),
        cost_drag=m.total_cost_drag,
        worst_day=worst_d,
        cvar_95=cvar_95,
        fold_stats=fold_stats,
    )


def _fold_bounds_from_index(
    idx: pd.DatetimeIndex, warmup_skip: int = 300, n_folds: int = 5
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    active_idx = idx[warmup_skip:]
    n = len(active_idx)
    step = n // n_folds
    return [
        (active_idx[f * step], active_idx[n - 1 if f == n_folds - 1 else (f + 1) * step - 1])
        for f in range(n_folds)
    ]


def _beat_counts(cand: EvalMetrics, base: EvalMetrics) -> tuple[int, int, int]:
    pos_f = sum(1 for r, _, _ in cand.fold_stats if r > 0.0)
    sh_beat = sum(
        1
        for (_, sc, _), (_, sb, _) in zip(cand.fold_stats, base.fold_stats, strict=True)
        if sc > sb + 1e-9
    )
    dd_beat = sum(
        1
        for (_, _, dc), (_, _, db) in zip(cand.fold_stats, base.fold_stats, strict=True)
        if dc < db - 1e-9
    )
    return pos_f, sh_beat, dd_beat


def _print_ab_header(title: str) -> None:
    print(f"\n=== {title} ===")
    print(
        f"{'Variant':<18} | {'Cost':<5} | {'TotRet':>7} | {'Sharpe':>6} | {'MaxDD':>6} | "
        f"{'Calmar':>6} | {'AvgGr':>5} | {'Ret/Gr':>6} | {'%Throt':>6} | {'Trades':>6} | "
        f"{'CostDr':>6} | {'WorstD':>7} | {'CVaR95':>7} | {'5F+':>3} | {'ShBt':>4} | {'DDBt':>4}"
    )
    print("-" * 144)


def _print_ab_row(name: str, tier: str, ev: EvalMetrics, base: EvalMetrics | None) -> None:
    pos_f = sum(1 for r, _, _ in ev.fold_stats if r > 0.0)
    if base is None:
        sh_s, dd_s = " ref", " ref"
    else:
        _, sh_b, dd_b = _beat_counts(ev, base)
        sh_s, dd_s = f"{sh_b}/5", f"{dd_b}/5"
    print(
        f"{name:<18} | {tier:<5} | {ev.tot_ret:>+6.2%} | {ev.sharpe:>6.2f} | {ev.max_dd:>5.2%} | "
        f"{ev.calmar:>6.2f} | {ev.avg_gross:>5.2f} | {ev.ret_per_gross:>5.1%} | "
        f"{ev.pct_throttled:>5.1%} | {ev.n_trades:>6d} | {ev.cost_drag:>5.2%} | "
        f"{ev.worst_day:>+6.2%} | {ev.cvar_95:>+6.2%} | {pos_f}/5 | {sh_s:>4} | {dd_s:>4}"
    )


def main() -> None:
    u18_raw = load_futures_universe(COINS_18, "1h")
    v18_raw = load_vision_universe("1h", COINS_18)
    if len(u18_raw) < 18 or len(v18_raw) < 18:
        missing = sorted(set(COINS_18) - set(v18_raw))
        raise RuntimeError(f"Missing Binance Vision 1h parquets for: {missing}")

    u18_combined, start_ts, end_ts = build_combined_18_universe(u18_raw, v18_raw)
    funding_raw, constraints = load_funding_and_constraints(COINS_18)
    v5_cfg = FuturesProConfig()
    costs = make_cost_configs(24)

    print(
        f"Aligned 18-Coin Universe: {start_ts.strftime('%Y-%m-%d %H:%M')} -> "
        f"{end_ts.strftime('%Y-%m-%d %H:%M')} ({len(u18_combined['BTC'])} bars)"
    )

    cs_all = compute_all_crowding_scores(u18_combined, funding_raw, COINS_18)
    feats_5m = compute_causal_deriv_features(
        {c: u18_combined[c] for c in COINS_5}, funding_raw
    )
    for c in COINS_5:
        assert np.allclose(
            cs_all[c].to_numpy(dtype=float),
            feats_5m[c]["crowding_score"].to_numpy(dtype=float),
            atol=1e-12,
        ), f"Crowding score mismatch on {c}"

    print_data_summary(u18_combined, cs_all)
    verify_all_causality_gates(u18_combined, v5_cfg, funding_raw)

    # Precompute base V5 weights & Chandelier intrabar stop levels
    w_v5_18 = generate_futures_pro_weights(u18_combined, v5_cfg)
    _, stops_18 = _chandelier_direction_with_stops(u18_combined, v5_cfg)
    folds_18 = _fold_bounds_from_index(w_v5_18.index, warmup_skip=300, n_folds=5)

    # Section 1: Conditional forward returns on 13 Altcoins ONLY
    run_alt13_conditional_audit(u18_combined, w_v5_18, cs_all)

    # Section 2: Controlled 13-Altcoin-Only Head-to-Head (5 Majors untouched)
    variants_alt13 = [
        ThrottleConfig("A_V5_Base", "none", "none"),
        ThrottleConfig("Alt13_Nat_1.15", "alt13_native_only", "latch_level", 1.15, 0.30, 0.50, 48),
        ThrottleConfig("Alt13_Nat_1.35", "alt13_native_only", "latch_level", 1.35, 0.35, 0.50, 48),
        ThrottleConfig("Alt13_Nat_1.50", "alt13_native_only", "latch_level", 1.50, 0.35, 0.50, 48),
        ThrottleConfig(
            "Alt13_Nat_Roll", "alt13_native_only", "latch_rollover", 1.35, 0.15, 0.50, 48
        ),
        ThrottleConfig("Alt13_Mkt5_0.90", "alt13_mkt5m_only", "latch_level", 0.90, 0.25, 0.50, 48),
        ThrottleConfig("Alt13_Mkt5_1.10", "alt13_mkt5m_only", "latch_level", 1.10, 0.25, 0.50, 48),
        ThrottleConfig("Alt13_Mkt5_1.35", "alt13_mkt5m_only", "latch_level", 1.35, 0.35, 0.50, 48),
        ThrottleConfig("Alt13_Mkt18_0.90", "alt13_mkt18_only", "latch_level", 0.90, 0.25, 0.50, 48),
        ThrottleConfig("Alt13_Mkt18_1.10", "alt13_mkt18_only", "latch_level", 1.10, 0.25, 0.50, 48),
    ]

    _print_ab_header("Section 2: Controlled 13-Altcoin-Only Head-to-Head (5 Majors Untouched)")
    base_cache: dict[str, EvalMetrics] = {}
    for tier in ("Taker", "Maker"):
        bt_cfg = costs[tier]
        for tcfg in variants_alt13:
            w_var, t_stats = build_throttled_v5_weights(
                u18_combined, v5_cfg, funding_raw, tcfg, w_v5_18, cs_all
            )
            ev = _evaluate_variant(
                u18_combined, w_var, stops_18, bt_cfg, funding_raw, constraints, folds_18, t_stats
            )
            if tcfg.name == "A_V5_Base":
                base_cache[tier] = ev
                _print_ab_row(tcfg.name, tier, ev, None)
            else:
                _print_ab_row(tcfg.name, tier, ev, base_cache[tier])
        if tier == "Taker":
            print("-" * 144)

    # Section 3: Full 18-Coin Production V5 Head-to-Head
    variants_full = [
        ThrottleConfig("A_V5_Base", "none", "none"),
        ThrottleConfig("B1_5M_Only_1.35", "5m_only", "latch_level", 1.35, 0.35, 0.50, 48),
        ThrottleConfig("B2_All18_Nat_1.25", "all18_native", "latch_level", 1.25, 0.30, 0.50, 48),
        ThrottleConfig("B3_All18_Nat_1.35", "all18_native", "latch_level", 1.35, 0.35, 0.50, 48),
        ThrottleConfig("B4_All18_Nat_1.50", "all18_native", "latch_level", 1.50, 0.35, 0.50, 48),
        ThrottleConfig("B5_All18_Nat_C25", "all18_native", "latch_level", 1.35, 0.35, 0.25, 48),
        ThrottleConfig("B6_Hyb_Mkt5_1.35", "hybrid_mkt", "latch_level", 1.35, 0.35, 0.50, 48),
        ThrottleConfig("B7_Hyb_Mkt5_C25", "hybrid_mkt", "latch_level", 1.35, 0.35, 0.25, 48),
        ThrottleConfig("B8_Mkt5_All_0.90", "mkt_all_5m", "latch_level", 0.90, 0.25, 0.50, 48),
        ThrottleConfig("B9_Mkt18_All_0.90", "mkt_all_18", "latch_level", 0.90, 0.25, 0.50, 48),
        ThrottleConfig("B10_Mkt18_All_1.10", "mkt_all_18", "latch_level", 1.10, 0.25, 0.50, 48),
        ThrottleConfig("B11_Blend50_1.10", "blend_50_50", "latch_level", 1.10, 0.30, 0.50, 48),
        ThrottleConfig("B12_Blend50_1.25", "blend_50_50", "latch_level", 1.25, 0.30, 0.50, 48),
    ]

    evals_full: dict[tuple[str, str], EvalMetrics] = {}
    _print_ab_header("Section 3: Full 18-Coin Production FuturesPro V5 Head-to-Head")
    for tier in ("Taker", "Maker"):
        bt_cfg = costs[tier]
        for tcfg in variants_full:
            if tcfg.name == "A_V5_Base":
                ev = base_cache[tier]
                evals_full[(tier, tcfg.name)] = ev
                _print_ab_row(tcfg.name, tier, ev, None)
                continue
            w_var, t_stats = build_throttled_v5_weights(
                u18_combined, v5_cfg, funding_raw, tcfg, w_v5_18, cs_all
            )
            ev = _evaluate_variant(
                u18_combined, w_var, stops_18, bt_cfg, funding_raw, constraints, folds_18, t_stats
            )
            evals_full[(tier, tcfg.name)] = ev
            _print_ab_row(tcfg.name, tier, ev, base_cache[tier])
        if tier == "Taker":
            print("-" * 144)

    # Section 4: Parameter Plateau Comparison (18-Coin Taker)
    base_taker = base_cache["Taker"]
    bt_taker = costs["Taker"]
    sweep_cfgs: list[ThrottleConfig] = []
    for cut in (0.50, 0.25):
        for ethr in (1.00, 1.15, 1.25, 1.35, 1.50, 1.65):
            sweep_cfgs.append(
                ThrottleConfig(
                    f"Nat18_E{ethr:.2f}_C{int(cut*100)}",
                    "all18_native",
                    "latch_level",
                    ethr,
                    0.30,
                    cut,
                    48,
                )
            )
    for ethr in (1.00, 1.15, 1.25, 1.35, 1.50):
        sweep_cfgs.append(
            ThrottleConfig(
                f"Hyb_E{ethr:.2f}_C50", "hybrid_mkt", "latch_level", ethr, 0.30, 0.50, 48
            )
        )
    for ethr in (0.75, 0.90, 1.05, 1.20):
        sweep_cfgs.append(
            ThrottleConfig(
                f"Mkt18_E{ethr:.2f}_C50", "mkt_all_18", "latch_level", ethr, 0.25, 0.50, 48
            )
        )
    for ethr in (0.95, 1.10, 1.25, 1.40):
        sweep_cfgs.append(
            ThrottleConfig(
                f"Bld50_E{ethr:.2f}_C50", "blend_50_50", "latch_level", ethr, 0.30, 0.50, 48
            )
        )

    print("\n=== Section 4: Parameter Plateau Comparison (18-Coin Taker vs A_V5_Base) ===")
    print(
        f"{'Config':<16} | {'Scope':<12} | {'dTotRet':>8} | {'dSharpe':>7} | {'dMaxDD':>7} | "
        f"{'dCalmar':>7} | {'dRet/Gr':>7} | {'%Throt':>6} | {'ShBt':>4} | {'DDBt':>4}"
    )
    print("-" * 108)
    for scfg in sweep_cfgs:
        w_s, t_s = build_throttled_v5_weights(
            u18_combined, v5_cfg, funding_raw, scfg, w_v5_18, cs_all
        )
        ev = _evaluate_variant(
            u18_combined, w_s, stops_18, bt_taker, funding_raw, constraints, folds_18, t_s
        )
        _, sh_b, dd_b = _beat_counts(ev, base_taker)
        print(
            f"{scfg.name:<16} | {scfg.scope:<12} | {ev.tot_ret - base_taker.tot_ret:>+7.2%} | "
            f"{ev.sharpe - base_taker.sharpe:>+7.3f} | {ev.max_dd - base_taker.max_dd:>+6.2%} | "
            f"{ev.calmar - base_taker.calmar:>+7.3f} | "
            f"{ev.ret_per_gross - base_taker.ret_per_gross:>+6.1%} | "
            f"{ev.pct_throttled:>5.1%} | {sh_b}/5  | {dd_b}/5"
        )

    # Section 5: 5-Fold Side-by-Side Breakdown (18-Coin Taker)
    nat_names = ["B2_All18_Nat_1.25", "B3_All18_Nat_1.35", "B4_All18_Nat_1.50"]
    best_nat_name = max(nat_names, key=lambda n: evals_full[("Taker", n)].sharpe)
    proxy_names = ["B6_Hyb_Mkt5_1.35", "B8_Mkt5_All_0.90", "B9_Mkt18_All_0.90", "B11_Blend50_1.10"]
    best_proxy_name = max(proxy_names, key=lambda n: evals_full[("Taker", n)].sharpe)

    best_nat = evals_full[("Taker", best_nat_name)]
    best_hyb = evals_full[("Taker", "B6_Hyb_Mkt5_1.35")]
    best_proxy = evals_full[("Taker", best_proxy_name)]

    print(
        f"\n=== Section 5: 5-Fold Side-by-Side (18-Coin Taker: "
        f"Base vs {best_nat_name} vs B6_Hyb_Mkt5_1.35 vs {best_proxy_name}) ==="
    )
    print(
        f"{'Fold':<20} | {'Base R/Sh/DD':<19} | {f'{best_nat_name[:16]}':<19} | "
        f"{'Hyb_Mkt5_1.35':<19} | {f'{best_proxy_name[:16]}':<19}"
    )
    print("-" * 108)
    for fi, (s_ts, e_ts) in enumerate(folds_18):
        lbl = f"F{fi + 1} {s_ts.strftime('%m-%d')}..{e_ts.strftime('%m-%d')}"
        vals = [base_taker, best_nat, best_hyb, best_proxy]
        cols = [
            f"{ev.fold_stats[fi][0]:+6.1%} {ev.fold_stats[fi][1]:5.2f} {ev.fold_stats[fi][2]:5.1%}"
            for ev in vals
        ]
        print(f"{lbl:<20} | {cols[0]:<19} | {cols[1]:<19} | {cols[2]:<19} | {cols[3]:<19}")


if __name__ == "__main__":
    main()
