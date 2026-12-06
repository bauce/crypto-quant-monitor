"""Deep stress-test & plateau audit for #1 Oversold Short Cooling (`entry_block`).

Answers five skeptical questions before any production change:
  1. Is `RSI_Blk` / `MADev_Blk` genuinely picking oversold zones, or just blindly
     deleting shorts (`NoShorts` / `ShortScale80` / inverse `RSI>=50` controls)?
     Does Sharpe peak cleanly in the oversold region or climb monotonically to Long-Only?
     Also checks symmetric overbought LONG gating.
  2. Decomposition: does the edge come from blocking `new_only` short entries,
     `add_only` pyramiding into oversold floors, or both (`entry_and_add`)? And does
     it work standalone on `B0_V5_Raw` without `mkt_all_5m`?
  3. Robustness: sensitivity to RSI window/timeframe (`4h RSI(10/14/21)`, `1h RSI(24)`,
     `6h RSI(14)`, `MA48/ATR48`), 18-coin breadth (`N/18`), performance minus the #1
     best coin, 10-fold OOS consistency, and 5,000x 5-day paired block-bootstrap p-value.
  4. Live 2000-bar rolling-window parity & strict zero-lookahead / extension invariance.

All production files under `src/` remain untouched.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from audit_derivatives_alpha import (
    COINS_18,
    load_funding_and_constraints,
    load_vision_universe,
    make_cost_configs,
)
from audit_v5_corr_funding import eval_weights, print_table
from audit_v5_short_filters import (
    apply_short_gate,
    compute_causal_4h_rsi,
    compute_causal_ma_atr_dev,
)

from quant.backtest.futures_engine import (
    verify_extension_invariance,
    verify_zero_lookahead,
)
from quant.strategies.futures_pro import (
    FuturesProConfig,
    _chandelier_direction_with_stops,
    compute_crowding_scores,
    generate_futures_pro_weights,
)


def compute_causal_tf_rsi(
    ohlcv_map: dict[str, pd.DataFrame],
    index: pd.DatetimeIndex,
    hours: int = 4,
    period: int = 14,
) -> pd.DataFrame:
    """Strictly causal Wilder RSI over completed `hours`-hour bars mapped to 1h bars."""
    if hours == 4 and period == 14:
        return compute_causal_4h_rsi(ohlcv_map, index, period=14)
    out = pd.DataFrame(50.0, index=index, columns=list(ohlcv_map.keys()), dtype=float)
    target_tz = index.tz
    epoch = pd.Timestamp("1970-01-01", tz=target_tz)

    for coin, df_raw in ohlcv_map.items():
        s = df_raw["close"].sort_index().dropna()
        if s.empty:
            continue
        if s.index.tz != target_tz:
            s.index = (
                s.index.tz_localize(target_tz)
                if s.index.tz is None
                else s.index.tz_convert(target_tz)
            )
        if hours <= 1:
            closed = s.to_frame(name="close")
        else:
            bucket = (s.index - epoch) // pd.Timedelta(hours=hours)
            hour_off = pd.Series(
                ((s.index - epoch) // pd.Timedelta(hours=1)) % hours, index=s.index
            )
            grp = s.groupby(bucket)
            agg = pd.DataFrame(
                {
                    "close": grp.last(),
                    "cnt": grp.count(),
                    "last_off": hour_off.groupby(bucket).last(),
                    "end_ts": pd.Series(s.index, index=s.index).groupby(bucket).last(),
                }
            )
            closed = agg[(agg["cnt"] == hours) | (agg["last_off"] == hours - 1)].set_index(
                "end_ts"
            )
        if len(closed) <= period + 2:
            continue
        diff = closed["close"].diff()
        gain = diff.clip(lower=0.0)
        loss = (-diff).clip(lower=0.0)
        alpha = 1.0 / float(period)
        avg_g = gain.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
        avg_l = loss.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
        rs = avg_g / avg_l.clip(lower=1e-12)
        rsi = 100.0 - (100.0 / (1.0 + rs))
        rsi.iloc[:period] = np.nan
        out[coin] = rsi.reindex(index, method="ffill").fillna(50.0)
    return out


def apply_short_gate_decomposed(
    w_base: pd.DataFrame,
    cond: pd.DataFrame,
    *,
    scope: str = "entry_and_add",  # "new_only" | "add_only" | "entry_and_add"
    warmup: int = 240,
) -> tuple[pd.DataFrame, int]:
    """Decompose short entry_block into initial new-short vs pyramid add-short gating."""
    if scope == "entry_and_add":
        return apply_short_gate(w_base, cond, mode="entry_block", warmup=warmup)
    w_out = w_base.copy()
    triggered = 0
    for col in w_base.columns:
        w_arr = w_base[col].to_numpy(dtype=float)
        c_arr = cond[col].reindex(w_base.index).fillna(False).to_numpy(dtype=bool)
        out_col = w_arr.copy()
        prev_w = float(w_arr[max(0, warmup - 1)]) if warmup > 0 else 0.0
        for t in range(max(1, warmup), len(w_arr)):
            tgt = float(w_arr[t])
            if tgt >= 0.0 or not c_arr[t]:
                out_col[t] = tgt
                prev_w = tgt
                continue
            is_new = prev_w >= -1e-12
            is_add = (prev_w < -1e-12) and (abs(tgt) > abs(prev_w) + 1e-6)
            if scope == "new_only" and is_new:
                triggered += 1
                new_w = 0.0
            elif scope == "add_only" and is_add:
                triggered += 1
                new_w = prev_w
            else:
                new_w = tgt
            out_col[t] = new_w
            prev_w = new_w
        w_out[col] = out_col
    return w_out, triggered


def apply_long_gate(
    w_base: pd.DataFrame,
    cond: pd.DataFrame,
    warmup: int = 240,
) -> tuple[pd.DataFrame, int]:
    """Symmetric overbought entry_block for LONG legs (`w > 0`)."""
    w_out = w_base.copy()
    triggered = 0
    for col in w_base.columns:
        w_arr = w_base[col].to_numpy(dtype=float)
        c_arr = cond[col].reindex(w_base.index).fillna(False).to_numpy(dtype=bool)
        out_col = w_arr.copy()
        prev_w = float(w_arr[max(0, warmup - 1)]) if warmup > 0 else 0.0
        for t in range(max(1, warmup), len(w_arr)):
            tgt = float(w_arr[t])
            if tgt <= 0.0 or not c_arr[t]:
                out_col[t] = tgt
                prev_w = tgt
                continue
            is_entry_or_add = prev_w <= 1e-12 or abs(tgt) > abs(prev_w) + 1e-6
            if is_entry_or_add:
                triggered += 1
                new_w = 0.0 if prev_w <= 1e-12 else prev_w
            else:
                new_w = tgt
            out_col[t] = new_w
            prev_w = new_w
        w_out[col] = out_col
    return w_out, triggered


def _daily_sharpe_ann(d_rets: np.ndarray) -> float:
    if len(d_rets) < 20:
        return 0.0
    sd = float(np.std(d_rets, ddof=1))
    return float((np.mean(d_rets) / sd) * math.sqrt(365.0)) if sd > 1e-12 else 0.0


def run_breadth_bootstrap_and_10fold(
    name: str,
    res_cand_t: object,
    res_base_t: object,
    res_cand_m: object,
    res_base_m: object,
) -> None:
    """Print per-coin breadth, excl-top-1 coin, 10-fold OOS, and 5000x 5d block bootstrap."""
    from quant.backtest.futures_engine import FuturesBacktestResult

    rc_t: FuturesBacktestResult = res_cand_t  # type: ignore[assignment]
    rb_t: FuturesBacktestResult = res_base_t  # type: ignore[assignment]
    rc_m: FuturesBacktestResult = res_cand_m  # type: ignore[assignment]
    rb_m: FuturesBacktestResult = res_base_m  # type: ignore[assignment]

    def _coin_contrib(res: FuturesBacktestResult) -> dict[str, float]:
        mp: dict[str, float] = {c: 0.0 for c in COINS_18}
        for tr in res.trades:
            mp[tr.symbol] = mp.get(tr.symbol, 0.0) + float(tr.net_contrib) * 100.0
        return mp

    cb = _coin_contrib(rb_t)
    cc = _coin_contrib(rc_t)
    deltas = {c: cc[c] - cb[c] for c in COINS_18}
    improved = sum(1 for v in deltas.values() if v > 1e-4)
    worsened = sum(1 for v in deltas.values() if v < -1e-4)
    top3 = sorted(deltas.items(), key=lambda x: x[1], reverse=True)[:3]
    bot2 = sorted(deltas.items(), key=lambda x: x[1])[:2]
    best_c = top3[0][0]
    excl_top1 = sum(v for c, v in deltas.items() if c != best_c)

    # 10-fold OOS (strict chronological 10-slice Sharpe & DD wins)
    def _folds10(eq: pd.Series) -> tuple[list[float], list[float]]:
        s = eq.iloc[504:]
        edges = np.linspace(0, len(s), 11, dtype=int)
        shs: list[float] = []
        dds: list[float] = []
        for k in range(10):
            sub = s.iloc[edges[k] : edges[k + 1]]
            r = sub.pct_change().dropna()
            sh = float((r.mean() / r.std()) * math.sqrt(8760.0)) if float(r.std()) > 1e-12 else 0.0
            dd = float(((sub.cummax() - sub) / sub.cummax().replace(0.0, np.nan)).max())
            shs.append(sh)
            dds.append(dd)
        return shs, dds

    sh_b_t, dd_b_t = _folds10(rb_t.equity_curve)
    sh_c_t, dd_c_t = _folds10(rc_t.equity_curve)
    sh_b_m, dd_b_m = _folds10(rb_m.equity_curve)
    sh_c_m, dd_c_m = _folds10(rc_m.equity_curve)
    w10_t = (
        sum(1 for a, b in zip(sh_c_t, sh_b_t, strict=True) if a > b + 1e-4),
        sum(1 for a, b in zip(dd_c_t, dd_b_t, strict=True) if a < b - 1e-4),
    )
    w10_m = (
        sum(1 for a, b in zip(sh_c_m, sh_b_m, strict=True) if a > b + 1e-4),
        sum(1 for a, b in zip(dd_c_m, dd_b_m, strict=True) if a < b - 1e-4),
    )

    # Paired 5-day circular block bootstrap (5,000 samples) on post-warmup daily returns
    def _bootstrap(
        res_c: FuturesBacktestResult, res_b: FuturesBacktestResult
    ) -> tuple[float, float, float]:
        dc = res_c.equity_curve.iloc[504:].resample("1D").last().pct_change().dropna().to_numpy()
        db = res_b.equity_curve.iloc[504:].resample("1D").last().pct_change().dropna().to_numpy()
        n = min(len(dc), len(db))
        dc, db = dc[:n], db[:n]
        blk = 5
        n_blk = math.ceil(n / blk)
        rng = np.random.default_rng(42)
        d_sh: list[float] = []
        for _ in range(5000):
            starts = rng.integers(0, n, size=n_blk)
            idx = np.concatenate([np.arange(s, s + blk) % n for s in starts])[:n]
            d_sh.append(_daily_sharpe_ann(dc[idx]) - _daily_sharpe_ann(db[idx]))
        arr = np.array(d_sh)
        return (
            float(np.mean(arr > 0.0)),
            float(np.quantile(arr, 0.05)),
            float(np.quantile(arr, 0.95)),
        )

    p_t, lo_t, hi_t = _bootstrap(rc_t, rb_t)
    p_m, lo_m, hi_m = _bootstrap(rc_m, rb_m)

    top3_s = ", ".join(f"{c}({v:+.2f}%)" for c, v in top3)
    bot2_s = ", ".join(f"{c}({v:+.2f}%)" for c, v in bot2)
    print(f"\n  [{name}]")
    print(
        f"    Coin Breadth (Taker): {improved}/18 improved, {worsened}/18 worsened | "
        f"Sum dContrib excl #{best_c}: {excl_top1:+.2f}%"
    )
    print(f"    Top3: {top3_s} | Bot2: {bot2_s}")
    print(
        f"    10-Fold OOS Wins: Taker {w10_t[0]}/10s {w10_t[1]}/10d | "
        f"Maker {w10_m[0]}/10s {w10_m[1]}/10d"
    )
    print(
        f"    Paired 5d-Block Bootstrap (5000x): "
        f"Taker P(dSh>0)={p_t:.1%} [5%,95%]=({lo_t:+.3f},{hi_t:+.3f}) | "
        f"Maker P(dSh>0)={p_m:.1%} [5%,95%]=({lo_m:+.3f},{hi_m:+.3f})"
    )


def run_2000bar_parity_and_causal_checks(
    ohlcv_18: dict[str, pd.DataFrame],
    v18: dict[str, pd.DataFrame],
    funding: dict[str, pd.Series],
) -> None:
    print("\n=== Section 4: 2000-Bar Live Rolling Window Parity & Zero-Lookahead ===")
    cfg_prod = FuturesProConfig(crowding_scope="mkt_all_5m")
    idx_full = ohlcv_18["BTC"].index
    cs_full = compute_crowding_scores(v18, idx_full, funding)
    w_full = generate_futures_pro_weights(ohlcv_18, cfg_prod, crowding_scores=cs_full)
    rsi_full = compute_causal_4h_rsi(ohlcv_18, idx_full, period=14)
    dev_full = compute_causal_ma_atr_dev(ohlcv_18, idx_full, window=24)

    # Simulate DashboardState retaining only df.tail(2000)
    ohlcv_2k = {c: df.iloc[-2000:].copy() for c, df in ohlcv_18.items()}
    v18_2k = {c: df.iloc[-2000:].copy() for c, df in v18.items()}
    idx_2k = ohlcv_2k["BTC"].index
    cs_2k = compute_crowding_scores(v18_2k, idx_2k, funding)
    w_2k = generate_futures_pro_weights(ohlcv_2k, cfg_prod, crowding_scores=cs_2k)
    rsi_2k = compute_causal_4h_rsi(ohlcv_2k, idx_2k, period=14)
    dev_2k = compute_causal_ma_atr_dev(ohlcv_2k, idx_2k, window=24)

    for lbl, fn_full, fn_2k in [
        (
            "RSI_Blk_30",
            lambda: apply_short_gate(w_full, rsi_full < 30.0, mode="entry_block")[0],
            lambda: apply_short_gate(w_2k, rsi_2k < 30.0, mode="entry_block")[0],
        ),
        (
            "MADev_Blk_-2.5",
            lambda: apply_short_gate(w_full, dev_full < -2.5, mode="entry_block")[0],
            lambda: apply_short_gate(w_2k, dev_2k < -2.5, mode="entry_block")[0],
        ),
        (
            "Combo_Blk_30_2.5",
            lambda: apply_short_gate(
                w_full, (rsi_full < 30.0) | (dev_full < -2.5), mode="entry_block"
            )[0],
            lambda: apply_short_gate(
                w_2k, (rsi_2k < 30.0) | (dev_2k < -2.5), mode="entry_block"
            )[0],
        ),
    ]:
        wf = fn_full().iloc[-500:]
        w2 = fn_2k().iloc[-500:]
        max_diff = float((wf - w2).abs().max().max())
        exact_pct = float(((wf - w2).abs() < 1e-6).to_numpy().mean())
        print(
            f"  Live 2000-bar parity [{lbl}]: "
            f"max_abs_diff={max_diff:.6f}, match<1e-6={exact_pct:.1%}"
        )

    def _combo_pipe(ohlcv_sub: dict[str, pd.DataFrame]) -> pd.DataFrame:
        w = generate_futures_pro_weights(ohlcv_sub, cfg_prod, crowding_scores=cs_full)
        r = compute_causal_4h_rsi(ohlcv_sub, w.index, period=14)
        d = compute_causal_ma_atr_dev(ohlcv_sub, w.index, window=24)
        return apply_short_gate(w, (r < 30.0) | (d < -2.5), mode="entry_block")[0]

    verify_zero_lookahead(_combo_pipe, ohlcv_18)
    verify_extension_invariance(_combo_pipe, ohlcv_18)
    print("  PASS zero_lookahead & extension_invariance (<1e-12): Combo_Blk_30_2.5")


def main() -> None:
    v18 = load_vision_universe("1h", COINS_18)
    funding, constraints = load_funding_and_constraints(COINS_18)
    ohlcv_18 = {c: df[["open", "high", "low", "close", "volume"]].copy() for c, df in v18.items()}
    idx = ohlcv_18["BTC"].index

    cfg_raw = FuturesProConfig(crowding_scope="off")
    cfg_prod = FuturesProConfig(crowding_scope="mkt_all_5m")
    cs_5m = compute_crowding_scores(v18, idx, funding)
    _, chand_stops = _chandelier_direction_with_stops(ohlcv_18, cfg_prod)

    w_raw = generate_futures_pro_weights(ohlcv_18, cfg_raw)
    w_prod = generate_futures_pro_weights(ohlcv_18, cfg_prod, crowding_scores=cs_5m)
    costs = make_cost_configs(24)

    b1_t, res_b1_t = eval_weights(
        "B1_V5_Prod", ohlcv_18, w_prod, costs["Taker"], funding, constraints, chand_stops
    )
    b1_m, res_b1_m = eval_weights(
        "B1_V5_Prod", ohlcv_18, w_prod, costs["Maker"], funding, constraints, chand_stops
    )
    b0_t, _ = eval_weights(
        "B0_V5_Raw",
        ohlcv_18,
        w_raw,
        costs["Taker"],
        funding,
        constraints,
        chand_stops,
        ref_stats=b1_t,
    )
    b0_m, _ = eval_weights(
        "B0_V5_Raw",
        ohlcv_18,
        w_raw,
        costs["Maker"],
        funding,
        constraints,
        chand_stops,
        ref_stats=b1_m,
    )

    rsi4_14 = compute_causal_tf_rsi(ohlcv_18, idx, hours=4, period=14)
    rsi4_10 = compute_causal_tf_rsi(ohlcv_18, idx, hours=4, period=10)
    rsi4_21 = compute_causal_tf_rsi(ohlcv_18, idx, hours=4, period=21)
    rsi1_24 = compute_causal_tf_rsi(ohlcv_18, idx, hours=1, period=24)
    rsi6_14 = compute_causal_tf_rsi(ohlcv_18, idx, hours=6, period=14)
    dev24 = compute_causal_ma_atr_dev(ohlcv_18, idx, window=24)
    dev48 = compute_causal_ma_atr_dev(ohlcv_18, idx, window=48)

    # Section 1: Controls + Full Upper-Bound Plateau + Symmetric Long Overbought Check
    sec1_map: dict[str, pd.DataFrame] = {
        "CTRL_NoShorts": w_prod.clip(lower=0.0),
        "CTRL_ShortScale80": w_prod.where(w_prod >= 0.0, w_prod * 0.80),
        "CTRL_RevRSI_ge50": apply_short_gate(w_prod, rsi4_14 >= 50.0, mode="entry_block")[0],
    }
    for thr in [20, 25, 28, 30, 32, 35, 38, 40, 45, 50, 60]:
        w_v, ev = apply_short_gate(w_prod, rsi4_14 < float(thr), mode="entry_block")
        sec1_map[f"RSI4_Blk_{thr} ({ev})"] = w_v
    for thr in [-3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0]:
        w_v, ev = apply_short_gate(w_prod, dev24 < thr, mode="entry_block")
        sec1_map[f"MADev_Blk_{thr:.1f} ({ev})"] = w_v
    for r_t, d_t in [(25, -3.0), (30, -2.5), (30, -2.0), (35, -2.0)]:
        w_v, ev = apply_short_gate(
            w_prod, (rsi4_14 < float(r_t)) | (dev24 < d_t), mode="entry_block"
        )
        sec1_map[f"Combo_Blk_{r_t}_{d_t:.1f} ({ev})"] = w_v
    # Symmetric Long Overbought check
    for thr in [65, 70, 75]:
        sec1_map[f"LongOB_RSI>{thr}"] = apply_long_gate(w_prod, rsi4_14 > float(thr))[0]
    w_combo_30_25 = sec1_map[next(k for k in sec1_map if k.startswith("Combo_Blk_30_-2.5"))]
    sec1_map["Sym_RSI30_25_Long70"] = apply_long_gate(w_combo_30_25, rsi4_14 > 70.0)[0]

    # Section 2: Decomposition (`new_only` vs `add_only` vs `entry_and_add`) & B0_V5_Raw
    sec2_map: dict[str, pd.DataFrame] = {}
    for lbl, cond in [
        ("RSI_30", rsi4_14 < 30.0),
        ("RSI_35", rsi4_14 < 35.0),
        ("MADev_-2.5", dev24 < -2.5),
        ("MADev_-2.0", dev24 < -2.0),
        ("Combo_30_-2.5", (rsi4_14 < 30.0) | (dev24 < -2.5)),
    ]:
        for sc in ("new_only", "add_only", "entry_and_add"):
            w_d, ev = apply_short_gate_decomposed(w_prod, cond, scope=sc)
            sec2_map[f"{lbl}_{sc} ({ev})"] = w_d
    # Also test standalone on B0_V5_Raw
    sec2_map["RawV5_Combo_30_-2.5"] = apply_short_gate(
        w_raw, (rsi4_14 < 30.0) | (dev24 < -2.5), mode="entry_block"
    )[0]
    sec2_map["RawV5_RSI_35"] = apply_short_gate(w_raw, rsi4_14 < 35.0, mode="entry_block")[0]

    # Section 3A: Cross-indicator sensitivity
    sec3_ind_map: dict[str, pd.DataFrame] = {
        "RSI4h_10_lt30": apply_short_gate(w_prod, rsi4_10 < 30.0, mode="entry_block")[0],
        "RSI4h_14_lt30": apply_short_gate(w_prod, rsi4_14 < 30.0, mode="entry_block")[0],
        "RSI4h_21_lt30": apply_short_gate(w_prod, rsi4_21 < 30.0, mode="entry_block")[0],
        "RSI1h_24_lt30": apply_short_gate(w_prod, rsi1_24 < 30.0, mode="entry_block")[0],
        "RSI6h_14_lt30": apply_short_gate(w_prod, rsi6_14 < 30.0, mode="entry_block")[0],
        "MADev48_lt-2.5": apply_short_gate(w_prod, dev48 < -2.5, mode="entry_block")[0],
    }

    cand_results: dict[str, tuple[object, object]] = {}
    track_keys = [
        next(k for k in sec1_map if k.startswith("RSI4_Blk_30 ")),
        next(k for k in sec1_map if k.startswith("RSI4_Blk_35 ")),
        next(k for k in sec1_map if k.startswith("MADev_Blk_-2.5 ")),
        next(k for k in sec1_map if k.startswith("MADev_Blk_-2.0 ")),
        next(k for k in sec1_map if k.startswith("Combo_Blk_30_-2.5 ")),
    ]

    for mode_lbl in ("Taker", "Maker"):
        bt_cfg = costs[mode_lbl]
        b0 = b0_t if mode_lbl == "Taker" else b0_m
        b1 = b1_t if mode_lbl == "Taker" else b1_m

        rows1 = [b1]
        for k, w_var in sec1_map.items():
            st, res = eval_weights(
                k, ohlcv_18, w_var, bt_cfg, funding, constraints, chand_stops, ref_stats=b1
            )
            rows1.append(st)
            if k in track_keys:
                prev = cand_results.get(k, (None, None))
                cand_results[k] = (res, prev[1]) if mode_lbl == "Taker" else (prev[0], res)
        print_table(f"Section 1 (Controls, Full Plateau & LongOB) [{mode_lbl}]", rows1, b1)

        rows2 = [b0, b1]
        for k, w_var in sec2_map.items():
            st, _ = eval_weights(
                k, ohlcv_18, w_var, bt_cfg, funding, constraints, chand_stops, ref_stats=b1
            )
            rows2.append(st)
        print_table(f"Section 2 (New-Only vs Add-Only & RawV5) [{mode_lbl}]", rows2, b1)

        rows3 = [b1]
        for k, w_var in sec3_ind_map.items():
            st, _ = eval_weights(
                k, ohlcv_18, w_var, bt_cfg, funding, constraints, chand_stops, ref_stats=b1
            )
            rows3.append(st)
        print_table(f"Section 3A (Cross-Indicator Sensitivity) [{mode_lbl}]", rows3, b1)

    print("\n=== Section 3B: Per-Coin Breadth, 10-Fold OOS & 5000x 5d Block Bootstrap ===")
    for k in track_keys:
        rt, rm = cand_results[k]
        run_breadth_bootstrap_and_10fold(k, rt, res_b1_t, rm, res_b1_m)

    run_2000bar_parity_and_causal_checks(ohlcv_18, v18, funding)


if __name__ == "__main__":
    main()
