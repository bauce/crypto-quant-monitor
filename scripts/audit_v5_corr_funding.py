"""Zero-lookahead empirical A/B audit of #5 (dynamic corr/vol-targeting) & #6 (adverse funding).

Evaluates strictly causal reduce-only risk overlays on top of FuturesPro V5
(production `mkt_all_5m` baseline) across the cached 1-year 18-coin Binance
Vision + Futures dataset (`data/raw/binance_vision/` & `data/raw/futures/`),
benchmarking both vs B1_V5_Prod AND vs constant-leverage matched baselines.

All production files under `src/` remain untouched.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from audit_derivatives_alpha import (
    COINS_18,
    load_funding_and_constraints,
    load_vision_universe,
    make_cost_configs,
)

from quant.backtest.futures_engine import (
    FuturesBacktestConfig,
    FuturesBacktestResult,
    FuturesSymbolConstraints,
    run_futures_portfolio_backtest,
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


@dataclass
class EvalStats:
    name: str
    ret: float
    sharpe: float
    max_dd: float
    calmar: float
    avg_gross: float
    ret_per_gross: float
    worst_day: float
    cvar_95: float
    trades: int
    funding_pnl_pct: float
    cost_drag_pct: float
    fold_sh_wins: int
    fold_dd_wins: int
    sh_folds: list[float]
    dd_folds: list[float]


def compute_causal_pairwise_corr(rets_mat: np.ndarray, window: int = 168) -> np.ndarray:
    """Exact causal rolling mean pairwise off-diagonal correlation over trailing `window` bars."""
    n_rows, n_cols = rets_mat.shape
    out = np.full(n_rows, np.nan, dtype=float)
    r = np.where(np.isfinite(rets_mat), rets_mat, 0.0)
    # Prefix sums of x and x * x^T make exact W-bar rolling covariance O(T * N^2).
    csum_x = np.vstack([np.zeros((1, n_cols)), np.cumsum(r, axis=0)])
    outer = np.einsum("ti,tj->tij", r, r)
    csum_xx = np.concatenate([np.zeros((1, n_cols, n_cols)), np.cumsum(outer, axis=0)], axis=0)
    denom_pairs = max(1, n_cols * (n_cols - 1))

    for t in range(max(24, window), n_rows):
        lo = max(0, t - window + 1)
        cnt = float(t - lo + 1)
        sx = csum_x[t + 1] - csum_x[lo]
        sxx = csum_xx[t + 1] - csum_xx[lo]
        cov = (sxx - np.outer(sx, sx) / cnt) / max(1.0, cnt - 1.0)
        diag = np.clip(np.diag(cov), 1e-12, None)
        std = np.sqrt(diag)
        corr = cov / np.outer(std, std)
        off_diag_sum = float(np.sum(corr) - np.trace(corr))
        out[t] = max(-1.0, min(1.0, off_diag_sum / denom_pairs))
    return out


def compute_causal_ewm_cov_vol(
    weights_mat: np.ndarray,
    rets_mat: np.ndarray,
    span: int = 168,
    bars_per_day: int = 24,
) -> np.ndarray:
    """Strictly causal ex-ante portfolio daily vol sqrt(w_t^T Sigma_t w_t * bars_per_day)."""
    n_rows, n_cols = rets_mat.shape
    alpha = 2.0 / (float(span) + 1.0)
    mean_v = np.zeros(n_cols, dtype=float)
    cov_m = np.eye(n_cols, dtype=float) * 1e-5
    vol_out = np.full(n_rows, np.nan, dtype=float)
    r = np.where(np.isfinite(rets_mat), rets_mat, 0.0)

    for t in range(1, n_rows):
        diff = r[t] - mean_v
        mean_v = mean_v + alpha * diff
        cov_m = (1.0 - alpha) * cov_m + alpha * np.outer(diff, diff)
        if t >= 48:
            w_t = weights_mat[t]
            var_1h = float(w_t @ cov_m @ w_t)
            vol_out[t] = math.sqrt(max(0.0, var_1h) * float(bars_per_day))
    return vol_out


def apply_reduce_mult_series(
    w_base: pd.DataFrame,
    mult_arr: np.ndarray,
    warmup: int = 240,
    deadband: float = 0.0,
    rebalance_step: int = 1,
) -> pd.DataFrame:
    """Apply a portfolio-wide reduce-only multiplier in [0, 1] with optional deadband."""
    n_rows = len(w_base)
    m = np.ones(n_rows, dtype=float)
    cur_m = 1.0
    for t in range(max(1, warmup), n_rows):
        tgt = mult_arr[t]
        if not np.isfinite(tgt):
            tgt = 1.0
        tgt = min(1.0, max(0.0, float(tgt)))
        if rebalance_step > 1 and (t % rebalance_step) != 0 and tgt > cur_m:
            # Allow urgent cuts on step boundary or sharp drop; relax upward on cadence.
            if tgt >= cur_m - max(deadband, 0.10):
                m[t] = cur_m
                continue
        if deadband <= 0.0 or abs(tgt - cur_m) >= deadband or tgt >= 0.999 > cur_m:
            cur_m = tgt
        m[t] = cur_m
    return w_base.mul(m, axis=0)


def apply_dyn_corr_var_overlay(
    w_base: pd.DataFrame,
    rets_df: pd.DataFrame,
    *,
    window: int = 168,
    rho_anchor: float = 0.50,
    floor: float = 0.50,
    deadband: float = 0.05,
    warmup: int = 240,
) -> tuple[pd.DataFrame, np.ndarray]:
    avg_rho = compute_causal_pairwise_corr(rets_df.to_numpy(dtype=float), window=window)
    n_coins = max(2, rets_df.shape[1])
    num = 1.0 + rho_anchor * (n_coins - 1)
    den = 1.0 + np.maximum(rho_anchor, np.where(np.isfinite(avg_rho), avg_rho, rho_anchor)) * (
        n_coins - 1
    )
    raw_mult = np.clip(np.sqrt(num / np.maximum(den, 1e-6)), floor, 1.0)
    w_out = apply_reduce_mult_series(w_base, raw_mult, warmup=warmup, deadband=deadband)
    return w_out, avg_rho


def apply_dyn_corr_brake_overlay(
    w_base: pd.DataFrame,
    rets_df: pd.DataFrame,
    *,
    window: int = 168,
    rho_lo: float = 0.60,
    rho_hi: float = 0.85,
    floor: float = 0.50,
    deadband: float = 0.05,
    warmup: int = 240,
) -> pd.DataFrame:
    avg_rho = compute_causal_pairwise_corr(rets_df.to_numpy(dtype=float), window=window)
    span = max(1e-6, rho_hi - rho_lo)
    frac = np.clip((np.where(np.isfinite(avg_rho), avg_rho, 0.0) - rho_lo) / span, 0.0, 1.0)
    raw_mult = 1.0 - (1.0 - floor) * frac
    return apply_reduce_mult_series(w_base, raw_mult, warmup=warmup, deadband=deadband)


def apply_exante_vt_overlay(
    w_base: pd.DataFrame,
    rets_df: pd.DataFrame,
    *,
    target_daily_vol: float = 0.025,
    span: int = 168,
    floor: float = 0.35,
    deadband: float = 0.08,
    rebalance_step: int = 6,
    warmup: int = 240,
) -> tuple[pd.DataFrame, np.ndarray]:
    exante_vol = compute_causal_ewm_cov_vol(
        w_base.to_numpy(dtype=float), rets_df.to_numpy(dtype=float), span=span
    )
    safe_v = np.where(np.isfinite(exante_vol) & (exante_vol > 1e-6), exante_vol, target_daily_vol)
    raw_mult = np.clip(target_daily_vol / safe_v, floor, 1.0)
    w_out = apply_reduce_mult_series(
        w_base, raw_mult, warmup=warmup, deadband=deadband, rebalance_step=rebalance_step
    )
    return w_out, exante_vol


def apply_realized_vt_overlay(
    w_base: pd.DataFrame,
    rets_df: pd.DataFrame,
    *,
    target_daily_vol: float = 0.025,
    span: int = 168,
    floor: float = 0.35,
    deadband: float = 0.08,
    rebalance_step: int = 6,
    warmup: int = 240,
) -> pd.DataFrame:
    port_r = (w_base.shift(1).fillna(0.0) * rets_df.fillna(0.0)).sum(axis=1)
    realized_vol = (
        port_r.ewm(span=span, min_periods=48, adjust=False).std().to_numpy(dtype=float)
        * math.sqrt(24.0)
    )
    safe_v = np.where(
        np.isfinite(realized_vol) & (realized_vol > 1e-6), realized_vol, target_daily_vol
    )
    raw_mult = np.clip(target_daily_vol / safe_v, floor, 1.0)
    return apply_reduce_mult_series(
        w_base, raw_mult, warmup=warmup, deadband=deadband, rebalance_step=rebalance_step
    )


def apply_adverse_funding_entry_gate(
    w_base: pd.DataFrame,
    fund_aligned: dict[str, pd.Series],
    *,
    thr_bps: float = 2.0,
    mode: str = "block",  # "block" | "halve"
    smooth_hours: int = 0,
    warmup: int = 200,
) -> tuple[pd.DataFrame, int]:
    """Gate/halve NEW entries or weight INCREASES when causal adverse funding > thr_bps."""
    thr = thr_bps / 10_000.0
    w_out = w_base.copy()
    gated_events = 0
    for col in w_base.columns:
        f_ser = fund_aligned.get(col)
        if f_ser is None:
            continue
        if smooth_hours > 1:
            f_ser = f_ser.rolling(smooth_hours, min_periods=1).mean()
        f_arr = f_ser.reindex(w_base.index).fillna(0.0).to_numpy(dtype=float)
        w_arr = w_base[col].to_numpy(dtype=float)
        out_col = w_arr.copy()
        prev_w = float(w_arr[max(0, warmup - 1)]) if warmup > 0 else 0.0

        for t in range(max(1, warmup), len(w_arr)):
            tgt = float(w_arr[t])
            if abs(tgt) <= 1e-12:
                out_col[t] = 0.0
                prev_w = 0.0
                continue
            sgn = 1.0 if tgt > 0.0 else -1.0
            adverse = sgn * float(f_arr[t])
            is_flip = (prev_w * tgt) < -1e-12
            is_entry_or_add = abs(prev_w) <= 1e-12 or is_flip or abs(tgt) > abs(prev_w) + 1e-6
            if adverse > thr and is_entry_or_add:
                gated_events += 1
                if mode == "block":
                    new_w = 0.0 if (abs(prev_w) <= 1e-12 or is_flip) else prev_w
                else:
                    if abs(prev_w) <= 1e-12 or is_flip:
                        new_w = 0.5 * tgt
                    else:
                        new_w = min(abs(tgt), max(abs(prev_w), 0.5 * abs(tgt))) * sgn
                out_col[t] = new_w
            else:
                out_col[t] = tgt
            prev_w = float(out_col[t])
        w_out[col] = out_col
    return w_out, gated_events


def apply_adverse_funding_carry_cut(
    w_base: pd.DataFrame,
    fund_aligned: dict[str, pd.Series],
    *,
    thr_bps: float = 2.0,
    cut_mult: float = 0.50,
    smooth_hours: int = 24,
    warmup: int = 200,
) -> tuple[pd.DataFrame, float]:
    """Reduce-only throttle when smoothed causal adverse funding exceeds `thr_bps`."""
    thr = thr_bps / 10_000.0
    w_out = w_base.copy()
    cut_bars = 0
    act_bars = 0
    for col in w_base.columns:
        f_ser = fund_aligned.get(col)
        if f_ser is None:
            continue
        if smooth_hours > 1:
            f_ser = f_ser.rolling(smooth_hours, min_periods=1).mean()
        f_arr = f_ser.reindex(w_base.index).fillna(0.0).to_numpy(dtype=float)
        w_arr = w_base[col].to_numpy(dtype=float)
        adverse = np.sign(w_arr) * f_arr
        mask = (adverse > thr) & (np.abs(w_arr) > 1e-6)
        mask[:warmup] = False
        cut_bars += int(np.sum(mask))
        act_bars += int(np.sum(np.abs(w_arr[warmup:]) > 1e-6))
        w_out[col] = np.where(mask, w_arr * cut_mult, w_arr)
    pct_cut = 100.0 * cut_bars / max(1, act_bars)
    return w_out, pct_cut


def _fold_metrics(eq: pd.Series, n_folds: int = 5) -> tuple[list[float], list[float]]:
    n = len(eq)
    edges = np.linspace(0, n, n_folds + 1, dtype=int)
    shs: list[float] = []
    dds: list[float] = []
    for k in range(n_folds):
        sub = eq.iloc[edges[k] : edges[k + 1]]
        r = sub.pct_change().dropna()
        if len(r) < 48 or float(r.std()) <= 1e-12:
            shs.append(0.0)
            dds.append(0.0)
            continue
        sh = float((r.mean() / r.std()) * math.sqrt(8760.0))
        pk = sub.cummax()
        dd = float(((pk - sub) / pk.replace(0.0, np.nan)).max())
        shs.append(sh)
        dds.append(dd)
    return shs, dds


def eval_weights(
    name: str,
    ohlcv_18: dict[str, pd.DataFrame],
    weights: pd.DataFrame,
    bt_cfg: FuturesBacktestConfig,
    funding: dict[str, pd.Series],
    constraints: dict[str, FuturesSymbolConstraints],
    chand_stops: dict[str, pd.DataFrame],
    ref_stats: EvalStats | None = None,
) -> tuple[EvalStats, FuturesBacktestResult]:
    res = run_futures_portfolio_backtest(
        ohlcv_18,
        weights,
        bt_cfg,
        funding_map=funding,
        stop_levels=chand_stops,
        constraints=constraints,
    )
    m = res.metrics
    eq = res.equity_curve
    daily_ret = eq.resample("1D").last().pct_change().dropna()
    worst_day = float(daily_ret.min()) if not daily_ret.empty else 0.0
    k_tail = max(1, int(math.ceil(0.05 * len(daily_ret)))) if not daily_ret.empty else 1
    cvar95 = float(daily_ret.nsmallest(k_tail).mean()) if not daily_ret.empty else 0.0
    avg_gross = float(weights.iloc[504:].abs().sum(axis=1).mean())
    tot_ret = float(m.total_return)
    ret_per_g = tot_ret / max(1e-6, avg_gross)
    fund_pct = 100.0 * float(m.total_funding_pnl)
    cost_pct = 100.0 * float(m.total_cost_drag)
    sh_folds, dd_folds = _fold_metrics(eq.iloc[504:])
    sh_wins = 0
    dd_wins = 0
    if ref_stats is not None:
        sh_wins = sum(
            1 for a, b in zip(sh_folds, ref_stats.sh_folds, strict=True) if a > b + 1e-4
        )
        dd_wins = sum(
            1 for a, b in zip(dd_folds, ref_stats.dd_folds, strict=True) if a < b - 1e-4
        )
    st = EvalStats(
        name=name,
        ret=tot_ret * 100.0,
        sharpe=float(m.sharpe_ratio),
        max_dd=float(m.max_drawdown) * 100.0,
        calmar=float(m.calmar_ratio),
        avg_gross=avg_gross,
        ret_per_gross=ret_per_g * 100.0,
        worst_day=worst_day * 100.0,
        cvar_95=cvar95 * 100.0,
        trades=len(res.trades),
        funding_pnl_pct=fund_pct,
        cost_drag_pct=cost_pct,
        fold_sh_wins=sh_wins,
        fold_dd_wins=dd_wins,
        sh_folds=sh_folds,
        dd_folds=dd_folds,
    )
    return st, res


def print_table(title: str, rows: list[EvalStats], ref: EvalStats) -> None:
    print(f"\n=== {title} ===")
    print(
        f"{'Variant':<26} | {'Ret%':>7} {'dRet':>7} | {'Sh':>5} {'dSh':>6} | "
        f"{'MaxDD':>6} {'dDD':>6} | {'Cal':>5} | {'Gross':>5} {'R/Grs':>6} | "
        f"{'WDay%':>6} {'CVaR%':>6} | {'Fund%':>6} {'Trd':>4} | {'OOS':>7}"
    )
    print("-" * 135)
    for r in rows:
        d_ret = r.ret - ref.ret
        d_sh = r.sharpe - ref.sharpe
        d_dd = r.max_dd - ref.max_dd
        oos = "ref" if r.name == ref.name else f"{r.fold_sh_wins}/5s {r.fold_dd_wins}/5d"
        print(
            f"{r.name:<26} | {r.ret:>+6.2f}% {d_ret:>+6.2f}% | {r.sharpe:>5.2f} {d_sh:>+6.2f} | "
            f"{r.max_dd:>5.2f}% {d_dd:>+5.2f}% | {r.calmar:>5.2f} | "
            f"{r.avg_gross:>5.2f} {r.ret_per_gross:>+5.1f}% | "
            f"{r.worst_day:>+5.2f}% {r.cvar_95:>+5.2f}% | "
            f"{r.funding_pnl_pct:>+5.2f}% {r.trades:>4d} | {oos:>7}"
        )


def run_diagnostics(
    ohlcv: dict[str, pd.DataFrame],
    w_prod: pd.DataFrame,
    rets_df: pd.DataFrame,
    fund_aligned: dict[str, pd.Series],
    res_taker: FuturesBacktestResult,
    res_maker: FuturesBacktestResult,
) -> None:
    print("\n=== Section 1: Diagnostics on B1_V5_Prod (V5 + mkt_all_5m) ===")
    avg_rho = compute_causal_pairwise_corr(rets_df.to_numpy(dtype=float), window=168)[504:]
    rho_clean = avg_rho[np.isfinite(avg_rho)]
    ex_vol = compute_causal_ewm_cov_vol(
        w_prod.to_numpy(dtype=float), rets_df.to_numpy(dtype=float), span=168
    )[504:]
    vol_clean = ex_vol[np.isfinite(ex_vol)]
    print(
        "  Rolling 168h Pairwise Corr avg_rho: "
        f"p25={np.quantile(rho_clean, 0.25):.3f}, p50={np.quantile(rho_clean, 0.50):.3f}, "
        f"p75={np.quantile(rho_clean, 0.75):.3f}, p90={np.quantile(rho_clean, 0.90):.3f}, "
        f"p95={np.quantile(rho_clean, 0.95):.3f}, max={np.max(rho_clean):.3f}"
    )
    print(
        "  Ex-Ante Portfolio Daily Vol (168h EWM cov): "
        f"p25={np.quantile(vol_clean, 0.25):.3%}, p50={np.quantile(vol_clean, 0.50):.3%}, "
        f"p75={np.quantile(vol_clean, 0.75):.3%}, p90={np.quantile(vol_clean, 0.90):.3%}, "
        f"max={np.max(vol_clean):.3%}"
    )
    print(
        f"  Realized 1y Funding PnL (cum frac sum): "
        f"Taker {res_taker.metrics.total_funding_pnl:+.2%} | "
        f"Maker {res_maker.metrics.total_funding_pnl:+.2%}"
    )

    idx = w_prod.index[504:]
    w_sub = w_prod.loc[idx].to_numpy(dtype=float)
    f_mat = np.column_stack(
        [fund_aligned[c].reindex(idx).fillna(0.0).to_numpy(dtype=float) for c in w_prod.columns]
    )
    c_mat = np.column_stack(
        [ohlcv[c]["close"].reindex(idx).to_numpy(dtype=float) for c in w_prod.columns]
    )
    act = np.abs(w_sub) > 1e-6
    adverse_bps = (np.sign(w_sub) * f_mat * 10_000.0)[act]
    print(
        f"  Active leg-bars={int(act.sum())}: mean adverse={np.mean(adverse_bps):+.3f} bps/8h | "
        f">1.0bps={np.mean(adverse_bps > 1.0):.2%} | >1.5bps={np.mean(adverse_bps > 1.5):.2%} | "
        f">2.0bps={np.mean(adverse_bps > 2.0):.2%} | >3.0bps={np.mean(adverse_bps > 3.0):.2%} | "
        f">5.0bps={np.mean(adverse_bps > 5.0):.2%}"
    )

    # Conditional non-overlapping 24h & 72h directional returns by adverse funding bucket
    for h in (24, 72):
        fwd = np.full_like(c_mat, np.nan)
        fwd[:-h, :] = c_mat[h:, :] / np.maximum(c_mat[:-h, :], 1e-12) - 1.0
        rows = np.arange(0, len(idx) - h, h)
        m_act = act[rows]
        adv_s = (np.sign(w_sub[rows]) * f_mat[rows] * 10_000.0)[m_act]
        ret_s = (np.sign(w_sub[rows]) * fwd[rows])[m_act]
        print(f"  Conditional +{h}h DirRet by Adverse Funding (bps/8h):")
        for lbl, lo, hi in [
            ("Favorable (<-0.5)", -99.0, -0.5),
            ("Normal [-0.5, +1.5]", -0.5, 1.5),
            ("High (+1.5, +3.0]", 1.5, 3.0),
            ("Extreme (>+3.0)", 3.0, 99.0),
        ]:
            mask = (adv_s >= lo) & (adv_s <= hi) if lbl.startswith("Normal") else (
                (adv_s > lo) & (adv_s <= hi)
            )
            sub_r = ret_s[mask]
            n_obs = len(sub_r)
            if n_obs >= 5:
                print(
                    f"    {lbl:<22} | N={n_obs:>4d} | Mean={np.mean(sub_r):>+7.3%} | "
                    f"Win={np.mean(sub_r > 0):>5.1%}"
                )
            else:
                print(f"    {lbl:<22} | N={n_obs:>4d} | (too few obs)")


def run_causal_audit(
    ohlcv_18: dict[str, pd.DataFrame],
    funding: dict[str, pd.Series],
    cs_5m: dict[str, pd.Series],
) -> None:
    print("\n=== Section 4: Zero-Lookahead & Extension-Invariance Audit ===")
    cfg_prod = FuturesProConfig(crowding_scope="mkt_all_5m")

    def _strat_corr_vt(ohlcv_sub: dict[str, pd.DataFrame]) -> pd.DataFrame:
        w = generate_futures_pro_weights(ohlcv_sub, cfg_prod, crowding_scores=cs_5m)
        c_sub = pd.DataFrame({k: v["close"] for k, v in ohlcv_sub.items()}).sort_index().ffill()
        rets_sub = c_sub.pct_change()
        w_vt, _ = apply_exante_vt_overlay(w, rets_sub, target_daily_vol=0.025, span=168, floor=0.35)
        return w_vt

    def _strat_fund_gate(ohlcv_sub: dict[str, pd.DataFrame]) -> pd.DataFrame:
        w = generate_futures_pro_weights(ohlcv_sub, cfg_prod, crowding_scores=cs_5m)
        f_sub = align_causal_funding(funding, list(w.columns), w.index)
        w_fg, _ = apply_adverse_funding_entry_gate(w, f_sub, thr_bps=1.5, mode="halve")
        return w_fg

    for lbl, fn in [
        ("ExAnte_VT_25", _strat_corr_vt),
        ("FundGate_1.5_Halve", _strat_fund_gate),
    ]:
        verify_zero_lookahead(fn, ohlcv_18)
        verify_extension_invariance(fn, ohlcv_18)
        print(f"  PASS zero_lookahead & extension_invariance (<1e-12): {lbl}")


def main() -> None:
    v18 = load_vision_universe("1h", COINS_18)
    funding, constraints = load_funding_and_constraints(COINS_18)
    ohlcv_18 = {c: df[["open", "high", "low", "close", "volume"]].copy() for c, df in v18.items()}
    idx = ohlcv_18["BTC"].index
    closes_df = pd.DataFrame({c: ohlcv_18[c]["close"] for c in COINS_18}).sort_index().ffill()
    rets_df = closes_df.pct_change()

    cfg_raw = FuturesProConfig(crowding_scope="off")
    cfg_prod = FuturesProConfig(crowding_scope="mkt_all_5m")
    cs_5m = compute_crowding_scores(v18, idx, funding)
    fund_aligned = align_causal_funding(funding, COINS_18, idx)
    _, chand_stops = _chandelier_direction_with_stops(ohlcv_18, cfg_prod)

    w_raw = generate_futures_pro_weights(ohlcv_18, cfg_raw)
    w_prod = generate_futures_pro_weights(ohlcv_18, cfg_prod, crowding_scores=cs_5m)
    costs = make_cost_configs(24)

    # Precompute baselines (Taker & Maker)
    b1_t, res_t = eval_weights(
        "B1_V5_Prod", ohlcv_18, w_prod, costs["Taker"], funding, constraints, chand_stops
    )
    b1_m, res_m = eval_weights(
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

    run_diagnostics(ohlcv_18, w_prod, rets_df, fund_aligned, res_t, res_m)

    # Build Section 2 (#5) weight matrices
    sec5_map: dict[str, pd.DataFrame] = {}
    for w_win, anchor in [(168, 0.45), (168, 0.50), (168, 0.55), (336, 0.50)]:
        sec5_map[f"CorrVar_w{w_win}_a{int(anchor*100)}"] = apply_dyn_corr_var_overlay(
            w_prod, rets_df, window=w_win, rho_anchor=anchor, floor=0.50
        )[0]
    for lo, hi, fl in [(0.55, 0.80, 0.50), (0.60, 0.85, 0.50), (0.65, 0.85, 0.60)]:
        sec5_map[f"CorrBrk_{int(lo*100)}_{int(hi*100)}_f{int(fl*100)}"] = (
            apply_dyn_corr_brake_overlay(
                w_prod, rets_df, window=168, rho_lo=lo, rho_hi=hi, floor=fl
            )
        )
    for tv in [0.015, 0.020, 0.025, 0.030, 0.035, 0.040]:
        sec5_map[f"ExAnteVT_{int(tv*1000)}bps_s168"] = apply_exante_vt_overlay(
            w_prod, rets_df, target_daily_vol=tv, span=168, floor=0.35
        )[0]
    sec5_map["ExAnteVT_25bps_s72"] = apply_exante_vt_overlay(
        w_prod, rets_df, target_daily_vol=0.025, span=72, floor=0.35
    )[0]
    sec5_map["ExAnteVT_25bps_s336"] = apply_exante_vt_overlay(
        w_prod, rets_df, target_daily_vol=0.025, span=336, floor=0.35
    )[0]
    for tv in [0.020, 0.025, 0.030, 0.035]:
        sec5_map[f"RealizedVT_{int(tv*1000)}bps"] = apply_realized_vt_overlay(
            w_prod, rets_df, target_daily_vol=tv, span=168, floor=0.35
        )
    # Matched constant-leverage controls to separate timing Alpha from static deleveraging
    for sc in [0.60, 0.70, 0.80]:
        sec5_map[f"ConstScale_{int(sc*100)}pct"] = w_prod * sc

    # Build Section 3 (#6) weight matrices
    sec6_map: dict[str, pd.DataFrame] = {}
    for thr in [1.0, 1.5, 2.0, 3.0, 4.0]:
        w_b, ev_b = apply_adverse_funding_entry_gate(
            w_prod, fund_aligned, thr_bps=thr, mode="block"
        )
        w_h, ev_h = apply_adverse_funding_entry_gate(
            w_prod, fund_aligned, thr_bps=thr, mode="halve"
        )
        sec6_map[f"GateBlk_raw_{thr:.1f} ({ev_b}ev)"] = w_b
        sec6_map[f"GateHlv_raw_{thr:.1f} ({ev_h}ev)"] = w_h
    for thr in [1.5, 2.0, 3.0]:
        w_s, ev_s = apply_adverse_funding_entry_gate(
            w_prod, fund_aligned, thr_bps=thr, mode="halve", smooth_hours=24
        )
        sec6_map[f"GateHlv_24h_{thr:.1f} ({ev_s}ev)"] = w_s
    for thr in [1.5, 2.0, 3.0]:
        w_c, pct_c = apply_adverse_funding_carry_cut(
            w_prod, fund_aligned, thr_bps=thr, cut_mult=0.50, smooth_hours=24
        )
        sec6_map[f"CarryCut_24h_{thr:.1f} ({pct_c:.1f}%)"] = w_c

    for mode_lbl in ("Taker", "Maker"):
        bt_cfg = costs[mode_lbl]
        b0 = b0_t if mode_lbl == "Taker" else b0_m
        b1 = b1_t if mode_lbl == "Taker" else b1_m

        rows5 = [b0, b1]
        for k, w_var in sec5_map.items():
            st, _ = eval_weights(
                k, ohlcv_18, w_var, bt_cfg, funding, constraints, chand_stops, ref_stats=b1
            )
            rows5.append(st)
        print_table(f"Section 2 (#5 Dyn Corr / Vol-Targeting) [{mode_lbl}]", rows5, b1)

        rows6 = [b0, b1]
        for k, w_var in sec6_map.items():
            st, _ = eval_weights(
                k, ohlcv_18, w_var, bt_cfg, funding, constraints, chand_stops, ref_stats=b1
            )
            rows6.append(st)
        print_table(f"Section 3 (#6 Adverse Funding Gate / Carry) [{mode_lbl}]", rows6, b1)

    run_causal_audit(ohlcv_18, funding, cs_5m)


if __name__ == "__main__":
    main()
