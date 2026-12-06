"""Zero-lookahead A/B audit of open-source market-neutral perpetual futures alphas.

Evaluates on the cached 1-year 18-coin Binance Vision + Futures dataset
(`data/raw/binance_vision/` & `data/raw/futures/`), keeping `src/` untouched:
  #1 Cross-Sectional Funding Carry (`CS_Carry`: funding + perp premium, K=4 / rank)
  #2 Beta-Neutral Residual Short-Term Reversal (`CS_ResidRev`) + Momentum crossover
  #3 Portfolio blend with current production `B1_V5_Prod` (mkt_all_5m + 4h RSI<35)
     benchmarked against both `B1_V5_Prod` and `ConstScale_75pct`.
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
class MNStats:
    name: str
    ret: float
    sharpe: float
    max_dd: float
    calmar: float
    avg_gross: float
    turnover: float
    fund_pct: float
    cost_pct: float
    price_pct: float
    worst_day: float
    corr_v5: float
    pos_folds: int
    sh_wins_v5: int
    dd_wins_v5: int
    sh_folds: list[float]
    dd_folds: list[float]


def _neutralize_vec(
    raw: np.ndarray,
    betas: np.ndarray | None = None,
    gross_target: float = 1.0,
    max_single: float = 0.20,
) -> np.ndarray:
    """Project `raw` to dollar-neutral (and optional beta-neutral) capped weights."""
    w = np.where(np.isfinite(raw), raw, 0.0).astype(float)
    w = w - np.mean(w)
    if float(np.abs(w).sum()) <= 1e-12:
        return np.zeros_like(w)

    b_c: np.ndarray | None = None
    if betas is not None:
        b_clean = np.where(np.isfinite(betas), betas, 1.0).astype(float)
        b_c = b_clean - np.mean(b_clean)
        if float(np.dot(b_c, b_c)) <= 1e-10:
            b_c = None

    for _ in range(4):
        w = w - np.mean(w)
        if b_c is not None:
            w = w - (float(np.dot(w, b_c)) / float(np.dot(b_c, b_c))) * b_c
        abs_sum = float(np.abs(w).sum())
        if abs_sum <= 1e-12:
            return np.zeros_like(w)
        w = w * (gross_target / abs_sum)
        w = np.clip(w, -max_single, max_single)

    w = w - np.mean(w)
    abs_sum = float(np.abs(w).sum())
    if abs_sum <= 1e-12:
        return np.zeros_like(w)
    return w * (gross_target / abs_sum)


def build_cs_weights(
    signal_df: pd.DataFrame,
    *,
    mode: str = "rank",  # "rank" | "zscore" | "top_k"
    k_legs: int = 4,
    vol_df: pd.DataFrame | None = None,
    beta_df: pd.DataFrame | None = None,
    gross_target: float = 1.0,
    max_single: float = 0.20,
    rebal_every: int = 24,
    buffer: float = 0.0,
    warmup: int = 240,
) -> pd.DataFrame:
    """Convert raw cross-sectional score matrix into causal market-neutral weights."""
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
        if int(epoch_hours[t]) % rebal_every != 0 and t != max(1, warmup):
            out[t] = cur
            continue

        row = raw_mat[t]
        valid = np.isfinite(row)
        if int(np.sum(valid)) < 6:
            out[t] = cur
            continue

        vals = np.where(valid, row, np.nanmedian(row[valid]))
        if mode == "rank":
            ranks = pd.Series(vals).rank(pct=True).to_numpy(dtype=float) - 0.5
            raw_w = ranks
        elif mode == "zscore":
            sd = float(np.std(vals))
            raw_w = (vals - np.mean(vals)) / sd if sd > 1e-12 else np.zeros(n_cols)
            raw_w = np.clip(raw_w, -2.5, 2.5)
        elif mode == "top_k":
            order = np.argsort(vals)
            raw_w = np.zeros(n_cols, dtype=float)
            raw_w[order[-k_legs:]] = 1.0
            raw_w[order[:k_legs]] = -1.0
        else:
            raise ValueError(f"Unknown mode: {mode}")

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


def compute_causal_beta_and_residuals(
    rets_df: pd.DataFrame,
    *,
    beta_win: int = 168,
    mkt_mode: str = "ew18",  # "ew18" | "btc"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strictly causal rolling beta vs market and residual hourly returns."""
    mkt = (
        rets_df["BTC"]
        if (mkt_mode == "btc" and "BTC" in rets_df.columns)
        else rets_df.mean(axis=1)
    )
    r_m = mkt.fillna(0.0)
    var_m = r_m.rolling(beta_win, min_periods=max(24, beta_win // 2)).var().clip(lower=1e-12)
    betas = pd.DataFrame(1.0, index=rets_df.index, columns=rets_df.columns, dtype=float)
    resid = pd.DataFrame(0.0, index=rets_df.index, columns=rets_df.columns, dtype=float)
    for col in rets_df.columns:
        r_i = rets_df[col].fillna(0.0)
        cov_im = r_i.rolling(beta_win, min_periods=max(24, beta_win // 2)).cov(r_m)
        beta_i = (cov_im / var_m).clip(0.1, 3.0).fillna(1.0)
        betas[col] = beta_i
        resid[col] = r_i - beta_i * r_m
    return betas, resid


def _fold_metrics(eq: pd.Series, n_folds: int = 5) -> tuple[list[float], list[float]]:
    sub_all = eq.iloc[504:]
    edges = np.linspace(0, len(sub_all), n_folds + 1, dtype=int)
    shs: list[float] = []
    dds: list[float] = []
    for k in range(n_folds):
        sub = sub_all.iloc[edges[k] : edges[k + 1]]
        r = sub.pct_change().dropna()
        if len(r) < 48 or float(r.std()) <= 1e-12:
            shs.append(0.0)
            dds.append(0.0)
            continue
        shs.append(float((r.mean() / r.std()) * math.sqrt(8760.0)))
        dds.append(float(((sub.cummax() - sub) / sub.cummax().replace(0.0, np.nan)).max()))
    return shs, dds


def eval_mn(
    name: str,
    ohlcv_18: dict[str, pd.DataFrame],
    weights: pd.DataFrame,
    bt_cfg: FuturesBacktestConfig,
    funding: dict[str, pd.Series],
    constraints: dict[str, FuturesSymbolConstraints],
    *,
    stop_levels: dict[str, pd.DataFrame] | None = None,
    v5_daily_ret: pd.Series | None = None,
    v5_ref: MNStats | None = None,
) -> tuple[MNStats, FuturesBacktestResult]:
    res = run_futures_portfolio_backtest(
        ohlcv_18,
        weights,
        bt_cfg,
        funding_map=funding,
        stop_levels=stop_levels,
        constraints=constraints,
    )
    m = res.metrics
    eq = res.equity_curve
    d_ret = eq.iloc[504:].resample("1D").last().pct_change().dropna()
    worst_day = float(d_ret.min()) if not d_ret.empty else 0.0
    corr_v5 = (
        float(d_ret.corr(v5_daily_ret.reindex(d_ret.index).dropna()))
        if v5_daily_ret is not None and len(d_ret) > 30
        else 1.0
    )
    if not math.isfinite(corr_v5):
        corr_v5 = 0.0
    sh_folds, dd_folds = _fold_metrics(eq)
    pos_folds = sum(1 for x in sh_folds if x > 0.0)
    sh_wins = (
        sum(1 for a, b in zip(sh_folds, v5_ref.sh_folds, strict=True) if a > b + 1e-4)
        if v5_ref is not None
        else 0
    )
    dd_wins = (
        sum(1 for a, b in zip(dd_folds, v5_ref.dd_folds, strict=True) if a < b - 1e-4)
        if v5_ref is not None
        else 0
    )
    tot_ret = float(m.total_return) * 100.0
    fund_p = float(m.total_funding_pnl) * 100.0
    cost_p = float(m.total_cost_drag) * 100.0
    price_p = tot_ret - fund_p + cost_p
    st = MNStats(
        name=name,
        ret=tot_ret,
        sharpe=float(m.sharpe_ratio),
        max_dd=float(m.max_drawdown) * 100.0,
        calmar=float(m.calmar_ratio),
        avg_gross=float(weights.iloc[504:].abs().sum(axis=1).mean()),
        turnover=float(m.total_turnover),
        fund_pct=fund_p,
        cost_pct=cost_p,
        price_pct=price_p,
        worst_day=worst_day * 100.0,
        corr_v5=corr_v5,
        pos_folds=pos_folds,
        sh_wins_v5=sh_wins,
        dd_wins_v5=dd_wins,
        sh_folds=sh_folds,
        dd_folds=dd_folds,
    )
    return st, res


def print_mn_table(title: str, rows: list[MNStats], *, compare_v5: bool = False) -> None:
    print(f"\n=== {title} ===")
    extra = "WinsV5" if compare_v5 else "PosF"
    print(
        f"{'Variant':<28} | {'Ret%':>7} | {'Sh':>5} | {'MaxDD':>6} | {'Cal':>5} | "
        f"{'Grs':>4} {'TO':>6} | {'Price%':>7} {'Fund%':>6} {'Cost%':>6} | "
        f"{'WDay%':>6} {'CorV5':>5} | {extra:>7}"
    )
    print("-" * 124)
    for r in rows:
        tail = (
            f"{r.sh_wins_v5}/5s{r.dd_wins_v5}/5d" if compare_v5 else f"{r.pos_folds}/5 pos"
        )
        print(
            f"{r.name:<28} | {r.ret:>+6.2f}% | {r.sharpe:>5.2f} | "
            f"{r.max_dd:>5.2f}% | {r.calmar:>5.2f} | "
            f"{r.avg_gross:>4.2f} {r.turnover:>6.1f} | "
            f"{r.price_pct:>+6.1f}% {r.fund_pct:>+5.1f}% {r.cost_pct:>5.1f}% | "
            f"{r.worst_day:>+5.2f}% {r.corr_v5:>+5.2f} | {tail:>7}"
        )


def run_causal_audit(
    ohlcv_18: dict[str, pd.DataFrame],
    v18: dict[str, pd.DataFrame],
    funding: dict[str, pd.Series],
) -> None:
    print("\n=== Section 4: Zero-Lookahead & Extension-Invariance Audit ===")
    idx_full = ohlcv_18["BTC"].index

    def _resid_rev_fn(ohlcv_sub: dict[str, pd.DataFrame]) -> pd.DataFrame:
        c_df = pd.DataFrame({c: ohlcv_sub[c]["close"] for c in COINS_18}).sort_index().ffill()
        r_df = c_df.pct_change()
        vol_df = r_df.ewm(span=48, min_periods=24, adjust=False).std() * math.sqrt(24.0)
        betas, resid = compute_causal_beta_and_residuals(r_df, beta_win=168, mkt_mode="ew18")
        sig = -(resid.rolling(24, min_periods=24).sum() / (vol_df.clip(lower=1e-4)))
        return build_cs_weights(
            sig,
            mode="rank",
            vol_df=vol_df,
            beta_df=betas,
            gross_target=1.0,
            rebal_every=24,
            buffer=0.03,
        )

    verify_zero_lookahead(_resid_rev_fn, ohlcv_18)
    verify_extension_invariance(_resid_rev_fn, ohlcv_18)
    print("  PASS zero_lookahead & extension_invariance (<1e-12): CS_ResidRev_24h")

    # Also verify CS_Carry invariance under future funding mutation
    f_full = align_causal_funding(funding, COINS_18, idx_full)
    fund_df = pd.DataFrame({c: f_full[c].rolling(72, min_periods=8).mean() for c in COINS_18})
    c_df = pd.DataFrame({c: ohlcv_18[c]["close"] for c in COINS_18}).sort_index().ffill()
    vol_df = c_df.pct_change().ewm(span=48, min_periods=24, adjust=False).std() * math.sqrt(24.0)
    w_carry_full = build_cs_weights(-fund_df, mode="top_k", k_legs=4, vol_df=vol_df, rebal_every=24)

    cutoff = 4000
    cut_ts = idx_full[cutoff]
    f_mut = {c: s.where(s.index <= cut_ts, -s * 5.0) for c, s in funding.items()}
    f_al_mut = align_causal_funding(f_mut, COINS_18, idx_full)
    fund_df_m = pd.DataFrame({c: f_al_mut[c].rolling(72, min_periods=8).mean() for c in COINS_18})
    w_carry_mut = build_cs_weights(
        -fund_df_m, mode="top_k", k_legs=4, vol_df=vol_df, rebal_every=24
    )
    pd.testing.assert_frame_equal(
        w_carry_full.iloc[: cutoff + 1], w_carry_mut.iloc[: cutoff + 1], rtol=1e-10, atol=1e-12
    )
    print("  PASS future-funding mutation invariance (<1e-12): CS_Carry_K4_72h")


def main() -> None:
    v18 = load_vision_universe("1h", COINS_18)
    funding, constraints = load_funding_and_constraints(COINS_18)
    ohlcv_18 = {c: df[["open", "high", "low", "close", "volume"]].copy() for c, df in v18.items()}
    idx = ohlcv_18["BTC"].index
    closes_df = pd.DataFrame({c: ohlcv_18[c]["close"] for c in COINS_18}).sort_index().ffill()
    rets_df = closes_df.pct_change()
    daily_vol = (
        rets_df.ewm(span=48, min_periods=24, adjust=False).std() * math.sqrt(24.0)
    ).clip(lower=1e-4)

    cfg_prod = FuturesProConfig()  # production default: mkt_all_5m + 4h RSI<35
    cs_5m = compute_crowding_scores(v18, idx, funding)
    _, chand_stops = _chandelier_direction_with_stops(ohlcv_18, cfg_prod)
    w_v5 = generate_futures_pro_weights(ohlcv_18, cfg_prod, crowding_scores=cs_5m)
    costs = make_cost_configs(24)

    b1_t, res_v5_t = eval_mn(
        "B1_V5_Prod", ohlcv_18, w_v5, costs["Taker"], funding, constraints, stop_levels=chand_stops
    )
    b1_m, res_v5_m = eval_mn(
        "B1_V5_Prod", ohlcv_18, w_v5, costs["Maker"], funding, constraints, stop_levels=chand_stops
    )
    v5_dret_t = res_v5_t.equity_curve.iloc[504:].resample("1D").last().pct_change().dropna()
    v5_dret_m = res_v5_m.equity_curve.iloc[504:].resample("1D").last().pct_change().dropna()
    b1_t.corr_v5 = 1.0
    b1_m.corr_v5 = 1.0

    # Common causal ingredients
    fund_al = align_causal_funding(funding, COINS_18, idx)
    fund_mat = pd.DataFrame({c: fund_al[c].reindex(idx).fillna(0.0) for c in COINS_18}, index=idx)
    prem_mat = pd.DataFrame(
        {c: v18[c]["premium_close"].reindex(idx).ffill().fillna(0.0) for c in COINS_18},
        index=idx,
    )
    betas_ew18, resid_ew18 = compute_causal_beta_and_residuals(
        rets_df, beta_win=168, mkt_mode="ew18"
    )
    betas_btc, resid_btc = compute_causal_beta_and_residuals(rets_df, beta_win=168, mkt_mode="btc")

    # ---- Section 1: #1 Cross-Sectional Funding Carry -----------------------
    sec1_map: dict[str, pd.DataFrame] = {}
    for sm in (8, 24, 72, 168):
        f_sm = fund_mat.rolling(sm, min_periods=1).mean()
        for rebal in (24, 72):
            if sm == 8 and rebal == 72:
                continue
            sec1_map[f"Carry_K4_f{sm}h_r{rebal}h"] = build_cs_weights(
                -f_sm, mode="top_k", k_legs=4, vol_df=daily_vol, rebal_every=rebal, buffer=0.02
            )
    sec1_map["Carry_K4_f72h_r24_BN"] = build_cs_weights(
        -fund_mat.rolling(72, min_periods=1).mean(),
        mode="top_k",
        k_legs=4,
        vol_df=daily_vol,
        beta_df=betas_ew18,
        rebal_every=24,
        buffer=0.02,
    )
    sec1_map["Carry_Rank_f72h_r24_BN"] = build_cs_weights(
        -fund_mat.rolling(72, min_periods=1).mean(),
        mode="rank",
        vol_df=daily_vol,
        beta_df=betas_ew18,
        rebal_every=24,
        buffer=0.02,
    )
    sec1_map["Carry_Rank_f168h_r48_BN"] = build_cs_weights(
        -fund_mat.rolling(168, min_periods=1).mean(),
        mode="rank",
        vol_df=daily_vol,
        beta_df=betas_ew18,
        rebal_every=48,
        buffer=0.02,
    )
    sec1_map["Carry_EqWt_f72h_r24"] = build_cs_weights(
        -fund_mat.rolling(72, min_periods=1).mean(),
        mode="top_k",
        k_legs=4,
        vol_df=None,
        rebal_every=24,
        buffer=0.02,
    )
    # Perp basis/premium & Funding+Prem blend
    sec1_map["PremCarry_K4_24h_r24"] = build_cs_weights(
        -prem_mat.rolling(24, min_periods=1).mean(),
        mode="top_k",
        k_legs=4,
        vol_df=daily_vol,
        rebal_every=24,
        buffer=0.02,
    )
    f_72 = fund_mat.rolling(72, min_periods=1).mean()
    p_24 = prem_mat.rolling(24, min_periods=1).mean()
    f_z = f_72.sub(f_72.mean(axis=1), axis=0)
    p_z = p_24.sub(p_24.mean(axis=1), axis=0)
    f_z = f_z.div(f_z.std(axis=1).clip(lower=1e-9), axis=0)
    p_z = p_z.div(p_z.std(axis=1).clip(lower=1e-9), axis=0)
    sec1_map["Carry_FundPrem_K4_r24_BN"] = build_cs_weights(
        -(0.5 * f_z + 0.5 * p_z),
        mode="top_k",
        k_legs=4,
        vol_df=daily_vol,
        beta_df=betas_ew18,
        rebal_every=24,
        buffer=0.02,
    )

    # ---- Section 2: #2 Beta-Neutral Residual Short-Term Reversal & Mom -----
    sec2_map: dict[str, pd.DataFrame] = {}
    for lb in (12, 24, 48, 72):
        cum_res = resid_ew18.rolling(lb, min_periods=max(6, lb // 2)).sum() / (
            daily_vol * math.sqrt(float(lb) / 24.0)
        )
        rebal = 12 if lb == 12 else 24
        sec2_map[f"ResidRev_Rank_{lb}h_r{rebal}_BN"] = build_cs_weights(
            -cum_res,
            mode="rank",
            vol_df=daily_vol,
            beta_df=betas_ew18,
            rebal_every=rebal,
            buffer=0.03,
        )
        sec2_map[f"ResidRev_K4_{lb}h_r{rebal}_BN"] = build_cs_weights(
            -cum_res,
            mode="top_k",
            k_legs=4,
            vol_df=daily_vol,
            beta_df=betas_ew18,
            rebal_every=rebal,
            buffer=0.03,
        )
    # BTC-beta variant and slower rebalance variants
    cum_res_btc24 = resid_btc.rolling(24, min_periods=12).sum() / daily_vol
    sec2_map["ResidRev_Rank_24h_BTCBeta"] = build_cs_weights(
        -cum_res_btc24,
        mode="rank",
        vol_df=daily_vol,
        beta_df=betas_btc,
        rebal_every=24,
        buffer=0.03,
    )
    cum_res_48 = resid_ew18.rolling(48, min_periods=24).sum() / (daily_vol * math.sqrt(2.0))
    sec2_map["ResidRev_Rank_48h_r48_BN"] = build_cs_weights(
        -cum_res_48, mode="rank", vol_df=daily_vol, beta_df=betas_ew18, rebal_every=48, buffer=0.03
    )
    # Positive control: Residual MOMENTUM at longer horizons (72h, 168h, 336h)
    for lb in (72, 168, 336):
        cum_m = resid_ew18.rolling(lb, min_periods=24).sum() / (
            daily_vol * math.sqrt(float(lb) / 24.0)
        )
        sec2_map[f"ResidMom_Rank_{lb}h_r48_BN"] = build_cs_weights(
            cum_m, mode="rank", vol_df=daily_vol, beta_df=betas_ew18, rebal_every=48, buffer=0.03
        )
        sec2_map[f"ResidMom_K4_{lb}h_r48_BN"] = build_cs_weights(
            cum_m,
            mode="top_k",
            k_legs=4,
            vol_df=daily_vol,
            beta_df=betas_ew18,
            rebal_every=48,
            buffer=0.03,
        )

    # Evaluate Section 1 & 2 on Taker & Maker to pick top sleeves dynamically
    res_sec1_t: list[MNStats] = []
    res_sec1_m: list[MNStats] = []
    res_sec2_t: list[MNStats] = []
    res_sec2_m: list[MNStats] = []

    for k, w_v in sec1_map.items():
        st_t, _ = eval_mn(
            k, ohlcv_18, w_v, costs["Taker"], funding, constraints, v5_daily_ret=v5_dret_t
        )
        st_m, _ = eval_mn(
            k, ohlcv_18, w_v, costs["Maker"], funding, constraints, v5_daily_ret=v5_dret_m
        )
        res_sec1_t.append(st_t)
        res_sec1_m.append(st_m)

    for k, w_v in sec2_map.items():
        st_t, _ = eval_mn(
            k, ohlcv_18, w_v, costs["Taker"], funding, constraints, v5_daily_ret=v5_dret_t
        )
        st_m, _ = eval_mn(
            k, ohlcv_18, w_v, costs["Maker"], funding, constraints, v5_daily_ret=v5_dret_m
        )
        res_sec2_t.append(st_t)
        res_sec2_m.append(st_m)

    best_carry_key = max(res_sec1_m, key=lambda x: x.sharpe).name
    best_s2_key = max(res_sec2_m, key=lambda x: x.sharpe).name
    w_best_carry = sec1_map[best_carry_key]
    w_best_s2 = sec2_map[best_s2_key]
    w_mn_combo = 0.5 * w_best_carry + 0.5 * w_best_s2

    # ---- Section 3: Portfolio Blend with B1_V5_Prod ------------------------
    sec3_map: dict[str, tuple[pd.DataFrame, dict[str, pd.DataFrame] | None]] = {
        "ConstScale_75pct": (0.75 * w_v5, chand_stops),
        "V5_75 + Carry_25": (0.75 * w_v5 + 0.25 * w_best_carry, chand_stops),
        "V5_75 + BestS2_25": (0.75 * w_v5 + 0.25 * w_best_s2, chand_stops),
        "V5_70 + MN_Blend_30": (0.70 * w_v5 + 0.30 * w_mn_combo, chand_stops),
        "V5_60 + MN_Blend_40": (0.60 * w_v5 + 0.40 * w_mn_combo, chand_stops),
        "V5_Add30_Carry": (
            (w_v5 + 0.30 * w_best_carry).clip(lower=-0.5, upper=0.5),
            chand_stops,
        ),
        "V5_Add30_BestS2": (
            (w_v5 + 0.30 * w_best_s2).clip(lower=-0.5, upper=0.5),
            chand_stops,
        ),
    }

    print_mn_table("Section 1 (#1 CS Funding Carry) [Taker]", res_sec1_t)
    print_mn_table("Section 2 (#2 Residual Reversal & Momentum) [Taker]", res_sec2_t)
    print_mn_table("Section 1 (#1 CS Funding Carry) [Maker]", res_sec1_m)
    print_mn_table("Section 2 (#2 Residual Reversal & Momentum) [Maker]", res_sec2_m)

    for mode_lbl, b1, dret in [("Taker", b1_t, v5_dret_t), ("Maker", b1_m, v5_dret_m)]:
        rows3 = [b1]
        st_c, _ = eval_mn(
            f"MN_Best1_{best_carry_key[:14]}",
            ohlcv_18,
            w_best_carry,
            costs[mode_lbl],
            funding,
            constraints,
            v5_daily_ret=dret,
            v5_ref=b1,
        )
        st_s2, _ = eval_mn(
            f"MN_Best2_{best_s2_key[:14]}",
            ohlcv_18,
            w_best_s2,
            costs[mode_lbl],
            funding,
            constraints,
            v5_daily_ret=dret,
            v5_ref=b1,
        )
        st_cb, _ = eval_mn(
            "MN_50Carry_50BestS2",
            ohlcv_18,
            w_mn_combo,
            costs[mode_lbl],
            funding,
            constraints,
            v5_daily_ret=dret,
            v5_ref=b1,
        )
        rows3.extend([st_c, st_s2, st_cb])
        for k, (wv, stp) in sec3_map.items():
            st, _ = eval_mn(
                k,
                ohlcv_18,
                wv,
                costs[mode_lbl],
                funding,
                constraints,
                stop_levels=stp,
                v5_daily_ret=dret,
                v5_ref=b1,
            )
            rows3.append(st)
        print_mn_table(
            f"Section 3 (Portfolio Blend vs B1_V5_Prod & ConstScale) [{mode_lbl}]",
            rows3,
            compare_v5=True,
        )

    run_causal_audit(ohlcv_18, v18, funding)


if __name__ == "__main__":
    main()
