"""Zero-lookahead empirical A/B audit of Gemini short-filtering suggestions on FuturesPro V5.

Tests strictly causal short-side filters on top of `B1_V5_Prod` (`V5 + mkt_all_5m`)
over the cached 1-year 18-coin Binance Vision + Futures dataset:
  #1 Oversold Short Cooling (`防地板空`):
     Causal 4h Wilder RSI(14) & 24h MA deviation in ATR units.
  #2 OI True/False Breakout Filter:
     Coin-level & 5-major OI change x rally x causal funding gating/throttling.

All production files under `src/` remain untouched.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from audit_derivatives_alpha import (
    COINS_5,
    COINS_18,
    load_funding_and_constraints,
    load_vision_universe,
    make_cost_configs,
)
from audit_v5_corr_funding import EvalStats, eval_weights, print_table
from scipy.stats import ttest_ind

from quant.backtest.futures_engine import (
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


def compute_causal_4h_rsi(
    ohlcv_map: dict[str, pd.DataFrame],
    index: pd.DatetimeIndex,
    period: int = 14,
) -> pd.DataFrame:
    """Compute strictly causal, extension-invariant 4h Wilder RSI mapped to 1h bars."""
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
        bucket = (s.index - epoch) // pd.Timedelta(hours=4)
        hour_off = pd.Series(((s.index - epoch) // pd.Timedelta(hours=1)) % 4, index=s.index)
        grp = s.groupby(bucket)
        agg = pd.DataFrame(
            {
                "close": grp.last(),
                "cnt": grp.count(),
                "last_off": hour_off.groupby(bucket).last(),
                "end_ts": pd.Series(s.index, index=s.index).groupby(bucket).last(),
            }
        )
        closed = agg[(agg["cnt"] == 4) | (agg["last_off"] == 3)].set_index("end_ts")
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


def compute_causal_ma_atr_dev(
    ohlcv_map: dict[str, pd.DataFrame],
    index: pd.DatetimeIndex,
    window: int = 24,
) -> pd.DataFrame:
    """Compute strictly causal `(close - MA_w) / ATR_w` mapped onto `index`."""
    out = pd.DataFrame(0.0, index=index, columns=list(ohlcv_map.keys()), dtype=float)
    for coin, df_raw in ohlcv_map.items():
        df = df_raw[["high", "low", "close"]].reindex(index).ffill()
        hi = df["high"]
        lo = df["low"]
        cl = df["close"]
        prev_c = cl.shift(1)
        tr = np.maximum(hi - lo, np.maximum((hi - prev_c).abs(), (lo - prev_c).abs()))
        atr = tr.rolling(window, min_periods=window).mean().clip(lower=1e-9)
        ma = cl.rolling(window, min_periods=window).mean()
        out[coin] = ((cl - ma) / atr).fillna(0.0)
    return out


def compute_causal_oi_bundle(
    deriv_map: dict[str, pd.DataFrame],
    index: pd.DatetimeIndex,
    fund_aligned: dict[str, pd.Series],
    window: int = 24,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return strictly causal per-coin `(ret_W, oi_chg_W, funding)` DataFrames."""
    cols = [c for c in COINS_18 if c in deriv_map]
    ret_df = pd.DataFrame(0.0, index=index, columns=cols, dtype=float)
    oi_df = pd.DataFrame(0.0, index=index, columns=cols, dtype=float)
    f_df = pd.DataFrame(0.0, index=index, columns=cols, dtype=float)
    for coin in cols:
        df = deriv_map[coin].reindex(index)
        cl = df["close"].ffill()
        ret_df[coin] = cl.pct_change(window).fillna(0.0)
        if "sum_open_interest" in df.columns:
            oi = df["sum_open_interest"].ffill(limit=6).clip(lower=1e-9)
            oi_df[coin] = np.log(oi / oi.shift(window)).clip(-0.5, 0.5).fillna(0.0)
        if coin in fund_aligned:
            f_df[coin] = fund_aligned[coin].reindex(index).fillna(0.0)
    return ret_df, oi_df, f_df


def apply_short_gate(
    w_base: pd.DataFrame,
    block_cond: pd.DataFrame,
    *,
    mode: str = "entry_block",  # "entry_block" | "entry_halve" | "cut50" | "flat"
    hold_hours: int = 0,
    warmup: int = 240,
) -> tuple[pd.DataFrame, int]:
    """Strictly causal reduce-only / gate-only filter on SHORT weights (`w < 0`).

    Never touches long positions and never flips a short into a long.
    """
    w_out = w_base.copy()
    triggered = 0
    for col in w_base.columns:
        w_arr = w_base[col].to_numpy(dtype=float)
        cond_arr = block_cond[col].reindex(w_base.index).fillna(False).to_numpy(dtype=bool)
        out_col = w_arr.copy()
        prev_w = float(w_arr[max(0, warmup - 1)]) if warmup > 0 else 0.0
        latch_rem = 0

        for t in range(max(1, warmup), len(w_arr)):
            tgt = float(w_arr[t])
            if tgt >= 0.0:
                out_col[t] = tgt
                prev_w = tgt
                latch_rem = 0
                continue

            if cond_arr[t]:
                latch_rem = max(latch_rem, hold_hours)
            elif latch_rem > 0:
                latch_rem -= 1
            active = bool(cond_arr[t] or latch_rem > 0)

            if not active:
                out_col[t] = tgt
                prev_w = tgt
                continue

            is_short_entry_or_add = prev_w >= -1e-12 or abs(tgt) > abs(prev_w) + 1e-6
            if mode == "entry_block":
                if is_short_entry_or_add:
                    triggered += 1
                    new_w = 0.0 if prev_w >= -1e-12 else prev_w
                else:
                    new_w = tgt
            elif mode == "entry_halve":
                if is_short_entry_or_add:
                    triggered += 1
                    new_w = (
                        0.5 * tgt
                        if prev_w >= -1e-12
                        else -min(abs(tgt), max(abs(prev_w), 0.5 * abs(tgt)))
                    )
                else:
                    new_w = tgt
            elif mode == "cut50":
                triggered += 1
                new_w = 0.5 * tgt
            elif mode == "flat":
                triggered += 1
                new_w = 0.0
            else:
                raise ValueError(f"Unknown mode: {mode}")

            out_col[t] = new_w
            prev_w = new_w
        w_out[col] = out_col
    return w_out, triggered


def _print_bucket_table(
    title: str,
    vals: np.ndarray,
    fwd_ret: np.ndarray,
    buckets: list[tuple[str, float, float]],
    ref_idx: int = 2,
) -> None:
    print(f"\n  [{title}]")
    print(
        f"  {'Bucket':<28} | {'N':>5} | {'MeanShortRet':>12} | "
        f"{'WinRate':>7} | {'WelchT vs Ref':>13}"
    )
    print("  " + "-" * 76)
    r_lo, r_hi = buckets[ref_idx][1], buckets[ref_idx][2]
    ref_s = fwd_ret[(vals >= r_lo) & (vals < r_hi)]
    for i, (lbl, lo, hi) in enumerate(buckets):
        m = (vals >= lo) & (vals < hi)
        sub = fwd_ret[m]
        n = len(sub)
        if n < 5:
            print(f"  {lbl:<28} | {n:>5d} | {'N/A (<5)':>12} | {'N/A':>7} | {'N/A':>13}")
            continue
        wt = (
            "ref"
            if i == ref_idx or len(ref_s) < 5
            else f"{float(ttest_ind(sub, ref_s, equal_var=False).statistic):>+6.2f}"
        )
        print(
            f"  {lbl:<28} | {n:>5d} | {np.mean(sub):>+11.3%} | "
            f"{np.mean(sub > 0.0):>6.1%} | {wt:>13}"
        )


def run_short_diagnostics(
    ohlcv: dict[str, pd.DataFrame],
    w_prod: pd.DataFrame,
    rsi4h: pd.DataFrame,
    ma_dev: pd.DataFrame,
    ret24: pd.DataFrame,
    oi24: pd.DataFrame,
    fund_df: pd.DataFrame,
) -> None:
    print("\n=== Section 1: Conditional Short-Side Diagnostics on B1_V5_Prod ===")
    idx = w_prod.index[504:]
    cols = list(w_prod.columns)
    w_sub = w_prod.loc[idx, cols].to_numpy(dtype=float)
    prev_w = w_prod.shift(1).loc[idx, cols].fillna(0.0).to_numpy(dtype=float)
    short_act = w_sub < -1e-6
    short_new = (w_sub < -0.05) & (prev_w >= -1e-6)

    c_mat = np.column_stack([ohlcv[c]["close"].reindex(idx).to_numpy(dtype=float) for c in cols])
    rsi_mat = rsi4h.loc[idx, cols].to_numpy(dtype=float)
    dev_mat = ma_dev.loc[idx, cols].to_numpy(dtype=float)
    r24_mat = ret24.loc[idx, cols].to_numpy(dtype=float)
    o24_mat = oi24.loc[idx, cols].to_numpy(dtype=float)
    f_mat = fund_df.loc[idx, cols].to_numpy(dtype=float)

    mkt_r24 = np.repeat(ret24.loc[idx, COINS_5].mean(axis=1).to_numpy()[:, None], len(cols), axis=1)
    mkt_o24 = np.repeat(oi24.loc[idx, COINS_5].mean(axis=1).to_numpy()[:, None], len(cols), axis=1)
    mkt_f = np.repeat(fund_df.loc[idx, COINS_5].mean(axis=1).to_numpy()[:, None], len(cols), axis=1)

    for h in (24, 72):
        fwd_short = np.full_like(c_mat, np.nan)
        fwd_short[:-h, :] = -(c_mat[h:, :] / np.maximum(c_mat[:-h, :], 1e-12) - 1.0)
        rows = np.arange(0, len(idx) - h, h)
        m_act = short_act[rows]

        _print_bucket_table(
            f"All Active Shorts (+{h}h non-overlap) by 4h RSI(14)",
            rsi_mat[rows][m_act],
            fwd_short[rows][m_act],
            [
                ("Oversold (<25)", -1.0, 25.0),
                ("Weak [25, 35)", 25.0, 35.0),
                ("Normal [35, 50)", 35.0, 50.0),
                ("Bounce (>=50)", 50.0, 101.0),
            ],
            ref_idx=2,
        )
        _print_bucket_table(
            f"All Active Shorts (+{h}h non-overlap) by 24h MA Dev (ATRs)",
            dev_mat[rows][m_act],
            fwd_short[rows][m_act],
            [
                ("Extreme <-3.0 ATR", -99.0, -3.0),
                ("Stretched [-3.0,-2.0)", -3.0, -2.0),
                ("Normal [-2.0,-1.0)", -2.0, -1.0),
                ("Near/Above MA (>=-1.0)", -1.0, 99.0),
            ],
            ref_idx=2,
        )

        # Also check specifically at NEW SHORT ENTRIES (event study, every entry bar)
        if h == 24:
            r_new = fwd_short[short_new]
            valid_n = np.isfinite(r_new)
            _print_bucket_table(
                "NEW Short Entries (+24h) by 4h RSI(14)",
                rsi_mat[short_new][valid_n],
                r_new[valid_n],
                [
                    ("Oversold (<25)", -1.0, 25.0),
                    ("Weak [25, 35)", 25.0, 35.0),
                    ("Normal [35, 50)", 35.0, 50.0),
                    ("Bounce (>=50)", 50.0, 101.0),
                ],
                ref_idx=2,
            )
            _print_bucket_table(
                "NEW Short Entries (+24h) by 24h MA Dev (ATRs)",
                dev_mat[short_new][valid_n],
                r_new[valid_n],
                [
                    ("Extreme <-3.0 ATR", -99.0, -3.0),
                    ("Stretched [-3.0,-2.0)", -3.0, -2.0),
                    ("Normal [-2.0,-1.0)", -2.0, -1.0),
                    ("Near/Above MA (>=-1.0)", -1.0, 99.0),
                ],
                ref_idx=2,
            )

        # Rebound-day OI regime on active shorts (coin ret24 > +1.5%, and 5m ret24 > +1.5%)
        for lbl_scope, r_m, o_m, fu_m in [
            ("Coin Rebound (ret24>+1.5%)", r24_mat, o24_mat, f_mat),
            ("5-Major Rebound (ret24>+1.5%)", mkt_r24, mkt_o24, mkt_f),
        ]:
            reb = m_act & (r_m[rows] > 0.015)
            o_v = o_m[rows][reb]
            fu_v = fu_m[rows][reb]
            ret_v = fwd_short[rows][reb]
            # Regime: 0=ShortCover, 1=Neutral, 2=OISurge+Fund<=0, 3=RealBuy(OI>+2%&F>0)
            reg = np.ones(len(o_v), dtype=float)
            reg[o_v < -0.015] = 0.0
            reg[(o_v > 0.02) & (fu_v <= 0.0)] = 2.0
            reg[(o_v > 0.02) & (fu_v > 0.0)] = 3.0
            _print_bucket_table(
                f"{lbl_scope} Active Shorts (+{h}h) by OI Regime",
                reg,
                ret_v,
                [
                    ("ShortCover (OI<-1.5%)", -0.5, 0.5),
                    ("Neutral [-1.5%,+2.0%]", 0.5, 1.5),
                    ("OI Surge+NegFund", 1.5, 2.5),
                    ("RealBuy (OI>+2% & Fund>0)", 2.5, 3.5),
                ],
                ref_idx=1,
            )


def run_causal_audit(
    ohlcv_18: dict[str, pd.DataFrame],
    v18_full: dict[str, pd.DataFrame],
    funding: dict[str, pd.Series],
    cs_5m: dict[str, pd.Series],
) -> None:
    print("\n=== Section 4: Zero-Lookahead & Extension-Invariance Audit ===")
    cfg_prod = FuturesProConfig(crowding_scope="mkt_all_5m")

    def _rsi_blk(ohlcv_sub: dict[str, pd.DataFrame]) -> pd.DataFrame:
        w = generate_futures_pro_weights(ohlcv_sub, cfg_prod, crowding_scores=cs_5m)
        rsi = compute_causal_4h_rsi(ohlcv_sub, w.index, period=14)
        return apply_short_gate(w, rsi < 25.0, mode="entry_block")[0]

    def _madev_blk(ohlcv_sub: dict[str, pd.DataFrame]) -> pd.DataFrame:
        w = generate_futures_pro_weights(ohlcv_sub, cfg_prod, crowding_scores=cs_5m)
        dev = compute_causal_ma_atr_dev(ohlcv_sub, w.index, window=24)
        return apply_short_gate(w, dev < -3.0, mode="entry_block")[0]

    for lbl, fn in [("RSI4h_Blk_25", _rsi_blk), ("MADev24h_Blk_-3.0", _madev_blk)]:
        verify_zero_lookahead(fn, ohlcv_18)
        verify_extension_invariance(fn, ohlcv_18)
        print(f"  PASS zero_lookahead & extension_invariance (<1e-12): {lbl}")

    # Verify OI + Funding short filter with future OI/price/funding mutation + prefix truncation
    cutoff = 4000
    idx_full = ohlcv_18["BTC"].index
    cut_ts = idx_full[cutoff]
    f_full = align_causal_funding(funding, COINS_18, idx_full)
    w_full = generate_futures_pro_weights(ohlcv_18, cfg_prod, crowding_scores=cs_5m)
    r24_f, o24_f, f24_f = compute_causal_oi_bundle(v18_full, idx_full, f_full, window=24)
    w_oi_full, _ = apply_short_gate(
        w_full, (r24_f > 0.02) & (o24_f > 0.02) & (f24_f > 0.0), mode="cut50", hold_hours=24
    )

    v18_mut = {c: df.copy() for c, df in v18_full.items()}
    for i, df in enumerate(v18_mut.values()):
        mask = df.index > cut_ts
        df.loc[mask, "close"] *= 2.5 if i % 2 == 0 else 0.4
        df.loc[mask, "sum_open_interest"] *= 4.0
    f_mut = {
        c: s.where(s.index <= cut_ts, s * -10.0) for c, s in funding.items()
    }
    ohlcv_mut = {
        c: df[["open", "high", "low", "close", "volume"]].copy()
        for c, df in v18_mut.items()
    }
    cs_mut = compute_crowding_scores(v18_mut, idx_full, f_mut)
    f_al_mut = align_causal_funding(f_mut, COINS_18, idx_full)
    w_mut_base = generate_futures_pro_weights(ohlcv_mut, cfg_prod, crowding_scores=cs_mut)
    r24_m, o24_m, f24_m = compute_causal_oi_bundle(v18_mut, idx_full, f_al_mut, window=24)
    w_oi_mut, _ = apply_short_gate(
        w_mut_base, (r24_m > 0.02) & (o24_m > 0.02) & (f24_m > 0.0), mode="cut50", hold_hours=24
    )
    pd.testing.assert_frame_equal(
        w_oi_full.iloc[: cutoff + 1], w_oi_mut.iloc[: cutoff + 1], rtol=1e-10, atol=1e-12
    )
    print("  PASS future-OI & future-funding mutation invariance (<1e-12): OI_Coin_Cut50_24h")


def main() -> None:
    v18 = load_vision_universe("1h", COINS_18)
    funding, constraints = load_funding_and_constraints(COINS_18)
    ohlcv_18 = {c: df[["open", "high", "low", "close", "volume"]].copy() for c, df in v18.items()}
    idx = ohlcv_18["BTC"].index

    cfg_raw = FuturesProConfig(crowding_scope="off")
    cfg_prod = FuturesProConfig(crowding_scope="mkt_all_5m")
    cs_5m = compute_crowding_scores(v18, idx, funding)
    fund_aligned = align_causal_funding(funding, COINS_18, idx)
    _, chand_stops = _chandelier_direction_with_stops(ohlcv_18, cfg_prod)

    w_raw = generate_futures_pro_weights(ohlcv_18, cfg_raw)
    w_prod = generate_futures_pro_weights(ohlcv_18, cfg_prod, crowding_scores=cs_5m)
    costs = make_cost_configs(24)

    b1_t, _ = eval_weights(
        "B1_V5_Prod", ohlcv_18, w_prod, costs["Taker"], funding, constraints, chand_stops
    )
    b1_m, _ = eval_weights(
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

    rsi4h = compute_causal_4h_rsi(ohlcv_18, idx, period=14)
    ma_dev = compute_causal_ma_atr_dev(ohlcv_18, idx, window=24)
    ret12, oi12, _ = compute_causal_oi_bundle(v18, idx, fund_aligned, window=12)
    ret24, oi24, f_df = compute_causal_oi_bundle(v18, idx, fund_aligned, window=24)

    run_short_diagnostics(ohlcv_18, w_prod, rsi4h, ma_dev, ret24, oi24, f_df)

    # Section 2: #1 Oversold Short Cooling
    sec1_map: dict[str, pd.DataFrame] = {}
    for thr in [20, 25, 30, 35]:
        w_v, ev = apply_short_gate(w_prod, rsi4h < float(thr), mode="entry_block")
        sec1_map[f"RSI_Blk_{thr} ({ev}ev)"] = w_v
    for thr in [25, 30]:
        w_h, ev = apply_short_gate(w_prod, rsi4h < float(thr), mode="entry_halve")
        sec1_map[f"RSI_Hlv_{thr} ({ev}ev)"] = w_h
        w_c, evc = apply_short_gate(w_prod, rsi4h < float(thr), mode="cut50")
        sec1_map[f"RSI_Cut50_{thr} ({evc})"] = w_c

    for thr in [-2.0, -2.5, -3.0, -3.5]:
        w_v, ev = apply_short_gate(w_prod, ma_dev < thr, mode="entry_block")
        sec1_map[f"MADev_Blk_{thr:.1f} ({ev}ev)"] = w_v
    for thr in [-2.5, -3.0]:
        w_h, ev = apply_short_gate(w_prod, ma_dev < thr, mode="entry_halve")
        sec1_map[f"MADev_Hlv_{thr:.1f} ({ev}ev)"] = w_h
        w_c, evc = apply_short_gate(w_prod, ma_dev < thr, mode="cut50")
        sec1_map[f"MADev_Cut50_{thr:.1f} ({evc})"] = w_c

    combo_cond = (rsi4h < 25.0) | (ma_dev < -3.0)
    sec1_map["Combo_Blk_25_3ATR"] = apply_short_gate(w_prod, combo_cond, mode="entry_block")[0]
    sec1_map["Combo_Cut50_25_3ATR"] = apply_short_gate(w_prod, combo_cond, mode="cut50")[0]

    # Section 3: #2 OI True/False Breakout Filter
    sec2_map: dict[str, pd.DataFrame] = {}
    for w_lbl, r_m, o_m in [("12h", ret12, oi12), ("24h", ret24, oi24)]:
        for rt, ot, req_f in [
            (0.015, 0.02, False),
            (0.02, 0.02, True),
            (0.02, 0.03, True),
            (0.02, 0.03, False),
            (0.03, 0.03, True),
        ]:
            cond = (r_m > rt) & (o_m > ot)
            if req_f:
                cond = cond & (f_df > 0.0)
            f_tag = "+F" if req_f else ""
            w_b, evb = apply_short_gate(w_prod, cond, mode="entry_block", hold_hours=12)
            w_c, evc = apply_short_gate(w_prod, cond, mode="cut50", hold_hours=24)
            sec2_map[f"OI_{w_lbl}_Blk_{int(rt*100)}_{int(ot*100)}{f_tag}({evb})"] = w_b
            sec2_map[f"OI_{w_lbl}_Cut50_{int(rt*100)}_{int(ot*100)}{f_tag}({evc})"] = w_c

    # 24h Flat pause test
    cond_24_f = (ret24 > 0.02) & (oi24 > 0.02) & (f_df > 0.0)
    sec2_map["OI_24h_Flat_2_2+F"] = apply_short_gate(
        w_prod, cond_24_f, mode="flat", hold_hours=24
    )[0]

    # 5-Major Market OI True/False Breakout Proxy
    mkt_r24 = pd.DataFrame(
        {c: ret24[COINS_5].mean(axis=1) for c in COINS_18}, index=idx
    )
    mkt_o24 = pd.DataFrame(
        {c: oi24[COINS_5].mean(axis=1) for c in COINS_18}, index=idx
    )
    mkt_f = pd.DataFrame(
        {c: f_df[COINS_5].mean(axis=1) for c in COINS_18}, index=idx
    )
    for rt, ot, req_f in [(0.015, 0.015, False), (0.015, 0.02, True), (0.02, 0.02, True)]:
        cond_m = (mkt_r24 > rt) & (mkt_o24 > ot)
        if req_f:
            cond_m = cond_m & (mkt_f > 0.0)
        f_tag = "+F" if req_f else ""
        sec2_map[f"Mkt5_Blk_{rt*100:.1f}_{ot*100:.1f}{f_tag}"] = apply_short_gate(
            w_prod, cond_m, mode="entry_block", hold_hours=12
        )[0]
        sec2_map[f"Mkt5_Cut50_{rt*100:.1f}_{ot*100:.1f}{f_tag}"] = apply_short_gate(
            w_prod, cond_m, mode="cut50", hold_hours=24
        )[0]

    for mode_lbl in ("Taker", "Maker"):
        bt_cfg = costs[mode_lbl]
        b0 = b0_t if mode_lbl == "Taker" else b0_m
        b1 = b1_t if mode_lbl == "Taker" else b1_m

        rows1: list[EvalStats] = [b0, b1]
        for k, w_var in sec1_map.items():
            st, _ = eval_weights(
                k, ohlcv_18, w_var, bt_cfg, funding, constraints, chand_stops, ref_stats=b1
            )
            rows1.append(st)
        print_table(f"Section 2 (#1 Oversold Short Cooling) [{mode_lbl}]", rows1, b1)

        rows2: list[EvalStats] = [b0, b1]
        for k, w_var in sec2_map.items():
            st, _ = eval_weights(
                k, ohlcv_18, w_var, bt_cfg, funding, constraints, chand_stops, ref_stats=b1
            )
            rows2.append(st)
        print_table(f"Section 3 (#2 OI True/False Breakout Filter) [{mode_lbl}]", rows2, b1)

    run_causal_audit(ohlcv_18, v18, funding, cs_5m)


if __name__ == "__main__":
    main()
