"""Strict zero-lookahead 36-month horse race of 3 new directional trend paradigms:

1. Family D1 — Slow Asymmetric Macro Trend on Majors (BTC/ETH/SOL/BNB):
   - D1a_Maj_SlowLong   : Multi-horizon daily/weekly TSMOM + EMA7d/30d, Long-Only + Cash
   - D1b_Maj_TurtleLong : Classic 20d/10d Donchian Turtle breakout, Long-Only + Cash
   - D1c_Maj_AsymLS     : Slow trend Long 1.0x / Light Defensive Short -0.35x (BTC-gated)
   - D1d_BTCETH_Long    : BTC + ETH only slow Turtle+TSMOM Long-Only + Cash

2. Family D2 — Top-K Leader Momentum Rotation + BTC Macro Cash Filter (44/50 Coins):
   - D2a_Top5_MomCash   : Top-5 DistHigh + 14d Vol-Adj Mom, 72h staggered, BTC-trend cash filter
   - D2b_Top8_MomCash   : Top-8 broader leaders, BTC-trend cash filter
   - D2c_Top6_Pure4Cash : Top-6 of Pure4_Core (Kalman), Long-Only when BTC bullish else Cash

3. Family D3 — Volatility Compression / Squeeze Breakout (Strike Only Out of Low-Vol Range):
   - D3a_Sqz_Maj_Long   : 4 Majors, bottom-35% 30d BBW/ATR squeeze -> 7d high break, 4xATR trail
   - D3b_Sqz_Maj_LS     : 4 Majors, squeeze breakout Long + Short (BTC-aligned short), 4xATR trail
   - D3c_Sqz_18_Long    : 18 Coins, squeeze breakout Long-Only, 4xATR trail
   - D3d_Sqz_18_LS      : 18 Coins, squeeze breakout Long + Short, 4xATR trail

Benchmarked head-to-head against:
- BTC_BuyHold (1x passive)
- V5_Prod (production FuturesPro V5, 18 coins, crowding_scope="off")
- CS50_Prod (production CS-Neutral 50, factor_beta_mode="kalman")

Evaluates standalone 36m Maker/Taker, paired bootstrap vs V5_Prod, AND 20%/30% Trend + CS50 blends!
All `src/` files remain untouched.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from quant.backtest.futures_engine import (
    verify_extension_invariance,
    verify_zero_lookahead,
)
from quant.strategies.cs_neutral import (
    CSNeutralConfig,
    compute_pure4_composite,
    cs_zscore,
    generate_cs_neutral_weights,
)
from quant.strategies.futures_pro import (
    FuturesProConfig,
    _chandelier_direction_with_stops,
    generate_futures_pro_weights,
)

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from audit_cs_factor_weights_2yr import (  # noqa: E402
    annual_cagr_calmar,
    eval_quarter_stats,
    stitch_two_years,
)
from audit_cs_multifactor_50 import block_bootstrap_sharpe_ci  # noqa: E402
from audit_cs_purified_50 import slice_metrics  # noqa: E402
from audit_derivatives_alpha import COINS_18, make_cost_configs  # noqa: E402
from audit_market_neutral_alphas import eval_mn  # noqa: E402
from verify_cs_neutral_2025_oos import load_constraints_map, load_vision_dir  # noqa: E402

DIR_2024 = Path("data/raw/binance_vision_2024")
DIR_2025 = Path("data/raw/binance_vision_2025")
DIR_2026 = Path("data/raw/binance_vision")

MAJORS_4 = ("BTC", "ETH", "SOL", "BNB")
MAJORS_2 = ("BTC", "ETH")
WARMUP = 720  # 30 days warmup so all slow/30d squeeze indicators are cleanly initialized


def _daily_vol_df(closes: pd.DataFrame, span: int = 96) -> pd.DataFrame:
    rets = closes.pct_change()
    return (
        rets.ewm(span=span, min_periods=24, adjust=False).std().clip(lower=1e-4) * math.sqrt(24.0)
    )


def _atr_df(ohlcv_map: dict[str, pd.DataFrame], coins: list[str], period: int = 48) -> pd.DataFrame:
    idx = ohlcv_map[coins[0]].index
    out = pd.DataFrame(index=idx, columns=coins, dtype=float)
    for c in coins:
        df = ohlcv_map[c]
        hi = df["high"].astype(float)
        lo = df["low"].astype(float)
        pc = df["close"].astype(float).shift(1)
        tr = pd.concat([hi - lo, (hi - pc).abs(), (lo - pc).abs()], axis=1).max(axis=1)
        out[c] = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    return out


def _apply_rebal_and_cap(
    raw_w: pd.DataFrame,
    *,
    max_gross: float = 1.2,
    max_single: float = 0.6,
    rebal_every: int = 24,
    buffer: float = 0.05,
    warmup: int = WARMUP,
) -> pd.DataFrame:
    w = raw_w.fillna(0.0).clip(lower=-max_single, upper=max_single)
    gross = w.abs().sum(axis=1)
    cap = np.where(gross > max_gross, max_gross / np.maximum(gross, 1e-12), 1.0)
    w = w.mul(cap, axis=0)
    w.iloc[:warmup] = 0.0

    epoch = pd.Timestamp("1970-01-01", tz=w.index.tz)
    epoch_h = ((w.index - epoch) // pd.Timedelta(hours=1)).to_numpy(dtype=np.int64)
    arr = w.to_numpy(dtype=float)
    out = np.zeros_like(arr)
    cur = np.zeros(arr.shape[1], dtype=float)
    for t in range(warmup, len(arr)):
        tgt = arr[t]
        # Allow immediate exit to zero without waiting for rebalance clock
        exit_m = (tgt == 0.0) & (cur != 0.0)
        if np.any(exit_m):
            cur = np.where(exit_m, 0.0, cur)
        if int(epoch_h[t]) % rebal_every == 0:
            diff = np.abs(tgt - cur)
            flip = np.sign(tgt) != np.sign(cur)
            cur = np.where((diff >= buffer) | flip, tgt, cur)
        out[t] = cur
    return pd.DataFrame(out, index=w.index, columns=w.columns)


# =============================================================================
# Family D1: Slow Asymmetric Macro Trend on Majors
# =============================================================================


def build_d1_slow_macro(
    ohlcv_map: dict[str, pd.DataFrame],
    coins: tuple[str, ...] = MAJORS_4,
    *,
    short_scale: float = 0.0,
    target_daily_vol: float = 0.025,
    max_gross: float = 1.25,
    max_single: float = 0.65,
) -> pd.DataFrame:
    """Slow multi-horizon daily/weekly TSMOM + EMA(7d/30d) macro trend (Long-Only or Asym L/S)."""
    sub_coins = [c for c in coins if c in ohlcv_map]
    closes = pd.DataFrame({c: ohlcv_map[c]["close"] for c in sub_coins}).sort_index().ffill()
    dvol = _daily_vol_df(closes, span=96)
    bvol = dvol / math.sqrt(24.0)

    # Multi-horizon slow TSMOM: 14d / 30d / 45d (336 / 720 / 1080 hours)
    score = pd.DataFrame(0.0, index=closes.index, columns=sub_coins)
    for h in (336, 720, 1080):
        mz = closes.pct_change(h) / (bvol * math.sqrt(float(h)))
        score = score + np.tanh(mz * 0.8) / 3.0

    ema_f = closes.ewm(span=168, adjust=False).mean()  # 7d
    ema_s = closes.ewm(span=720, adjust=False).mean()  # 30d
    ema_dir = np.sign(ema_f - ema_s)

    # BTC macro gate for optional light shorts
    btc_c = closes["BTC"] if "BTC" in closes.columns else closes.mean(axis=1)
    btc_bear = (btc_c.ewm(span=168, adjust=False).mean() < btc_c.ewm(span=720, adjust=False).mean())

    # Long when both slow TSMOM > 0.10 and EMA7d > EMA30d
    long_sig = score.where((score > 0.10) & (ema_dir > 0), 0.0)
    if short_scale > 0.0:
        short_sig = score.where((score < -0.15) & (ema_dir < 0), 0.0)
        short_sig = short_sig.where(btc_bear, 0.0) * short_scale
        sig = long_sig + short_sig
    else:
        sig = long_sig

    n_c = max(1, len(sub_coins))
    corr_f = math.sqrt(n_c * (1.0 + 0.65 * (n_c - 1)) / max(1.0, float(n_c)))
    per_tvol = target_daily_vol / max(1.0, corr_f)
    raw_w = sig * (per_tvol / dvol)
    return _apply_rebal_and_cap(
        raw_w, max_gross=max_gross, max_single=max_single, rebal_every=24, buffer=0.05
    )


def build_d1_turtle_long(
    ohlcv_map: dict[str, pd.DataFrame],
    coins: tuple[str, ...] = MAJORS_4,
    *,
    enter_win: int = 480,  # 20 days
    exit_win: int = 240,  # 10 days
    target_daily_vol: float = 0.025,
    max_gross: float = 1.25,
    max_single: float = 0.65,
) -> pd.DataFrame:
    """Classic 20d/10d Donchian Turtle breakout, Long-Only + Cash on majors."""
    sub_coins = [c for c in coins if c in ohlcv_map]
    closes = pd.DataFrame({c: ohlcv_map[c]["close"] for c in sub_coins}).sort_index().ffill()
    highs = pd.DataFrame({c: ohlcv_map[c]["high"] for c in sub_coins}).sort_index().ffill()
    lows = pd.DataFrame({c: ohlcv_map[c]["low"] for c in sub_coins}).sort_index().ffill()
    dvol = _daily_vol_df(closes, span=96)

    hi_ent = highs.shift(1).rolling(enter_win, min_periods=enter_win // 2).max()
    lo_ext = lows.shift(1).rolling(exit_win, min_periods=exit_win // 2).min()

    cl_np = closes.to_numpy(dtype=float)
    he_np = hi_ent.to_numpy(dtype=float)
    le_np = lo_ext.to_numpy(dtype=float)
    dv_np = dvol.to_numpy(dtype=float)
    n_rows, n_cols = cl_np.shape

    state = np.zeros(n_cols, dtype=float)
    w_mat = np.zeros((n_rows, n_cols), dtype=float)
    per_tvol = target_daily_vol / math.sqrt(max(1.0, 1.0 + 0.65 * (n_cols - 1)))

    for t in range(WARMUP, n_rows):
        for j in range(n_cols):
            if state[j] == 0.0:
                if np.isfinite(he_np[t, j]) and cl_np[t, j] > he_np[t, j]:
                    state[j] = 1.0
            else:
                if np.isfinite(le_np[t, j]) and cl_np[t, j] < le_np[t, j]:
                    state[j] = 0.0
            if state[j] > 0.0 and dv_np[t, j] > 1e-6:
                w_mat[t, j] = min(max_single, per_tvol / dv_np[t, j])
        g = float(np.sum(np.abs(w_mat[t])))
        if g > max_gross:
            w_mat[t] *= max_gross / g

    raw_df = pd.DataFrame(w_mat, index=closes.index, columns=sub_coins)
    return _apply_rebal_and_cap(
        raw_df, max_gross=max_gross, max_single=max_single, rebal_every=24, buffer=0.05
    )


# =============================================================================
# Family D2: Top-K Winner Momentum Rotation + BTC Macro Cash Filter
# =============================================================================


def build_d2_topk_rotation(
    v_map: dict[str, pd.DataFrame],
    funding_map: dict[str, pd.Series],
    coins: list[str],
    *,
    top_k: int = 5,
    mode: str = "mom",  # "mom" | "pure4"
    rebal_every: int = 72,
    stagger_slots: int = 3,
    gross_target: float = 1.0,
) -> pd.DataFrame:
    """Long-Only Top-K cross-sectional leaders when BTC macro is bullish, 0% Cash otherwise."""
    closes = pd.DataFrame({c: v_map[c]["close"] for c in coins}).sort_index().ffill()
    highs = pd.DataFrame({c: v_map[c]["high"] for c in coins}).sort_index().ffill()
    dvol = _daily_vol_df(closes, span=48)

    if mode == "pure4":
        cfg_cs = CSNeutralConfig()  # production Pure4_Core with Kalman factor beta
        score_df, _, _, _ = compute_pure4_composite(v_map, cfg_cs, funding_map=funding_map)
        score_df = score_df.reindex(index=closes.index, columns=coins)
    else:
        # 50% Distance to 7d high + 50% 14d vol-normalized momentum (both strictly causal)
        roll_hi = highs.rolling(168, min_periods=72).max().clip(lower=1e-12)
        f_dist = (closes / roll_hi - 1.0) / dvol
        f_mom14 = closes.pct_change(336) / (dvol * math.sqrt(14.0))
        score_df = 0.5 * cs_zscore(f_dist, clip=3.0) + 0.5 * cs_zscore(f_mom14, clip=3.0)

    # Strictly causal BTC macro cash switch with mild hysteresis (EMA 7d vs 21d)
    btc_c = closes["BTC"]
    btc_f = btc_c.ewm(span=168, adjust=False).mean().to_numpy(dtype=float)
    btc_s = btc_c.ewm(span=504, adjust=False).mean().to_numpy(dtype=float)
    btc_gap = (btc_f - btc_s) / np.maximum(btc_s, 1e-12)
    btc_on = np.zeros(len(closes), dtype=bool)
    on_state = False
    for t in range(WARMUP, len(closes)):
        if not on_state and btc_gap[t] > 0.005:
            on_state = True
        elif on_state and btc_gap[t] < -0.005:
            on_state = False
        btc_on[t] = on_state

    # Staggered multi-slot Top-K selection (inverse-vol weighted among Top-K)
    sc_np = score_df.to_numpy(dtype=float)
    dv_np = dvol.to_numpy(dtype=float)
    n_rows, n_cols = sc_np.shape
    epoch = pd.Timestamp("1970-01-01", tz=closes.index.tz)
    epoch_h = ((closes.index - epoch) // pd.Timedelta(hours=1)).to_numpy(dtype=np.int64)

    slots = min(stagger_slots, rebal_every)
    offsets = [(k * rebal_every) // slots for k in range(slots)]
    slot_sum = np.zeros((n_rows, n_cols), dtype=float)

    for off in offsets:
        cur = np.zeros(n_cols, dtype=float)
        for t in range(WARMUP, n_rows):
            if not btc_on[t]:
                cur[:] = 0.0
            elif int(epoch_h[t]) % rebal_every == off or float(np.sum(cur)) <= 1e-9:
                row = sc_np[t]
                valid = np.where(np.isfinite(row) & np.isfinite(dv_np[t]) & (dv_np[t] > 1e-5))[0]
                if len(valid) >= top_k:
                    # Pick Top-K by score
                    order = valid[np.argsort(row[valid])[::-1]]
                    picks = order[:top_k]
                    inv_v = 1.0 / dv_np[t, picks]
                    w_picks = inv_v / float(np.sum(inv_v)) * gross_target
                    cur[:] = 0.0
                    cur[picks] = np.minimum(w_picks, 0.30)
                    g = float(np.sum(cur))
                    if g > 1e-9:
                        cur *= gross_target / g
            slot_sum[t] += cur

    w_avg = slot_sum / float(slots)
    return pd.DataFrame(w_avg, index=closes.index, columns=coins)


# =============================================================================
# Family D3: Volatility Compression / Squeeze Breakout
# =============================================================================


def build_d3_squeeze_breakout(
    ohlcv_map: dict[str, pd.DataFrame],
    coins: list[str],
    *,
    allow_short: bool = False,
    squeeze_pct_thr: float = 0.35,
    breakout_win: int = 168,  # 7d channel
    trail_atr_mult: float = 4.0,
    max_hold_bars: int = 336,  # 14d max hold
    max_gross: float = 1.25,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Volatility-compression breakout: enter ONLY when 30d ATR% rank < thr & 7d break fires."""
    sub_coins = [c for c in coins if c in ohlcv_map]
    closes = pd.DataFrame({c: ohlcv_map[c]["close"] for c in sub_coins}).sort_index().ffill()
    highs = pd.DataFrame({c: ohlcv_map[c]["high"] for c in sub_coins}).sort_index().ffill()
    lows = pd.DataFrame({c: ohlcv_map[c]["low"] for c in sub_coins}).sort_index().ffill()
    dvol = _daily_vol_df(closes, span=96)
    atr = _atr_df(ohlcv_map, sub_coins, period=48)
    atr_pct = atr / closes.clip(lower=1e-12)

    # Strictly causal 30d (720h) rolling percentile rank of ATR% (vectorized)
    # armed[t] = True if ATR% was in bottom `squeeze_pct_thr` at any bar in [t-24 .. t]
    sqz_armed = pd.DataFrame(False, index=closes.index, columns=sub_coins)
    for c in sub_coins:
        s = atr_pct[c]
        roll_q = s.rolling(720, min_periods=240).quantile(squeeze_pct_thr)
        in_sqz = (s <= roll_q).fillna(False)
        sqz_armed[c] = in_sqz.rolling(24, min_periods=1).max().astype(bool)

    hi_brk = highs.shift(1).rolling(breakout_win, min_periods=breakout_win // 2).max()
    lo_brk = lows.shift(1).rolling(breakout_win, min_periods=breakout_win // 2).min()

    # BTC macro direction gate for shorts (avoid shorting into bull squeezes)
    btc_c = closes["BTC"]
    btc_bear = (
        btc_c.ewm(span=72, adjust=False).mean() < btc_c.ewm(span=288, adjust=False).mean()
    ).to_numpy()

    cl_np = closes.to_numpy(dtype=float)
    hi_np = highs.to_numpy(dtype=float)
    lo_np = lows.to_numpy(dtype=float)
    hb_np = hi_brk.to_numpy(dtype=float)
    lb_np = lo_brk.to_numpy(dtype=float)
    at_np = atr.to_numpy(dtype=float)
    dv_np = dvol.to_numpy(dtype=float)
    sq_np = sqz_armed.to_numpy(dtype=bool)

    n_rows, n_cols = cl_np.shape
    w_mat = np.zeros((n_rows, n_cols), dtype=float)
    stop_l = np.full((n_rows + 1, n_cols), np.nan, dtype=float)
    stop_s = np.full((n_rows + 1, n_cols), np.nan, dtype=float)

    pos = np.zeros(n_cols, dtype=int)
    peak = np.zeros(n_cols, dtype=float)
    entry_bar = np.zeros(n_cols, dtype=int)
    held_w = np.zeros(n_cols, dtype=float)

    per_tvol = 0.025 / math.sqrt(max(1.0, 1.0 + 0.65 * (min(n_cols, 8) - 1)))
    max_single = 0.50 if n_cols <= 4 else 0.25

    for t in range(WARMUP, n_rows):
        for j in range(n_cols):
            # 1. Check trailing stop or max hold on existing position
            if pos[j] > 0:
                if (np.isfinite(stop_l[t, j]) and lo_np[t, j] <= stop_l[t, j]) or (
                    t - entry_bar[j] >= max_hold_bars
                ):
                    pos[j], peak[j], held_w[j] = 0, 0.0, 0.0
                else:
                    peak[j] = max(peak[j], hi_np[t, j])
            elif pos[j] < 0:
                if (np.isfinite(stop_s[t, j]) and hi_np[t, j] >= stop_s[t, j]) or (
                    t - entry_bar[j] >= max_hold_bars
                ):
                    pos[j], peak[j], held_w[j] = 0, 0.0, 0.0
                else:
                    peak[j] = min(peak[j], lo_np[t, j])

            # 2. Check new squeeze breakout entry when flat
            if pos[j] == 0 and sq_np[t, j] and np.isfinite(at_np[t, j]) and dv_np[t, j] > 1e-5:
                if np.isfinite(hb_np[t, j]) and cl_np[t, j] > hb_np[t, j]:
                    pos[j] = 1
                    peak[j] = hi_np[t, j]
                    entry_bar[j] = t
                    held_w[j] = min(max_single, per_tvol / dv_np[t, j])
                elif (
                    allow_short
                    and btc_bear[t]
                    and np.isfinite(lb_np[t, j])
                    and cl_np[t, j] < lb_np[t, j]
                ):
                    pos[j] = -1
                    peak[j] = lo_np[t, j]
                    entry_bar[j] = t
                    held_w[j] = -min(max_single, per_tvol / dv_np[t, j])

            # Set next-bar causal stop level
            if pos[j] > 0 and np.isfinite(at_np[t, j]):
                stop_l[t + 1, j] = peak[j] - trail_atr_mult * at_np[t, j]
            elif pos[j] < 0 and np.isfinite(at_np[t, j]):
                stop_s[t + 1, j] = peak[j] + trail_atr_mult * at_np[t, j]

        g = float(np.sum(np.abs(held_w)))
        w_mat[t] = held_w * (max_gross / g) if g > max_gross else held_w

    w_df = pd.DataFrame(w_mat, index=closes.index, columns=sub_coins)
    stops_map = {
        c: pd.DataFrame(
            {"long": stop_l[:n_rows, j], "short": stop_s[:n_rows, j]}, index=closes.index
        )
        for j, c in enumerate(sub_coins)
    }
    return w_df, stops_map


# =============================================================================
# Main 36-Month & 24-Month Horse Race Driver
# =============================================================================


def main() -> None:
    c0, _, v0, f0 = load_vision_dir(DIR_2024)
    c1, _, v1, f1 = load_vision_dir(DIR_2025)
    c2, _, v2, f2 = load_vision_dir(DIR_2026)

    coins_44 = sorted(set(c0) & set(c1) & set(c2))
    coins_18 = [c for c in COINS_18 if c in coins_44]
    n0 = len(v0[coins_44[0]])
    n1 = len(v1[coins_44[0]])
    v36, f36 = stitch_two_years(v0, f0, v1, f1, coins_44)
    v36, f36 = stitch_two_years(v36, f36, v2, f2, coins_44)
    idx = v36[coins_44[0]].index
    mid_y0, mid_y1 = n0, n0 + n1

    ohlcv_44 = {c: v36[c][["open", "high", "low", "close", "volume"]].copy() for c in coins_44}
    ohlcv_18 = {c: ohlcv_44[c] for c in coins_18}
    cons_44 = load_constraints_map(coins_44)
    costs = make_cost_configs(24)

    print("=" * 126)
    print(f"36-MONTH TREND ENGINE HORSE RACE: {len(coins_44)} Coins x {len(idx)} bars "
          f"[{idx[0]} -> {idx[-1]}]")
    print("=" * 126)

    # Causality checks on all 3 new families (subset 1400 bars)
    sub_v = {c: v36[c].iloc[:1400] for c in coins_44}
    sub_o = {c: ohlcv_44[c].iloc[:1400] for c in coins_44}
    assert verify_zero_lookahead(
        lambda d: build_d1_slow_macro(d, MAJORS_4, short_scale=0.35), sub_o
    )
    assert verify_extension_invariance(
        lambda d: build_d1_slow_macro(d, MAJORS_4, short_scale=0.35), sub_o
    )
    assert verify_zero_lookahead(lambda d: build_d1_turtle_long(d, MAJORS_4), sub_o)
    assert verify_extension_invariance(lambda d: build_d1_turtle_long(d, MAJORS_4), sub_o)
    assert verify_zero_lookahead(
        lambda d: build_d2_topk_rotation(d, f36, coins_44, top_k=5, mode="mom"), sub_v
    )
    assert verify_extension_invariance(
        lambda d: build_d2_topk_rotation(d, f36, coins_44, top_k=5, mode="mom"), sub_v
    )
    assert verify_zero_lookahead(
        lambda d: build_d3_squeeze_breakout(d, list(MAJORS_4), allow_short=True)[0], sub_o
    )
    assert verify_extension_invariance(
        lambda d: build_d3_squeeze_breakout(d, list(MAJORS_4), allow_short=True)[0], sub_o
    )
    print("Causality Audits (D1, D2, D3): zero_lookahead=PASS, extension_invariance=PASS (<1e-12)")

    # --- Build Benchmarks ---
    w_btc = pd.DataFrame(0.0, index=idx, columns=coins_44)
    w_btc.iloc[WARMUP:, w_btc.columns.get_loc("BTC")] = 1.0

    cfg_v5 = FuturesProConfig(crowding_scope="off")
    _, stops_v5 = _chandelier_direction_with_stops(ohlcv_18, cfg_v5)
    w_v5 = generate_futures_pro_weights(ohlcv_18, cfg_v5).reindex(columns=coins_44, fill_value=0.0)

    w_cs50 = generate_cs_neutral_weights(v36, CSNeutralConfig(), funding_map=f36).reindex(
        columns=coins_44, fill_value=0.0
    )

    # --- Build New Trend Candidates ---
    w_d1a = build_d1_slow_macro(ohlcv_44, MAJORS_4, short_scale=0.0).reindex(
        columns=coins_44, fill_value=0.0
    )
    w_d1b = build_d1_turtle_long(ohlcv_44, MAJORS_4).reindex(columns=coins_44, fill_value=0.0)
    w_d1c = build_d1_slow_macro(ohlcv_44, MAJORS_4, short_scale=0.35).reindex(
        columns=coins_44, fill_value=0.0
    )
    w_d1d = build_d1_turtle_long(ohlcv_44, MAJORS_2).reindex(columns=coins_44, fill_value=0.0)

    w_d2a = build_d2_topk_rotation(v36, f36, coins_44, top_k=5, mode="mom")
    w_d2b = build_d2_topk_rotation(v36, f36, coins_44, top_k=8, mode="mom")
    w_d2c = build_d2_topk_rotation(v36, f36, coins_44, top_k=6, mode="pure4")

    w_d3a_raw, stops_d3a = build_d3_squeeze_breakout(ohlcv_44, list(MAJORS_4), allow_short=False)
    w_d3b_raw, stops_d3b = build_d3_squeeze_breakout(ohlcv_44, list(MAJORS_4), allow_short=True)
    w_d3c_raw, stops_d3c = build_d3_squeeze_breakout(ohlcv_44, coins_18, allow_short=False)
    w_d3d_raw, stops_d3d = build_d3_squeeze_breakout(ohlcv_44, coins_18, allow_short=True)

    candidates: dict[str, tuple[pd.DataFrame, dict[str, pd.DataFrame] | None]] = {
        "REF_BTC_Hold": (w_btc, None),
        "REF_V5_Prod": (w_v5, stops_v5),
        "REF_CS50_Prod": (w_cs50, None),
        "D1a_Maj_SlowLong": (w_d1a, None),
        "D1b_Maj_TurtleLng": (w_d1b, None),
        "D1c_Maj_AsymLS": (w_d1c, None),
        "D1d_BTCETH_TurtL": (w_d1d, None),
        "D2a_Top5_MomCash": (w_d2a, None),
        "D2b_Top8_MomCash": (w_d2b, None),
        "D2c_Top6_Pure4Csh": (w_d2c, None),
        "D3a_Sqz_Maj_Long": (w_d3a_raw.reindex(columns=coins_44, fill_value=0.0), stops_d3a),
        "D3b_Sqz_Maj_LS": (w_d3b_raw.reindex(columns=coins_44, fill_value=0.0), stops_d3b),
        "D3c_Sqz_18_Long": (w_d3c_raw.reindex(columns=coins_44, fill_value=0.0), stops_d3c),
        "D3d_Sqz_18_LS": (w_d3d_raw.reindex(columns=coins_44, fill_value=0.0), stops_d3d),
    }

    eq_maker: dict[str, pd.Series] = {}

    for clbl in ("Maker", "Taker"):
        bt_c = costs[clbl]
        print(f"\n=== 36-Month Standalone Horse Race [{clbl}] (p vs REF_V5_Prod) ===")
        print(
            f"  {'Strategy':<18} | {'Y0(23-24)':>12} | {'Y1(24-25)':>12} | {'Y2(25-26)':>12} | "
            f"{'36mCum':>8} {'CAGR':>6} {'Sh':>5} {'DD':>5} {'Cal':>5} {'TO':>4} "
            f"{'PosQ':>5} {'WrstQ':>6} {'cCS':>5} {'p(>V5)':>6}"
        )
        print("  " + "-" * 130)

        # Precompute CS50 and V5 reference curves for correlation & bootstrap
        _, res_cs = eval_mn("REF_CS50_Prod", ohlcv_44, w_cs50, bt_c, f36, cons_44)
        _, res_v5 = eval_mn(
            "REF_V5_Prod", ohlcv_44, w_v5, bt_c, f36, cons_44, stop_levels=stops_v5
        )
        cs_dret = res_cs.equity_curve.iloc[WARMUP:].resample("1D").last().pct_change().dropna()
        v5_eq = res_v5.equity_curve

        for name, (w_mat, stp) in candidates.items():
            st, res = eval_mn(name, ohlcv_44, w_mat, bt_c, f36, cons_44, stop_levels=stp)
            eq = res.equity_curve
            if clbl == "Maker":
                eq_maker[name] = eq
            y0 = slice_metrics(eq, WARMUP, mid_y0, "Y0")
            y1 = slice_metrics(eq, mid_y0, mid_y1, "Y1")
            y2 = slice_metrics(eq, mid_y1, None, "Y2")
            cagr, cal = annual_cagr_calmar(eq, st, warmup=WARMUP)
            pos_q, wrst_q = eval_quarter_stats(eq, n_q=12, warmup=WARMUP)
            dret = eq.iloc[WARMUP:].resample("1D").last().pct_change().dropna()
            c_cs = float(dret.corr(cs_dret))
            if name == "REF_V5_Prod":
                p_str = "  ref "
            else:
                bt_d = block_bootstrap_sharpe_ci(eq, ref_eq=v5_eq, warmup=WARMUP)
                p_str = f"{bt_d['p_diff_le_zero']:6.3f}"
            print(
                f"  {name:<18} | "
                f"{y0.ret_pct:+5.1f}%/{y0.sharpe:4.2f} | "
                f"{y1.ret_pct:+5.1f}%/{y1.sharpe:4.2f} | "
                f"{y2.ret_pct:+5.1f}%/{y2.sharpe:4.2f} | "
                f"{st.ret:+7.1f}% {cagr:+5.1f}% {st.sharpe:5.2f} {st.max_dd:4.1f}% "
                f"{cal:5.2f} {st.turnover:4.0f} {pos_q:>2}/12 {wrst_q:+5.1f}% "
                f"{c_cs:+5.2f} {p_str}"
            )

    # --- Portfolio Complementarity: 25% Trend + 75% CS50 [Maker] ---
    print("\n=== Portfolio Blend Test: 25% Trend Engine + 75% CS-Neutral 50 (36m Maker) ===")
    print(
        f"  {'Blend (25/75)':<22} | {'Y0(23-24)':>12} | {'Y1(24-25)':>12} | {'Y2(25-26)':>12} | "
        f"{'36mCum':>8} {'CAGR':>6} {'Sh':>5} {'DD':>5} {'Cal':>5} {'PosQ':>5} {'p(>CS)':>6}"
    )
    print("  " + "-" * 114)
    bt_m = costs["Maker"]
    cs_eq_m = eq_maker["REF_CS50_Prod"]
    for name in (
        "REF_CS50_Prod",
        "REF_V5_Prod",
        "REF_BTC_Hold",
        "D1a_Maj_SlowLong",
        "D1b_Maj_TurtleLng",
        "D1c_Maj_AsymLS",
        "D1d_BTCETH_TurtL",
        "D2a_Top5_MomCash",
        "D2b_Top8_MomCash",
        "D2c_Top6_Pure4Csh",
        "D3a_Sqz_Maj_Long",
        "D3b_Sqz_Maj_LS",
        "D3c_Sqz_18_Long",
    ):
        if name == "REF_CS50_Prod":
            wb = w_cs50
            stp = None
            lbl = "100% CS50 (Base)"
        else:
            w_tr, stp = candidates[name]
            wb = 0.25 * w_tr + 0.75 * w_cs50
            lbl = f"25% {name[:17]}"
        st, res = eval_mn(lbl, ohlcv_44, wb, bt_m, f36, cons_44, stop_levels=stp)
        eq = res.equity_curve
        y0 = slice_metrics(eq, WARMUP, mid_y0, "Y0")
        y1 = slice_metrics(eq, mid_y0, mid_y1, "Y1")
        y2 = slice_metrics(eq, mid_y1, None, "Y2")
        cagr, cal = annual_cagr_calmar(eq, st, warmup=WARMUP)
        pos_q, _ = eval_quarter_stats(eq, n_q=12, warmup=WARMUP)
        if name == "REF_CS50_Prod":
            p_str = "  ref "
        else:
            bt_d = block_bootstrap_sharpe_ci(eq, ref_eq=cs_eq_m, warmup=WARMUP)
            p_str = f"{bt_d['p_diff_le_zero']:6.3f}"
        print(
            f"  {lbl:<22} | "
            f"{y0.ret_pct:+5.1f}%/{y0.sharpe:4.2f} | "
            f"{y1.ret_pct:+5.1f}%/{y1.sharpe:4.2f} | "
            f"{y2.ret_pct:+5.1f}%/{y2.sharpe:4.2f} | "
            f"{st.ret:+7.1f}% {cagr:+5.1f}% {st.sharpe:5.2f} {st.max_dd:4.1f}% "
            f"{cal:5.2f} {pos_q:>2}/12 {p_str}"
        )


if __name__ == "__main__":
    main()
