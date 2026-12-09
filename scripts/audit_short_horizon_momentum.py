"""Strict zero-lookahead empirical audit of short-horizon momentum chasing ("追涨杀跌").

Tests 5 structurally distinct short-horizon momentum hypotheses (15m to 24h) across
real Binance Vision data (12m 15m on 5 majors = 35,040 bars/coin; 36m 1h on 44 coins
= 26,304 bars/coin; 12m 15m/1h real CVD + OI on 5 majors / 18 coins):

- H1 (Wide-Exit 15m Breakout): Keep fast 15m Donchian+ROC entry, widen trailing stop
  from 0.55% -> 1.5% / 2.5% / 4.0% / ATR-trail to cut turnover from ~4200x to ~150-600x.
- H2 (15m Impulse-Candle Breakout): Chase ONLY high-conviction impulse bars
  (|ret_4b| > k*ATR + Vol > 1.8x), testing Long+Short, Long-Only (追涨), Short-Only (杀跌),
  and fixed hold (4h/8h/12h) vs trailing stop.
- H3 (Short-Horizon Cross-Sectional 追涨杀跌 vs 反杀, 36m 1h, 44 Coins):
  Head-to-head Momentum Chasing (+score) vs Contrarian Fade (-score) at 4h / 8h / 12h / 24h
  horizons — BOTH Market-Neutral (Top5 - Bot5) AND Long-Only Top5.
- H4 (Microstructure-Confirmed 15m Chasing, 12m 5 Majors):
  Require real positive/negative `cvd_usd` (taker buy imbalance) + expanding
  `sum_open_interest` on 15m impulse/breakout entries.
- H5 (Macro-Aligned 15m Chasing, 12m 5 Majors):
  Only chase 15m up-breakouts when BTC 7d trend is UP, and down-breakouts when BTC 7d is DOWN.

All `src/` files remain untouched.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from quant.backtest.futures_engine import (
    FuturesBacktestConfig,
    run_futures_portfolio_backtest,
    verify_extension_invariance,
    verify_zero_lookahead,
)
from quant.strategies.cs_neutral import neutralize_weights

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from audit_cs_factor_weights_2yr import annual_cagr_calmar, stitch_two_years  # noqa: E402
from audit_cs_purified_50 import slice_metrics  # noqa: E402
from audit_derivatives_alpha import make_cost_configs  # noqa: E402
from audit_market_neutral_alphas import eval_mn  # noqa: E402
from verify_cs_neutral_2025_oos import load_constraints_map, load_vision_dir  # noqa: E402

DIR_2024 = Path("data/raw/binance_vision_2024")
DIR_2025 = Path("data/raw/binance_vision_2025")
DIR_2026 = Path("data/raw/binance_vision")

MAJORS_5 = ("BTC", "ETH", "SOL", "BNB", "XRP")
WARMUP_15M = 200
WARMUP_1H = 240


def _atr(df: pd.DataFrame, period: int = 24) -> np.ndarray:
    hi = df["high"].astype(float)
    lo = df["low"].astype(float)
    pc = df["close"].astype(float).shift(1)
    tr = pd.concat([hi - lo, (hi - pc).abs(), (lo - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean().to_numpy(dtype=float)


# =============================================================================
# H1, H2, H4, H5: 15-Minute Short-Horizon Momentum Chasers (Single-Coin -> 5-Major EW)
# =============================================================================


def build_15m_breakout_chaser(
    df: pd.DataFrame,
    coin: str,
    *,
    window: int = 24,
    roc_lag: int = 10,
    roc_min: float = 0.0030,
    trail_pct: float = 0.0055,
    trail_atr_mult: float = 0.0,
    cooldown: int = 1,
    side_mode: str = "both",  # "both" | "long" | "short"
    vol_mult: float = 0.0,
    require_cvd: bool = False,
    require_oi_up: bool = False,
    macro_dir: np.ndarray | None = None,
    max_hold: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Strictly causal 15m breakout momentum chaser with flexible exit/filter knobs."""
    closes = df["close"].astype(float)
    n = len(df)
    hi_prior = closes.shift(1).rolling(window).max().to_numpy(dtype=float)
    lo_prior = closes.shift(1).rolling(window).min().to_numpy(dtype=float)
    roc = (closes / closes.shift(roc_lag) - 1.0).to_numpy(dtype=float)
    width = (hi_prior - lo_prior) / np.maximum(closes.to_numpy(dtype=float), 1e-12)
    vol_ready = (width >= 0.0020) | (np.abs(roc) >= roc_min * 1.2)

    cl = closes.to_numpy(dtype=float)
    hi = df["high"].astype(float).to_numpy(dtype=float)
    lo = df["low"].astype(float).to_numpy(dtype=float)
    atr = _atr(df, period=24)

    if vol_mult > 0.0:
        v = df["volume"].astype(float)
        v_ok = (v >= vol_mult * v.rolling(96, min_periods=24).mean()).fillna(False).to_numpy()
    else:
        v_ok = np.ones(n, dtype=bool)

    if require_cvd and "cvd_usd" in df.columns:
        cvd4 = df["cvd_usd"].astype(float).rolling(4, min_periods=1).sum().fillna(0.0).to_numpy()
    else:
        cvd4 = None

    if require_oi_up and "sum_open_interest" in df.columns:
        oi = df["sum_open_interest"].astype(float).ffill()
        oi_up = (oi.pct_change(4).fillna(0.0) > 0.001).to_numpy()
    else:
        oi_up = np.ones(n, dtype=bool)

    w = np.zeros(n, dtype=float)
    sl = np.full(n + 1, np.nan, dtype=float)
    ss = np.full(n + 1, np.nan, dtype=float)
    pos, peak, ent_t, blocked_until = 0, 0.0, 0, -1
    trades = 0

    for t in range(1, n):
        # 1. Check intrabar stop / close-bar trail / max_hold
        stopped = (pos > 0 and np.isfinite(sl[t]) and lo[t] <= sl[t]) or (
            pos < 0 and np.isfinite(ss[t]) and hi[t] >= ss[t]
        )
        timed_out = pos != 0 and max_hold > 0 and (t - ent_t) >= max_hold
        if stopped or timed_out:
            pos, peak = 0, 0.0
            blocked_until = t + cooldown
        elif pos > 0:
            peak = max(peak, hi[t])
        elif pos < 0:
            peak = min(peak, lo[t])

        # 2. Entry check when flat
        if pos == 0 and t >= WARMUP_15M and t >= blocked_until and vol_ready[t] and v_ok[t] and oi_up[t]:
            can_l = side_mode in ("both", "long") and (macro_dir is None or macro_dir[t] >= 0)
            can_s = side_mode in ("both", "short") and (macro_dir is None or macro_dir[t] <= 0)
            cvd_l = cvd4 is None or cvd4[t] > 0.0
            cvd_s = cvd4 is None or cvd4[t] < 0.0

            if can_l and cvd_l and np.isfinite(hi_prior[t]) and cl[t] > hi_prior[t] and roc[t] >= roc_min:
                pos, peak, ent_t = 1, hi[t], t
                trades += 1
            elif can_s and cvd_s and np.isfinite(lo_prior[t]) and cl[t] < lo_prior[t] and roc[t] <= -roc_min:
                pos, peak, ent_t = -1, lo[t], t
                trades += 1

        w[t] = float(pos)
        if pos > 0:
            if trail_atr_mult > 0.0 and np.isfinite(atr[t]):
                sl[t + 1] = peak - trail_atr_mult * atr[t]
            else:
                sl[t + 1] = peak * (1.0 - trail_pct)
        elif pos < 0:
            if trail_atr_mult > 0.0 and np.isfinite(atr[t]):
                ss[t + 1] = peak + trail_atr_mult * atr[t]
            else:
                ss[t + 1] = peak * (1.0 + trail_pct)

    return (
        pd.DataFrame(w, index=df.index, columns=[coin]),
        pd.DataFrame({"long": sl[:n], "short": ss[:n]}, index=df.index),
        trades,
    )


def build_15m_impulse_chaser(
    df: pd.DataFrame,
    coin: str,
    *,
    impulse_bars: int = 4,  # 1h return impulse
    k_atr: float = 2.2,
    vol_mult: float = 1.8,
    hold_bars: int = 16,  # 4h hold
    stop_atr: float = 2.5,
    side_mode: str = "both",  # "both" | "long" | "short"
    invert: bool = False,  # True -> fade impulse instead of chasing!
    require_cvd: bool = False,
    require_oi_up: bool = False,
    macro_dir: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Chase (or fade) high-conviction impulse candles (|ret_impulse| > k*ATR + volume surge)."""
    cl = df["close"].astype(float).to_numpy(dtype=float)
    hi = df["high"].astype(float).to_numpy(dtype=float)
    lo = df["low"].astype(float).to_numpy(dtype=float)
    n = len(df)
    atr = _atr(df, period=24)
    ret_imp = df["close"].astype(float).diff(impulse_bars).to_numpy(dtype=float)

    v = df["volume"].astype(float)
    v_sum = v.rolling(impulse_bars, min_periods=1).sum()
    v_base = v.rolling(96, min_periods=24).mean() * float(impulse_bars)
    v_ok = (v_sum >= vol_mult * v_base).fillna(False).to_numpy()

    cvd_s = (
        df["cvd_usd"].astype(float).rolling(impulse_bars, min_periods=1).sum().fillna(0.0).to_numpy()
        if (require_cvd and "cvd_usd" in df.columns)
        else None
    )
    if require_oi_up and "sum_open_interest" in df.columns:
        oi = df["sum_open_interest"].astype(float).ffill()
        oi_ok = (oi.pct_change(impulse_bars).fillna(0.0) > 0.001).to_numpy()
    else:
        oi_ok = np.ones(n, dtype=bool)

    w = np.zeros(n, dtype=float)
    sl = np.full(n + 1, np.nan, dtype=float)
    ss = np.full(n + 1, np.nan, dtype=float)
    pos, peak, ent_t, blocked_until = 0, 0.0, 0, -1
    trades = 0

    for t in range(1, n):
        stopped = (pos > 0 and np.isfinite(sl[t]) and lo[t] <= sl[t]) or (
            pos < 0 and np.isfinite(ss[t]) and hi[t] >= ss[t]
        )
        expired = pos != 0 and (t - ent_t) >= hold_bars
        if stopped or expired:
            pos, peak = 0, 0.0
            blocked_until = t + 2
        elif pos > 0:
            peak = max(peak, hi[t])
        elif pos < 0:
            peak = min(peak, lo[t])

        if pos == 0 and t >= WARMUP_15M and t >= blocked_until and v_ok[t] and oi_ok[t]:
            if np.isfinite(atr[t]) and atr[t] > 0.0 and np.isfinite(ret_imp[t]):
                imp_z = ret_imp[t] / (atr[t] * math.sqrt(float(impulse_bars)))
                raw_side = 1 if imp_z >= k_atr else (-1 if imp_z <= -k_atr else 0)
                if raw_side != 0:
                    if cvd_s is not None and (raw_side * cvd_s[t] <= 0.0):
                        raw_side = 0
                if raw_side != 0:
                    sig_side = -raw_side if invert else raw_side
                    if side_mode == "long" and sig_side < 0:
                        sig_side = 0
                    elif side_mode == "short" and sig_side > 0:
                        sig_side = 0
                    if macro_dir is not None and sig_side != 0 and (sig_side * macro_dir[t] < 0):
                        sig_side = 0
                    if sig_side != 0:
                        pos = sig_side
                        peak = hi[t] if pos > 0 else lo[t]
                        ent_t = t
                        trades += 1

        w[t] = float(pos)
        if pos > 0 and np.isfinite(atr[t]):
            sl[t + 1] = peak - stop_atr * atr[t]
        elif pos < 0 and np.isfinite(atr[t]):
            ss[t + 1] = peak + stop_atr * atr[t]

    return (
        pd.DataFrame(w, index=df.index, columns=[coin]),
        pd.DataFrame({"long": sl[:n], "short": ss[:n]}, index=df.index),
        trades,
    )


def run_15m_experiments() -> None:
    print("=" * 116)
    print("PART 1: 15-MINUTE SHORT-HORIZON MOMENTUM CHASING (12m: 2025-12..2026-11, 5 Majors, 35,040 bars)")
    print("=" * 116)

    bars_15m: dict[str, pd.DataFrame] = {}
    fund_15m: dict[str, pd.Series] = {}
    for c in MAJORS_5:
        df = pd.read_parquet(DIR_2026 / f"{c}_15m_merged.parquet").sort_index()
        df.index = pd.to_datetime(df.index, utc=True)
        bars_15m[c] = df
        fp = DIR_2026 / f"{c}_funding.parquet"
        if fp.exists():
            fs = pd.read_parquet(fp)["rate"].sort_index()
            fs.index = pd.to_datetime(fs.index, utc=True).floor("15min")
            fund_15m[c] = fs.groupby(level=0).mean()

    # BTC 7-day (672 15m bars) vs 21-day (2016 15m bars) strictly causal macro direction
    btc_cl = bars_15m["BTC"]["close"].astype(float)
    btc_macro = np.sign(
        btc_cl.ewm(span=672, adjust=False).mean() - btc_cl.ewm(span=2016, adjust=False).mean()
    ).to_numpy(dtype=float)

    # Causality check on both 15m builders
    sub_btc = bars_15m["BTC"].iloc[:1200]
    assert verify_zero_lookahead(
        lambda d: build_15m_breakout_chaser(
            d["BTC"], "BTC", trail_atr_mult=3.0, require_cvd=True, require_oi_up=True
        )[0],
        {"BTC": sub_btc},
    )
    assert verify_extension_invariance(
        lambda d: build_15m_breakout_chaser(
            d["BTC"], "BTC", trail_atr_mult=3.0, require_cvd=True, require_oi_up=True
        )[0],
        {"BTC": sub_btc},
    )
    assert verify_zero_lookahead(
        lambda d: build_15m_impulse_chaser(
            d["BTC"], "BTC", k_atr=2.0, require_cvd=True, require_oi_up=True
        )[0],
        {"BTC": sub_btc},
    )
    assert verify_extension_invariance(
        lambda d: build_15m_impulse_chaser(
            d["BTC"], "BTC", k_atr=2.0, require_cvd=True, require_oi_up=True
        )[0],
        {"BTC": sub_btc},
    )
    print("  15m Builders Causality: verify_zero_lookahead=PASS, extension_invariance=PASS (<1e-12)")

    cons = load_constraints_map(list(MAJORS_5))
    costs_15m = make_cost_configs(96)
    bt_zero = FuturesBacktestConfig(
        initial_capital=10_000.0,
        taker_fee=0.0,
        slippage=0.0,
        alt_slippage_mult=1.0,
        vol_slippage_k=0.0,
        execution_delay_bps=0.0,
        funding_rate_8h=0.0,
        dynamic_funding=False,
        bars_per_day=96,
    )
    bt_maker = costs_15m["Maker"]
    bt_taker = costs_15m["Taker"]
    ohlcv_15m = {c: bars_15m[c][["open", "high", "low", "close", "volume"]].copy() for c in MAJORS_5}

    def _eval_15m_suite(title: str, specs: list[tuple[str, object]]) -> None:
        print(f"\n--- {title} [5-Major Equal-Weight, 1x Lev] ---")
        print(
            f"  {'Variant':<30} | {'ZeroRet':>8} {'ZSh':>5} | "
            f"{'MakRet':>8} {'MSh':>5} {'MDD':>5} | "
            f"{'TakRet':>8} {'TSh':>5} | {'Trades':>6} {'TO':>6} {'Edge/Tr':>8}"
        )
        print("  " + "-" * 112)
        for lbl, fn in specs:
            w_cols = {}
            s_map = {}
            tot_tr = 0
            for c in MAJORS_5:
                wc, sc, ntr = fn(bars_15m[c], c)
                w_cols[c] = wc[c] / float(len(MAJORS_5))
                s_map[c] = sc
                tot_tr += ntr
            w_p = pd.DataFrame(w_cols)
            r0 = run_futures_portfolio_backtest(ohlcv_15m, w_p, bt_zero, stop_levels=s_map)
            rm = run_futures_portfolio_backtest(
                ohlcv_15m, w_p, bt_maker, funding_map=fund_15m, stop_levels=s_map, constraints=cons
            )
            rt = run_futures_portfolio_backtest(
                ohlcv_15m, w_p, bt_taker, funding_map=fund_15m, stop_levels=s_map, constraints=cons
            )
            # Net Maker return per single-coin trade (in bps of leg notional)
            leg_bps = (rm.metrics.total_return * 1e4 * len(MAJORS_5)) / max(tot_tr, 1)
            print(
                f"  {lbl:<30} | {r0.metrics.total_return:+7.1%} {r0.metrics.sharpe_ratio:5.2f} | "
                f"{rm.metrics.total_return:+7.1%} {rm.metrics.sharpe_ratio:5.2f} "
                f"{rm.metrics.max_drawdown:5.1%} | "
                f"{rt.metrics.total_return:+7.1%} {rt.metrics.sharpe_ratio:5.2f} | "
                f"{tot_tr:6d} {rm.metrics.total_turnover:5.0f}x {leg_bps:+7.1f}bp"
            )

    # H1: Wide-Exit 15m Donchian Breakout (fixing the 0.55% tight-stop churn)
    _eval_15m_suite(
        "H1 + H4 + H5: 15m Breakout Chasing (Wide Trail, Vol/CVD/OI, Macro-Aligned)",
        [
            ("H1_Base (win24, trail0.55%)", lambda d, c: build_15m_breakout_chaser(d, c, window=24, trail_pct=0.0055)),
            ("H1_Wide (win24, trail1.5%)", lambda d, c: build_15m_breakout_chaser(d, c, window=24, trail_pct=0.015, cooldown=4)),
            ("H1_Wide (win48, trail2.5%)", lambda d, c: build_15m_breakout_chaser(d, c, window=48, roc_min=0.005, trail_pct=0.025, cooldown=8)),
            ("H1_Wide (win96, trail4.0%)", lambda d, c: build_15m_breakout_chaser(d, c, window=96, roc_min=0.008, trail_pct=0.040, cooldown=16)),
            ("H1_ATR  (win48, 4xATR)", lambda d, c: build_15m_breakout_chaser(d, c, window=48, roc_min=0.005, trail_atr_mult=4.0, cooldown=8)),
            ("H1_ATR  (win96, 5xATR)", lambda d, c: build_15m_breakout_chaser(d, c, window=96, roc_min=0.008, trail_atr_mult=5.0, cooldown=16)),
            ("H1_LongOnly (win96, 4xATR)", lambda d, c: build_15m_breakout_chaser(d, c, window=96, roc_min=0.008, trail_atr_mult=4.0, cooldown=16, side_mode="long")),
            ("H1_ShortOnly (win96, 4xATR)", lambda d, c: build_15m_breakout_chaser(d, c, window=96, roc_min=0.008, trail_atr_mult=4.0, cooldown=16, side_mode="short")),
            ("H4_Brk+Vol1.8x (win48,4ATR)", lambda d, c: build_15m_breakout_chaser(d, c, window=48, roc_min=0.005, trail_atr_mult=4.0, cooldown=8, vol_mult=1.8)),
            ("H4_Brk+CVD+OI  (win48,4ATR)", lambda d, c: build_15m_breakout_chaser(d, c, window=48, roc_min=0.005, trail_atr_mult=4.0, cooldown=8, require_cvd=True, require_oi_up=True)),
            ("H5_Brk+Macro   (win48,4ATR)", lambda d, c: build_15m_breakout_chaser(d, c, window=48, roc_min=0.005, trail_atr_mult=4.0, cooldown=8, macro_dir=btc_macro)),
            ("H5_Brk+Macro+CVDOI(w96,5ATR)", lambda d, c: build_15m_breakout_chaser(d, c, window=96, roc_min=0.008, trail_atr_mult=5.0, cooldown=16, require_cvd=True, require_oi_up=True, macro_dir=btc_macro)),
        ],
    )

    # H2: 15m High-Conviction Impulse Chasing vs Contrarian Fading
    _eval_15m_suite(
        "H2: 15m Impulse-Candle Chasing (追涨杀跌) vs Contrarian Fade (反向反杀)",
        [
            ("H2_Chase_4h (1h imp, 2ATR)", lambda d, c: build_15m_impulse_chaser(d, c, impulse_bars=4, k_atr=2.0, vol_mult=1.8, hold_bars=16, stop_atr=2.5)),
            ("H2_Chase_12h (1h imp, 2ATR)", lambda d, c: build_15m_impulse_chaser(d, c, impulse_bars=4, k_atr=2.0, vol_mult=1.8, hold_bars=48, stop_atr=3.5)),
            ("H2_Chase_24h (2h imp, 2.5A)", lambda d, c: build_15m_impulse_chaser(d, c, impulse_bars=8, k_atr=2.5, vol_mult=2.0, hold_bars=96, stop_atr=4.0)),
            ("H2_Chase_LongOnly (12h)", lambda d, c: build_15m_impulse_chaser(d, c, impulse_bars=4, k_atr=2.0, vol_mult=1.8, hold_bars=48, stop_atr=3.5, side_mode="long")),
            ("H2_Chase_ShortOnly (12h)", lambda d, c: build_15m_impulse_chaser(d, c, impulse_bars=4, k_atr=2.0, vol_mult=1.8, hold_bars=48, stop_atr=3.5, side_mode="short")),
            ("H2_Chase+CVD+OI (12h)", lambda d, c: build_15m_impulse_chaser(d, c, impulse_bars=4, k_atr=2.0, vol_mult=1.8, hold_bars=48, stop_atr=3.5, require_cvd=True, require_oi_up=True)),
            ("H2_Chase+Macro (12h)", lambda d, c: build_15m_impulse_chaser(d, c, impulse_bars=4, k_atr=2.0, vol_mult=1.8, hold_bars=48, stop_atr=3.5, macro_dir=btc_macro)),
            ("CTRL_Fade_4h  (反向反杀)", lambda d, c: build_15m_impulse_chaser(d, c, impulse_bars=4, k_atr=2.0, vol_mult=1.8, hold_bars=16, stop_atr=2.5, invert=True)),
            ("CTRL_Fade_12h (反向反杀)", lambda d, c: build_15m_impulse_chaser(d, c, impulse_bars=4, k_atr=2.0, vol_mult=1.8, hold_bars=48, stop_atr=3.5, invert=True)),
        ],
    )


# =============================================================================
# H3: Short-Horizon Cross-Sectional Chasing vs Fading (36m 1h, 44 Coins)
# =============================================================================


def build_cs_short_horizon(
    closes: pd.DataFrame,
    *,
    lookback_h: int = 8,
    rebal_h: int = 8,
    top_k: int = 5,
    mode: str = "mn",  # "mn" (Long TopK / Short BotK) | "long_only"
    sign: float = 1.0,  # +1.0 = Chase Winners/Short Losers; -1.0 = Fade Winners/Buy Losers
) -> pd.DataFrame:
    """Strictly causal short-horizon cross-sectional chasing (+1) vs fading (-1)."""
    rets = closes.pct_change()
    dvol = rets.ewm(span=48, min_periods=24, adjust=False).std().clip(lower=1e-4) * math.sqrt(24.0)
    score = (closes.pct_change(lookback_h) / (dvol * math.sqrt(float(lookback_h) / 24.0))) * sign

    sc_np = score.to_numpy(dtype=float)
    n_rows, n_cols = sc_np.shape
    epoch = pd.Timestamp("1970-01-01", tz=closes.index.tz)
    epoch_h = ((closes.index - epoch) // pd.Timedelta(hours=1)).to_numpy(dtype=np.int64)

    out = np.zeros((n_rows, n_cols), dtype=float)
    cur = np.zeros(n_cols, dtype=float)
    for t in range(WARMUP_1H, n_rows):
        if int(epoch_h[t]) % rebal_h == 0:
            row = sc_np[t]
            valid = np.where(np.isfinite(row))[0]
            if len(valid) >= 2 * top_k:
                order = valid[np.argsort(row[valid])[::-1]]
                raw = np.zeros(n_cols, dtype=float)
                if mode == "mn":
                    raw[order[:top_k]] = 1.0
                    raw[order[-top_k:]] = -1.0
                    cur = neutralize_weights(raw, gross_target=1.0, max_single=0.15)
                else:
                    raw[order[:top_k]] = 1.0 / float(top_k)
                    cur = raw
        out[t] = cur
    return pd.DataFrame(out, index=closes.index, columns=closes.columns)


def run_h3_cs_36m() -> None:
    print("\n" + "=" * 116)
    print("PART 2 (H3): SHORT-HORIZON CROSS-SECTIONAL 追涨杀跌 vs 反向抄底摸顶 (36m 1h, 44 Coins)")
    print("=" * 116)

    c0, _, v0, f0 = load_vision_dir(DIR_2024)
    c1, _, v1, f1 = load_vision_dir(DIR_2025)
    c2, _, v2, f2 = load_vision_dir(DIR_2026)
    coins = sorted(set(c0) & set(c1) & set(c2))
    n0, n1 = len(v0[coins[0]]), len(v1[coins[0]])
    v36, f36 = stitch_two_years(v0, f0, v1, f1, coins)
    v36, f36 = stitch_two_years(v36, f36, v2, f2, coins)
    ohlcv = {c: v36[c][["open", "high", "low", "close", "volume"]].copy() for c in coins}
    closes = pd.DataFrame({c: ohlcv[c]["close"] for c in coins}).sort_index().ffill()
    cons = load_constraints_map(coins)
    costs = make_cost_configs(24)
    bt_zero = FuturesBacktestConfig(
        initial_capital=10_000.0,
        taker_fee=0.0,
        slippage=0.0,
        alt_slippage_mult=1.0,
        vol_slippage_k=0.0,
        execution_delay_bps=0.0,
        funding_rate_8h=0.0,
        dynamic_funding=False,
        bars_per_day=24,
    )

    # Causality check
    sub_o = {c: ohlcv[c].iloc[:600] for c in coins}
    assert verify_zero_lookahead(
        lambda d: build_cs_short_horizon(
            pd.DataFrame({c: d[c]["close"] for c in coins}).sort_index().ffill(),
            lookback_h=8,
            rebal_h=8,
        ),
        sub_o,
    )
    print("  H3 CS Short-Horizon Causality: verify_zero_lookahead=PASS")

    print(
        f"\n  {'Variant':<26} | {'Zero36m':>8} {'ZSh':>5} | "
        f"{'Y0(Mak)':>8} {'Y1(Mak)':>8} {'Y2(Mak)':>8} | "
        f"{'Mak36m':>8} {'MSh':>5} {'MDD':>5} | {'Tak36m':>8} {'TSh':>5} | {'TO':>5}"
    )
    print("  " + "-" * 124)

    variants = [
        ("CS_Chase_4h  (MN, 追涨杀跌)", 4, 4, "mn", 1.0),
        ("CS_Chase_8h  (MN, 追涨杀跌)", 8, 8, "mn", 1.0),
        ("CS_Chase_12h (MN, 追涨杀跌)", 12, 12, "mn", 1.0),
        ("CS_Chase_24h (MN, 追涨杀跌)", 24, 24, "mn", 1.0),
        ("CS_Chase_72h (MN, 追涨杀跌)", 72, 72, "mn", 1.0),
        ("CS_Fade_4h   (MN, 反向反杀)", 4, 4, "mn", -1.0),
        ("CS_Fade_8h   (MN, 反向反杀)", 8, 8, "mn", -1.0),
        ("CS_Fade_12h  (MN, 反向反杀)", 12, 12, "mn", -1.0),
        ("CS_Fade_24h  (MN, 反向反杀)", 24, 24, "mn", -1.0),
        ("CS_Fade_72h  (MN, 反向反杀)", 72, 72, "mn", -1.0),
        ("CS_LongTop5_8h  (单边追强)", 8, 8, "long_only", 1.0),
        ("CS_LongTop5_24h (单边追强)", 24, 24, "long_only", 1.0),
    ]
    for lbl, lb, rb, mode, sgn in variants:
        w = build_cs_short_horizon(closes, lookback_h=lb, rebal_h=rb, top_k=5, mode=mode, sign=sgn)
        st0, _ = eval_mn(lbl, ohlcv, w, bt_zero, f36, cons)
        stm, rm = eval_mn(lbl, ohlcv, w, costs["Maker"], f36, cons)
        stt, _ = eval_mn(lbl, ohlcv, w, costs["Taker"], f36, cons)
        y0 = slice_metrics(rm.equity_curve, WARMUP_1H, n0, "Y0")
        y1 = slice_metrics(rm.equity_curve, n0, n0 + n1, "Y1")
        y2 = slice_metrics(rm.equity_curve, n0 + n1, None, "Y2")
        _ = annual_cagr_calmar(rm.equity_curve, stm, warmup=WARMUP_1H)
        print(
            f"  {lbl:<26} | {st0.ret:+7.1f}% {st0.sharpe:5.2f} | "
            f"{y0.ret_pct:+7.1f}% {y1.ret_pct:+7.1f}% {y2.ret_pct:+7.1f}% | "
            f"{stm.ret:+7.1f}% {stm.sharpe:5.2f} {stm.max_dd:4.1f}% | "
            f"{stt.ret:+7.1f}% {stt.sharpe:5.2f} | {stm.turnover:5.0f}"
        )


def main() -> None:
    run_15m_experiments()
    run_h3_cs_36m()


if __name__ == "__main__":
    main()
