"""Strict zero-lookahead empirical audit of Binance Futures derivative factors.

Evaluates 1 year of official Binance Vision USDS-M Futures archives for 5 majors
(`BTC`, `ETH`, `SOL`, `BNB`, `XRP`):
  - Phase 0: Univariate & cross-sectional factor IC audit (daily non-overlapping t-stats)
  - Track 1: 6 economically grounded low-turnover rule-based derivative strategies (1h)
             + V5 blend test on overlapping dates
  - Track 2: 5-fold Purged & Embargoed Walk-Forward Meta-Labeling (LogReg + Shallow GBDT)
             with real CVD, real Coin-OI, L/S ratios, and perp basis (1h & 15m)
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr

from quant.backtest.futures_engine import (
    FuturesBacktestConfig,
    FuturesBacktestResult,
    FuturesSymbolConstraints,
    run_futures_portfolio_backtest,
    verify_extension_invariance,
)
from quant.strategies.denoise import kalman_filter
from quant.strategies.futures_pro import FuturesProConfig, generate_futures_pro_weights

VISION_DIR = Path("data/raw/binance_vision")
FUTURES_DIR = Path("data/raw/futures")
COINS_5 = ["BTC", "ETH", "SOL", "BNB", "XRP"]
COINS_18 = [
    "BTC", "ETH", "SOL", "BNB", "DOGE", "XRP", "AVAX", "ARB",
    "LINK", "SUI", "AAVE", "NEAR", "UNI", "LTC", "ADA", "APT", "OP", "DOT",
]

MUTABLE_DERIV_COLS = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "trade_count",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "cvd_usd",
    "taker_buy_ratio",
    "premium_open",
    "premium_high",
    "premium_low",
    "premium_close",
    "sum_open_interest",
    "sum_open_interest_value",
    "count_toptrader_long_short_ratio",
    "sum_toptrader_long_short_ratio",
    "count_long_short_ratio",
    "sum_taker_long_short_vol_ratio",
)

FEATURE_NAMES = [
    "cvd_norm_1b",
    "cvd_norm_4b",
    "cvd_z_24b",
    "cvd_price_div",
    "taker_buy_imbal",
    "coin_oi_chg_4b",
    "coin_oi_chg_24b",
    "coin_oi_z_72b",
    "oi_price_quad",
    "premium_z_72b",
    "premium_diff_12b",
    "top_pos_ls_z",
    "global_ls_z",
    "smart_vs_retail_ls",
    "taker_ls_z",
    "crowding_score",
    "btc_ret_4b",
    "btc_cvd_z_24b",
]


def load_vision_universe(tf: str, coins: list[str] = COINS_5) -> dict[str, pd.DataFrame]:
    raw: dict[str, pd.DataFrame] = {}
    for coin in coins:
        path = VISION_DIR / f"{coin}_{tf}_merged.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        df.index = pd.to_datetime(df.index, utc=True)
        raw[coin] = df.sort_index()
    if not raw:
        return {}
    start_ts = max(df.index[0] for df in raw.values())
    end_ts = min(df.index[-1] for df in raw.values())
    return {
        c: df[(df.index >= start_ts) & (df.index <= end_ts)].copy()
        for c, df in raw.items()
    }


def load_futures_universe(coins: list[str], tf: str) -> dict[str, pd.DataFrame]:
    raw: dict[str, pd.DataFrame] = {}
    for coin in coins:
        path = FUTURES_DIR / f"binance_{coin}_USDT_USDT_{tf}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        df.index = pd.to_datetime(df.index, utc=True)
        raw[coin] = df.sort_index()
    if not raw:
        return {}
    start_ts = max(df.index[0] for df in raw.values())
    end_ts = min(df.index[-1] for df in raw.values())
    return {
        c: df[(df.index >= start_ts) & (df.index <= end_ts)].copy()
        for c, df in raw.items()
    }


def load_funding_and_constraints(
    coins: list[str],
) -> tuple[dict[str, pd.Series], dict[str, FuturesSymbolConstraints]]:
    funding_map: dict[str, pd.Series] = {}
    for coin in coins:
        vpath = VISION_DIR / f"{coin}_funding.parquet"
        fpath = FUTURES_DIR / f"binance_{coin}_USDT_USDT_funding.parquet"
        src = vpath if vpath.exists() else fpath
        if src.exists():
            fdf = pd.read_parquet(src)
            fdf.index = pd.to_datetime(fdf.index, utc=True)
            funding_map[coin] = fdf["rate"].sort_index()

    constraints: dict[str, FuturesSymbolConstraints] = {}
    cpath = FUTURES_DIR / "binance_usdtm_constraints.json"
    if cpath.exists():
        raw_c = json.loads(cpath.read_text(encoding="utf-8"))
        for coin in coins:
            item = raw_c.get(coin)
            if isinstance(item, dict):
                constraints[coin] = FuturesSymbolConstraints(**item)
    return funding_map, constraints


def align_causal_funding(
    funding_map: dict[str, pd.Series] | None,
    coins: list[str],
    idx: pd.DatetimeIndex,
    default_rate: float = 0.0001,
) -> dict[str, pd.Series]:
    """Align settled 8h funding rates onto `idx` strictly without future peeking."""
    out: dict[str, pd.Series] = {}
    end_ts = idx[-1]
    for coin in coins:
        ser = funding_map.get(coin) if funding_map else None
        if ser is None or ser.empty:
            out[coin] = pd.Series(default_rate, index=idx, dtype=float)
            continue
        s = ser.copy()
        s.index = pd.to_datetime(s.index, utc=True).floor("1min")
        s = s[s.index <= end_ts]
        s = s.loc[~s.index.duplicated(keep="last")].sort_index()
        aligned = s.reindex(idx.union(s.index)).sort_index().ffill().reindex(idx)
        out[coin] = aligned.fillna(default_rate).astype(float)
    return out


def make_cost_configs(bars_per_day: int) -> dict[str, FuturesBacktestConfig]:
    return {
        "Taker": FuturesBacktestConfig(
            initial_capital=10_000.0,
            taker_fee=0.0005,
            slippage=0.00025,
            alt_slippage_mult=1.2,
            vol_slippage_k=0.5,
            execution_delay_bps=1.0,
            dynamic_funding=False,
            max_gross_leverage=5.0,
            bars_per_day=bars_per_day,
        ),
        "Maker": FuturesBacktestConfig(
            initial_capital=10_000.0,
            taker_fee=0.0002,
            slippage=0.0001,
            alt_slippage_mult=1.1,
            vol_slippage_k=0.25,
            execution_delay_bps=0.5,
            dynamic_funding=False,
            max_gross_leverage=5.0,
            bars_per_day=bars_per_day,
        ),
    }


def verify_derivatives_zero_lookahead(
    signal_fn: Callable[[dict[str, pd.DataFrame]], pd.DataFrame],
    data_map: dict[str, pd.DataFrame],
    cutoff_ratio: float = 0.65,
) -> bool:
    """Mutate ALL OHLCV + derivative columns after cutoff and assert prefix invariance."""
    w_orig = signal_fn(data_map)
    n = len(w_orig)
    cutoff = max(10, int(n * cutoff_ratio))
    cutoff_ts = w_orig.index[cutoff]

    mut_map: dict[str, pd.DataFrame] = {}
    for idx_i, (sym, df) in enumerate(data_map.items()):
        m = df.copy()
        mask = m.index > cutoff_ts
        mult = 2.6 if idx_i % 2 == 0 else 0.35
        shift = 0.0025 if idx_i % 2 == 0 else -0.0025
        for col in MUTABLE_DERIV_COLS:
            if col not in m.columns:
                continue
            if col in ("premium_open", "premium_high", "premium_low", "premium_close"):
                m.loc[mask, col] = m.loc[mask, col] * -1.5 + shift
            elif col in ("cvd_usd",):
                m.loc[mask, col] = m.loc[mask, col] * -3.2
            elif col in ("taker_buy_ratio",):
                m.loc[mask, col] = 1.0 - m.loc[mask, col]
            elif pd.api.types.is_integer_dtype(m[col]):
                m.loc[mask, col] = (m.loc[mask, col] * mult).astype(m[col].dtype)
            else:
                m.loc[mask, col] = m.loc[mask, col] * mult
        mut_map[sym] = m

    w_mut = signal_fn(mut_map)
    pd.testing.assert_frame_equal(
        w_orig.iloc[: cutoff + 1],
        w_mut.iloc[: cutoff + 1],
        check_exact=False,
        rtol=1e-10,
        atol=1e-10,
    )
    return True


def _rolling_z(s: pd.Series, window: int, min_periods: int, std_floor: float) -> pd.Series:
    mean = s.rolling(window, min_periods=min_periods).mean()
    std = s.rolling(window, min_periods=min_periods).std(ddof=1).clip(lower=std_floor)
    return ((s - mean) / std).clip(-6.0, 6.0).fillna(0.0)


def _causal_atr_pct(df: pd.DataFrame, atr_win: int = 24) -> np.ndarray:
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    prev_c = np.roll(close, 1)
    prev_c[0] = close[0]
    tr = np.maximum(
        high - low,
        np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)),
    )
    atr = pd.Series(tr, index=df.index).ewm(alpha=1.0 / atr_win, min_periods=atr_win).mean()
    return (atr / np.maximum(close, 1e-12)).fillna(0.01).to_numpy(dtype=float)


def compute_causal_deriv_features(
    data_map: dict[str, pd.DataFrame],
    funding_raw: dict[str, pd.Series] | None = None,
) -> dict[str, pd.DataFrame]:
    """Compute strictly causal derivative + OHLCV factor table per coin."""
    coins = [c for c in COINS_5 if c in data_map]
    ref_idx = data_map[coins[0]].index
    fund_aligned = align_causal_funding(funding_raw, coins, ref_idx)

    out: dict[str, pd.DataFrame] = {}
    for coin in coins:
        df = data_map[coin].reindex(ref_idx)
        close = df["close"].ffill().clip(lower=1e-9)
        logp = np.log(close)
        ret_1b = logp.diff(1).fillna(0.0)
        ret_4b = logp.diff(4).fillna(0.0)
        atr_pct = pd.Series(_causal_atr_pct(df.ffill(), 24), index=ref_idx).clip(lower=1e-4)

        qv = df["quote_volume"].fillna(0.0).clip(lower=1e-9)
        cvd = df["cvd_usd"].fillna(0.0)
        cvd_norm_1b = (cvd / qv).clip(-1.0, 1.0)
        qv_4b = qv.rolling(4, min_periods=1).sum().clip(lower=1e-9)
        cvd_4b = cvd.rolling(4, min_periods=1).sum()
        cvd_norm_4b = (cvd_4b / qv_4b).clip(-1.0, 1.0)
        cvd_z_24b = _rolling_z(cvd_norm_1b, 24, 6, 1e-4)
        cvd_norm_4b_z = _rolling_z(cvd_norm_4b, 48, 12, 1e-4)
        ret_4b_z = _rolling_z(ret_4b, 48, 12, 1e-4)
        cvd_price_div = (cvd_norm_4b_z - ret_4b_z).clip(-6.0, 6.0)
        taker_buy_imbal = (df["taker_buy_ratio"].fillna(0.5) - 0.5).clip(-0.5, 0.5)

        # Contract/coin OI (never sum_open_interest_value) to avoid price contamination
        coin_oi = df["sum_open_interest"].ffill(limit=6)
        log_oi = np.log(coin_oi.clip(lower=1e-9))
        coin_oi_chg_4b = log_oi.diff(4).clip(-0.5, 0.5).fillna(0.0)
        coin_oi_chg_24b = log_oi.diff(24).clip(-1.0, 1.0).fillna(0.0)
        coin_oi_z_72b = _rolling_z(coin_oi_chg_4b, 72, 18, 1e-4)
        oi_price_quad = np.tanh(ret_4b / (2.0 * atr_pct)) * np.tanh(coin_oi_chg_4b / 0.01)

        prem = df["premium_close"].ffill(limit=4).fillna(0.0)
        premium_ema_8b = prem.ewm(span=8, min_periods=2).mean()
        premium_z_72b = _rolling_z(prem, 72, 18, 1e-5)
        premium_diff_12b = prem.diff(12).fillna(0.0) * 10_000.0  # bps change

        top_pos = np.log(df["sum_toptrader_long_short_ratio"].ffill(limit=6).clip(lower=1e-4))
        top_acc = np.log(df["count_toptrader_long_short_ratio"].ffill(limit=6).clip(lower=1e-4))
        glb_ls = np.log(df["count_long_short_ratio"].ffill(limit=6).clip(lower=1e-4))
        tkr_ls = np.log(df["sum_taker_long_short_vol_ratio"].ffill(limit=6).clip(lower=1e-4))

        top_pos_ls_z = _rolling_z(top_pos, 168, 36, 1e-4)
        top_acc_ls_z = _rolling_z(top_acc, 168, 36, 1e-4)
        global_ls_z = _rolling_z(glb_ls, 168, 36, 1e-4)
        smart_vs_retail_ls = _rolling_z(top_pos - glb_ls, 168, 36, 1e-4)
        taker_ls_z = _rolling_z(tkr_ls, 72, 18, 1e-4)

        fund_s = fund_aligned[coin]
        funding_z = _rolling_z(fund_s, 168, 24, 1e-5)
        crowding_score = 0.25 * (global_ls_z + premium_z_72b + coin_oi_z_72b + funding_z)

        vol = df["volume"].ffill().fillna(0.0)
        vol_ma_24 = vol.rolling(24, min_periods=6).mean().clip(lower=1e-9)
        vol_ratio = (vol / vol_ma_24).clip(0.0, 20.0).fillna(1.0)
        kal_level, kal_vel = kalman_filter(logp.to_numpy(dtype=float), q=1e-4, r=1e-3)
        vel_z = _rolling_z(pd.Series(kal_vel, index=ref_idx), 96, 24, 1e-6)
        resid = logp - pd.Series(kal_level, index=ref_idx)
        resid_z = _rolling_z(resid, 72, 24, 1e-6)

        feat_df = pd.DataFrame(
            {
                "close": close,
                "high": df["high"].ffill(),
                "low": df["low"].ffill(),
                "atr_pct": atr_pct,
                "ret_1b": ret_1b,
                "ret_4b": ret_4b,
                "vol_ratio": vol_ratio,
                "vel_z": vel_z,
                "resid_z": resid_z,
                "cvd_norm_1b": cvd_norm_1b,
                "cvd_norm_4b": cvd_norm_4b,
                "cvd_z_24b": cvd_z_24b,
                "cvd_price_div": cvd_price_div,
                "taker_buy_imbal": taker_buy_imbal,
                "coin_oi_chg_4b": coin_oi_chg_4b,
                "coin_oi_chg_24b": coin_oi_chg_24b,
                "coin_oi_z_72b": coin_oi_z_72b,
                "oi_price_quad": oi_price_quad,
                "premium_close": prem,
                "premium_ema_8b": premium_ema_8b,
                "premium_z_72b": premium_z_72b,
                "premium_diff_12b": premium_diff_12b,
                "top_pos_ls_z": top_pos_ls_z,
                "top_acc_ls_z": top_acc_ls_z,
                "global_ls_z": global_ls_z,
                "smart_vs_retail_ls": smart_vs_retail_ls,
                "taker_ls_z": taker_ls_z,
                "funding_settled": fund_s,
                "crowding_score": crowding_score,
            },
            index=ref_idx,
        )
        out[coin] = feat_df

    # Attach cross-coin BTC context cleanly (also strictly causal)
    btc_f = out["BTC"]
    for coin in coins:
        out[coin]["btc_ret_4b"] = btc_f["ret_4b"]
        out[coin]["btc_cvd_z_24b"] = btc_f["cvd_z_24b"]

    return out


# ---------------------------------------------------------------------------
# Phase 0: Univariate & Cross-Sectional Factor IC Audit
# ---------------------------------------------------------------------------


def _compute_factor_ic_stats(
    piv_f: pd.DataFrame, piv_y: pd.DataFrame, horizon: int
) -> tuple[float, float, float, float, float]:
    """Vectorized non-overlapping pooled Spearman IC, conservative t, XS IC/t, & Q5-Q1."""
    step = max(1, horizon)
    sub_f = piv_f.iloc[::step]
    sub_y = piv_y.iloc[::step]
    valid = sub_f.notna() & sub_y.notna()

    df = pd.DataFrame({"f": sub_f.where(valid).stack(), "y": sub_y.where(valid).stack()}).dropna()
    if len(df) < 100 or df["f"].std() < 1e-12 or df["y"].std() < 1e-12:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    pool_ic = float(spearmanr(df["f"], df["y"]).statistic)
    if not math.isfinite(pool_ic):
        pool_ic = 0.0
    n_ts = max(3, int((valid.sum(axis=1) > 0).sum()))
    pool_t = pool_ic * math.sqrt((n_ts - 2) / max(1e-9, 1.0 - pool_ic * pool_ic))

    # Vectorized row-wise rank correlation across coins -> daily mean IC & t-stat
    rf = sub_f.where(valid).rank(axis=1)
    ry = sub_y.where(valid).rank(axis=1)
    rf_c = rf.sub(rf.mean(axis=1), axis=0)
    ry_c = ry.sub(ry.mean(axis=1), axis=0)
    denom = np.sqrt((rf_c * rf_c).sum(axis=1) * (ry_c * ry_c).sum(axis=1))
    xs_bar = ((rf_c * ry_c).sum(axis=1) / denom.where(denom > 1e-12)).where(
        valid.sum(axis=1) >= 4
    )
    xs_d = xs_bar.resample("1D").mean().dropna()
    if len(xs_d) > 10:
        xs_ic = float(xs_d.mean())
        xs_t = float(xs_d.mean() / (xs_d.std(ddof=1) / math.sqrt(len(xs_d)) + 1e-12))
    else:
        xs_ic, xs_t = 0.0, 0.0

    q20 = df["f"].quantile(0.20)
    q80 = df["f"].quantile(0.80)
    q_spread_raw = float(df.loc[df["f"] >= q80, "y"].mean() - df.loc[df["f"] <= q20, "y"].mean())
    if not math.isfinite(q_spread_raw):
        q_spread_raw = 0.0
    return pool_ic, pool_t, xs_ic, xs_t, q_spread_raw


def run_phase0_ic_audit(
    tf: str,
    feats_map: dict[str, pd.DataFrame],
) -> None:
    horizons = [1, 4, 12, 24] if tf == "1h" else [1, 4, 16]
    bars_per_year = 8760.0 if tf == "1h" else 35040.0
    warmup = 200

    factor_cols = [
        "cvd_norm_1b",
        "cvd_norm_4b",
        "cvd_z_24b",
        "cvd_price_div",
        "taker_buy_imbal",
        "coin_oi_chg_4b",
        "coin_oi_chg_24b",
        "coin_oi_z_72b",
        "oi_price_quad",
        "premium_close",
        "premium_z_72b",
        "premium_diff_12b",
        "top_pos_ls_z",
        "top_acc_ls_z",
        "global_ls_z",
        "smart_vs_retail_ls",
        "taker_ls_z",
        "funding_settled",
        "crowding_score",
    ]

    coins = [c for c in COINS_5 if c in feats_map]
    panel_f = {
        col: pd.DataFrame({c: feats_map[c][col].iloc[warmup:] for c in coins})
        for col in factor_cols
    }
    fwd_panels = {
        h: pd.DataFrame(
            {
                c: (feats_map[c]["close"].shift(-h) / feats_map[c]["close"] - 1.0).iloc[warmup:]
                for c in coins
            }
        )
        for h in horizons
    }

    print(f"\n=== Phase 0: Non-Overlapping Factor IC Audit ({tf}, 5 Majors Pooled & XS) ===")
    print(
        f"{'Factor':<20} | {'Horiz':>5} | {'PoolIC':>7} | {'PoolT':>7} | "
        f"{'XS_IC':>7} | {'XS_T':>6} | {'Q5-Q1_Ann':>10}"
    )
    print("-" * 82)

    for col in factor_cols:
        best_line = ""
        best_abs_t = -1.0
        for h in horizons:
            ic, pt, xs_ic, xs_t, q_raw = _compute_factor_ic_stats(
                panel_f[col], fwd_panels[h], h
            )
            q_ann = q_raw * (bars_per_year / h)
            h_lbl = f"+{h}h" if tf == "1h" else f"+{h*15}m"
            line = (
                f"{col:<20} | {h_lbl:>5} | {ic:>+7.4f} | {pt:>+7.2f} | "
                f"{xs_ic:>+7.4f} | {xs_t:>+6.2f} | {q_ann:>+9.1%}"
            )
            if max(abs(pt), abs(xs_t)) > best_abs_t:
                best_abs_t = max(abs(pt), abs(xs_t))
                best_line = line
        print(best_line)


# ---------------------------------------------------------------------------
# Track 1: 6 Economically Grounded Rule-Based Derivatives Strategies (1h)
# ---------------------------------------------------------------------------


def _apply_gross_cap(w_df: pd.DataFrame, max_gross: float = 1.50) -> pd.DataFrame:
    gross = w_df.abs().sum(axis=1)
    excess = gross > max_gross
    if excess.any():
        w_df = w_df.copy()
        w_df.loc[excess] = w_df.loc[excess].div(gross.loc[excess], axis=0) * max_gross
    return w_df


def _inv_vol_size(atr_pct: float, target_w: float = 0.28) -> float:
    daily_vol = max(0.005, atr_pct * math.sqrt(24.0))
    return float(np.clip(target_w * (0.025 / daily_vol), 0.15, 0.40))


def build_d1a_crowding_fade(
    data_map: dict[str, pd.DataFrame],
    funding_raw: dict[str, pd.Series] | None = None,
) -> pd.DataFrame:
    """D1a: Contrarian fade of extreme multi-metric crowding score."""
    feats = compute_causal_deriv_features(data_map, funding_raw)
    coins = [c for c in COINS_5 if c in feats]
    ref_idx = feats[coins[0]].index
    n = len(ref_idx)
    w_df = pd.DataFrame(0.0, index=ref_idx, columns=coins, dtype=float)

    for c in coins:
        f = feats[c]
        cs = f["crowding_score"].to_numpy(dtype=float)
        atr = f["atr_pct"].to_numpy(dtype=float)
        side = 0
        hold = 0
        cd = 0
        w = 0.0
        out = np.zeros(n, dtype=float)
        for t in range(200, n):
            if cd > 0:
                cd -= 1
            if side != 0:
                hold += 1
                exit_l = side == 1 and cs[t] >= -0.15
                exit_s = side == -1 and cs[t] <= 0.15
                if exit_l or exit_s or hold >= 48:
                    side = 0
                    w = 0.0
                    hold = 0
                    cd = 3
            if side == 0 and cd == 0:
                if cs[t] > 1.35 and cs[t] < cs[t - 1]:
                    side = -1
                    w = -_inv_vol_size(atr[t], 0.30)
                    hold = 0
                elif cs[t] < -1.35 and cs[t] > cs[t - 1]:
                    side = 1
                    w = _inv_vol_size(atr[t], 0.30)
                    hold = 0
            out[t] = w
        w_df[c] = out
    return _apply_gross_cap(w_df, 1.50)


def build_d1b_whale_vs_retail(
    data_map: dict[str, pd.DataFrame],
    funding_raw: dict[str, pd.Series] | None = None,
) -> pd.DataFrame:
    """D1b: Follow top-trader position skew when diverging from retail account ratio."""
    feats = compute_causal_deriv_features(data_map, funding_raw)
    coins = [c for c in COINS_5 if c in feats]
    ref_idx = feats[coins[0]].index
    n = len(ref_idx)
    w_df = pd.DataFrame(0.0, index=ref_idx, columns=coins, dtype=float)

    for c in coins:
        f = feats[c]
        svr = f["smart_vs_retail_ls"].ewm(span=4, min_periods=1).mean().to_numpy(dtype=float)
        atr = f["atr_pct"].to_numpy(dtype=float)
        side = 0
        hold = 0
        w = 0.0
        out = np.zeros(n, dtype=float)
        for t in range(200, n):
            if side != 0:
                hold += 1
                rev = (side == 1 and svr[t] < 0.25) or (side == -1 and svr[t] > -0.25)
                if rev and hold >= 4:
                    side = 0
                    w = 0.0
                    hold = 0
                elif hold >= 72:
                    side = 0
                    w = 0.0
                    hold = 0
            if side == 0:
                if svr[t] > 1.25:
                    side = 1
                    w = _inv_vol_size(atr[t], 0.28)
                    hold = 0
                elif svr[t] < -1.25:
                    side = -1
                    w = -_inv_vol_size(atr[t], 0.28)
                    hold = 0
            out[t] = w
        w_df[c] = out
    return _apply_gross_cap(w_df, 1.50)


def build_d1c_basis_carry(
    data_map: dict[str, pd.DataFrame],
    funding_raw: dict[str, pd.Series] | None = None,
) -> pd.DataFrame:
    """D1c: Harvest extreme perpetual basis + positive/negative funding with OI squeeze guard."""
    feats = compute_causal_deriv_features(data_map, funding_raw)
    coins = [c for c in COINS_5 if c in feats]
    ref_idx = feats[coins[0]].index
    n = len(ref_idx)
    w_df = pd.DataFrame(0.0, index=ref_idx, columns=coins, dtype=float)

    for c in coins:
        f = feats[c]
        pz = f["premium_z_72b"].to_numpy(dtype=float)
        pe = f["premium_ema_8b"].to_numpy(dtype=float)
        fund = f["funding_settled"].to_numpy(dtype=float)
        oi4 = f["coin_oi_chg_4b"].to_numpy(dtype=float)
        atr = f["atr_pct"].to_numpy(dtype=float)
        side = 0
        hold = 0
        w = 0.0
        out = np.zeros(n, dtype=float)
        for t in range(200, n):
            if side != 0:
                hold += 1
                exit_s = side == -1 and pz[t] < 0.20
                exit_l = side == 1 and pz[t] > -0.20
                if exit_s or exit_l or hold >= 48:
                    side = 0
                    w = 0.0
                    hold = 0
            if side == 0 and abs(oi4[t]) < 0.03:
                if pz[t] > 1.25 and pe[t] > 0.00025 and fund[t] >= 0.00008:
                    side = -1
                    w = -_inv_vol_size(atr[t], 0.28)
                    hold = 0
                elif pz[t] < -1.25 and pe[t] < -0.00015 and fund[t] <= 0.00005:
                    side = 1
                    w = _inv_vol_size(atr[t], 0.28)
                    hold = 0
            out[t] = w
        w_df[c] = out
    return _apply_gross_cap(w_df, 1.50)


def build_d1d_oi_cvd_trend(
    data_map: dict[str, pd.DataFrame],
    funding_raw: dict[str, pd.Series] | None = None,
) -> pd.DataFrame:
    """D1d: 48h Donchian trend breakout filtered by real Coin-OI expansion + CVD alignment."""
    feats = compute_causal_deriv_features(data_map, funding_raw)
    coins = [c for c in COINS_5 if c in feats]
    ref_idx = feats[coins[0]].index
    n = len(ref_idx)
    w_df = pd.DataFrame(0.0, index=ref_idx, columns=coins, dtype=float)

    for c in coins:
        f = feats[c]
        close = f["close"].to_numpy(dtype=float)
        hi48 = f["high"].shift(1).rolling(48).max().to_numpy(dtype=float)
        lo48 = f["low"].shift(1).rolling(48).min().to_numpy(dtype=float)
        ema24 = f["close"].ewm(span=24, min_periods=12).mean().to_numpy(dtype=float)
        oi24 = f["coin_oi_chg_24b"].to_numpy(dtype=float)
        cvd24 = f["cvd_z_24b"].to_numpy(dtype=float)
        atr = f["atr_pct"].to_numpy(dtype=float)

        side = 0
        hold = 0
        w = 0.0
        out = np.zeros(n, dtype=float)
        for t in range(200, n):
            if side != 0:
                hold += 1
                cross = (side == 1 and close[t] < ema24[t]) or (side == -1 and close[t] > ema24[t])
                if cross or hold >= 72:
                    side = 0
                    w = 0.0
                    hold = 0
            if side == 0 and np.isfinite(hi48[t]) and np.isfinite(lo48[t]):
                if close[t] > hi48[t] and oi24[t] > 0.005 and cvd24[t] > 0.5:
                    side = 1
                    w = _inv_vol_size(atr[t], 0.30)
                    hold = 0
                elif close[t] < lo48[t] and oi24[t] > 0.005 and cvd24[t] < -0.5:
                    side = -1
                    w = -_inv_vol_size(atr[t], 0.30)
                    hold = 0
            out[t] = w
        w_df[c] = out
    return _apply_gross_cap(w_df, 1.50)


def build_d1e_squeeze_unwind(
    data_map: dict[str, pd.DataFrame],
    funding_raw: dict[str, pd.Series] | None = None,
) -> pd.DataFrame:
    """D1e: Post-liquidation OI flush reversal once 1h bar stabilizes."""
    feats = compute_causal_deriv_features(data_map, funding_raw)
    coins = [c for c in COINS_5 if c in feats]
    ref_idx = feats[coins[0]].index
    n = len(ref_idx)
    w_df = pd.DataFrame(0.0, index=ref_idx, columns=coins, dtype=float)

    for c in coins:
        f = feats[c]
        oi4 = f["coin_oi_chg_4b"].to_numpy(dtype=float)
        r4 = f["ret_4b"].to_numpy(dtype=float)
        r1 = f["ret_1b"].to_numpy(dtype=float)
        cvd4 = f["cvd_norm_4b"].to_numpy(dtype=float)
        resid_z = f["resid_z"].to_numpy(dtype=float)
        atr = f["atr_pct"].to_numpy(dtype=float)

        side = 0
        hold = 0
        cd = 0
        w = 0.0
        out = np.zeros(n, dtype=float)
        for t in range(200, n):
            if cd > 0:
                cd -= 1
            if side != 0:
                hold += 1
                if (
                    (side == 1 and resid_z[t] >= 0.0)
                    or (side == -1 and resid_z[t] <= 0.0)
                    or hold >= 24
                ):
                    side = 0
                    w = 0.0
                    hold = 0
                    cd = 3
            if side == 0 and cd == 0:
                flush_thr = 2.0 * atr[t] * 2.0
                if oi4[t] < -0.015 and abs(r1[t]) < atr[t]:
                    if r4[t] < -flush_thr and cvd4[t] < -0.05:
                        side = 1
                        w = _inv_vol_size(atr[t], 0.30)
                        hold = 0
                    elif r4[t] > flush_thr and cvd4[t] > 0.05:
                        side = -1
                        w = -_inv_vol_size(atr[t], 0.30)
                        hold = 0
            out[t] = w
        w_df[c] = out
    return _apply_gross_cap(w_df, 1.50)


def build_d1f_xs_deriv_neutral(
    data_map: dict[str, pd.DataFrame],
    funding_raw: dict[str, pd.Series] | None = None,
) -> pd.DataFrame:
    """D1f: Dollar-neutral 5-major cross-sectional derivative composite with 6h cadence."""
    feats = compute_causal_deriv_features(data_map, funding_raw)
    coins = [c for c in COINS_5 if c in feats]
    ref_idx = feats[coins[0]].index
    n = len(ref_idx)
    score_df = pd.DataFrame(index=ref_idx, columns=coins, dtype=float)

    for c in coins:
        f = feats[c]
        raw = (
            f["smart_vs_retail_ls"]
            - 0.5 * f["global_ls_z"]
            - 0.5 * f["premium_z_72b"]
            + 0.5 * f["cvd_z_24b"]
        )
        score_df[c] = raw.ewm(span=8, min_periods=2).mean()

    w_arr = np.zeros((n, len(coins)), dtype=float)
    scores_mat = score_df.to_numpy(dtype=float)
    hours = ref_idx.hour
    prev_w = np.zeros(len(coins), dtype=float)
    for t in range(200, n):
        if hours[t] % 6 == 0:
            row = scores_mat[t]
            order = np.argsort(row)  # ascending
            new_w = np.zeros(len(coins), dtype=float)
            new_w[order[0]] = -0.30
            new_w[order[1]] = -0.30
            new_w[order[-2]] = 0.30
            new_w[order[-1]] = 0.30
            # Deadband hysteresis: only rebalance when turnover threshold exceeded
            if np.sum(np.abs(new_w - prev_w)) > 0.65:
                prev_w = new_w
        w_arr[t] = prev_w
    w_df = pd.DataFrame(w_arr, index=ref_idx, columns=coins, dtype=float)
    return _apply_gross_cap(w_df, 1.25)


# ---------------------------------------------------------------------------
# Backtest Helpers & Blend Evaluator
# ---------------------------------------------------------------------------


def evaluate_5fold_slices(
    ohlcv_sub: dict[str, pd.DataFrame],
    weights: pd.DataFrame,
    bt_cfg: FuturesBacktestConfig,
    funding_map: dict[str, pd.Series],
    constraints: dict[str, FuturesSymbolConstraints],
    stop_levels: dict[str, pd.DataFrame] | None = None,
    fold_bounds: list[tuple[pd.Timestamp, pd.Timestamp]] | None = None,
) -> tuple[int, list[float]]:
    if fold_bounds is None:
        idx = weights.index
        n = len(idx)
        step = n // 5
        fold_bounds = [
            (idx[f * step], idx[n - 1 if f == 4 else (f + 1) * step - 1]) for f in range(5)
        ]

    rets: list[float] = []
    for start_ts, end_ts in fold_bounds:
        w_slice = weights[(weights.index >= start_ts) & (weights.index <= end_ts)]
        if len(w_slice) < 10:
            rets.append(0.0)
            continue
        sub_slice = {
            c: df[(df.index >= start_ts) & (df.index <= end_ts)] for c, df in ohlcv_sub.items()
        }
        st_slice = (
            {
                c: sdf[(sdf.index >= start_ts) & (sdf.index <= end_ts)]
                for c, sdf in stop_levels.items()
            }
            if stop_levels
            else None
        )
        res = run_futures_portfolio_backtest(
            sub_slice,
            w_slice,
            bt_cfg,
            funding_map=funding_map,
            stop_levels=st_slice,
            constraints=constraints,
        )
        rets.append(res.metrics.total_return)
    return sum(1 for r in rets if r > 0.0), rets


def daily_corr(res_a: FuturesBacktestResult, bench_daily: pd.Series | None) -> float:
    if bench_daily is None or res_a.daily_returns.empty or bench_daily.empty:
        return float("nan")
    joined = pd.concat([res_a.daily_returns, bench_daily], axis=1, join="inner").dropna()
    if len(joined) < 10 or joined.iloc[:, 0].std() < 1e-12 or joined.iloc[:, 1].std() < 1e-12:
        return float("nan")
    return float(joined.iloc[:, 0].corr(joined.iloc[:, 1]))


def eval_daily_blend(
    bench_daily: pd.Series,
    strat_daily: pd.Series,
    w_strat: float,
) -> dict[str, float]:
    joined = pd.concat([bench_daily, strat_daily], axis=1, join="inner").dropna()
    r = (1.0 - w_strat) * joined.iloc[:, 0] + w_strat * joined.iloc[:, 1]
    eq = (1.0 + r).cumprod()
    tot_ret = float(eq.iloc[-1] - 1.0)
    days = max(1.0, float(len(r)))
    geom_d = float(eq.iloc[-1] ** (1.0 / days) - 1.0) if eq.iloc[-1] > 0 else -1.0
    ann_ret = (1.0 + geom_d) ** 365.0 - 1.0 if geom_d > -1.0 else -1.0
    mean_d = float(r.mean())
    std_d = float(r.std(ddof=1))
    sharpe = (mean_d / std_d) * math.sqrt(365.0) if std_d > 1e-12 else 0.0
    peak = eq.cummax()
    dd = (peak - eq) / peak.clip(lower=1e-12)
    max_dd = float(dd.max())
    calmar = ann_ret / max_dd if max_dd > 1e-12 else 0.0
    return {"ret": tot_ret, "sharpe": sharpe, "max_dd": max_dd, "calmar": calmar}


def run_track1_suite(
    data_1h: dict[str, pd.DataFrame],
    funding_raw: dict[str, pd.Series],
    constraints: dict[str, FuturesSymbolConstraints],
    v5_daily: pd.Series | None,
) -> None:
    costs = make_cost_configs(24)
    coins = [c for c in COINS_5 if c in data_1h]
    ref_idx = data_1h[coins[0]].index
    eval_start = ref_idx[200]
    sub_eval = {c: df[df.index >= eval_start] for c, df in data_1h.items()}

    strategies: list[tuple[str, Callable[[dict[str, pd.DataFrame]], pd.DataFrame]]] = [
        ("D1a_CrowdingFade", lambda d: build_d1a_crowding_fade(d, funding_raw)),
        ("D1b_WhaleVsRetail", lambda d: build_d1b_whale_vs_retail(d, funding_raw)),
        ("D1c_BasisCarry", lambda d: build_d1c_basis_carry(d, funding_raw)),
        ("D1d_OICVDTrend", lambda d: build_d1d_oi_cvd_trend(d, funding_raw)),
        ("D1e_SqueezeUnwind", lambda d: build_d1e_squeeze_unwind(d, funding_raw)),
        ("D1f_XS_DerivNeut", lambda d: build_d1f_xs_deriv_neutral(d, funding_raw)),
    ]

    print("\n=== Track 1: Rule-Based Derivatives Strategies (1h, 5 Majors) ===")
    print(
        f"{'Strategy':<18} | {'Cost':<5} | {'Trades':>6} | {'AvgGr':>5} | {'TotRet':>8} | "
        f"{'Sharpe':>6} | {'MaxDD':>6} | {'Calmar':>6} | {'CostDr':>6} | {'5Fold':>5} | "
        f"{'CorrV5':>6} | {'Causality'}"
    )
    print("-" * 124)

    blend_candidates: list[tuple[str, pd.Series]] = []

    audit_slice = {c: df.iloc[:1500].copy() for c, df in data_1h.items()}
    for name, fn in strategies:
        assert verify_derivatives_zero_lookahead(fn, audit_slice)
        assert verify_extension_invariance(fn, audit_slice)
        w_full = fn(data_1h)
        w_eval = w_full[w_full.index >= eval_start]

        for tier in ("Taker", "Maker"):
            bt_cfg = costs[tier]
            res = run_futures_portfolio_backtest(
                sub_eval, w_eval, bt_cfg, funding_map=funding_raw, constraints=constraints
            )
            pos_f, _ = evaluate_5fold_slices(sub_eval, w_eval, bt_cfg, funding_raw, constraints)
            corr = daily_corr(res, v5_daily)
            corr_s = f"{corr:+.2f}" if math.isfinite(corr) else "  N/A"
            m = res.metrics
            n_tr = len(res.trades)
            print(
                f"{name:<18} | {tier:<5} | {n_tr:>6d} | {m.avg_gross_leverage:>5.2f} | "
                f"{m.total_return:>+7.2%} | {m.sharpe_ratio:>6.2f} | {m.max_drawdown:>5.2%} | "
                f"{m.calmar_ratio:>6.2f} | {m.total_cost_drag:>5.2%} | {pos_f}/5   | "
                f"{corr_s} | PASS/PASS"
            )
            if (
                tier == "Taker"
                and m.sharpe_ratio > 0.0
                and math.isfinite(corr)
                and abs(corr) < 0.35
            ):
                blend_candidates.append((name, res.daily_returns))

    if v5_daily is not None and blend_candidates:
        print("\n--- V5 + Track 1 Daily Blend Simulation (Taker, Exact Overlapping Days) ---")
        v5_only = eval_daily_blend(v5_daily, v5_daily, 0.0)
        print(
            f"V5 Standalone (aligned): Ret={v5_only['ret']:+.2%}, "
            f"Sharpe={v5_only['sharpe']:.2f}, MaxDD={v5_only['max_dd']:.2%}, "
            f"Calmar={v5_only['calmar']:.2f}"
        )
        for name, d_ret in blend_candidates:
            for w_s in (0.20, 0.30):
                b = eval_daily_blend(v5_daily, d_ret, w_s)
                print(
                    f"  {int((1-w_s)*100)}% V5 + {int(w_s*100)}% {name:<18}: "
                    f"Ret={b['ret']:+.2%}, Sharpe={b['sharpe']:.2f}, "
                    f"MaxDD={b['max_dd']:.2%}, Calmar={b['calmar']:.2f}"
                )


# ---------------------------------------------------------------------------
# Track 2: Real Orderflow + OI + Basis Purged WFO Meta-Labeling (1h & 15m)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Track2RuleConfig:
    name: str
    kind: str  # "breakout" | "crowding_fade"
    break_win: int
    atr_win: int
    tp_atr: float
    sl_atr: float
    horizon_bars: int
    cooldown_bars: int
    base_weight: float = 0.35
    max_gross: float = 1.50


def build_track2_states(
    data_map: dict[str, pd.DataFrame],
    rule: Track2RuleConfig,
    funding_raw: dict[str, pd.Series] | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    feats_map = compute_causal_deriv_features(data_map, funding_raw)
    states: dict[str, dict[str, np.ndarray]] = {}

    for coin in COINS_5:
        if coin not in feats_map:
            continue
        f = feats_map[coin]
        n = len(f)
        close = f["close"].to_numpy(dtype=float)
        high = f["high"].to_numpy(dtype=float)
        low = f["low"].to_numpy(dtype=float)
        atr_pct = f["atr_pct"].to_numpy(dtype=float)
        vol_ratio = f["vol_ratio"].to_numpy(dtype=float)
        vel_z = f["vel_z"].to_numpy(dtype=float)
        cs = f["crowding_score"].to_numpy(dtype=float)

        prev_hi = f["high"].shift(1).rolling(rule.break_win).max().to_numpy(dtype=float)
        prev_lo = f["low"].shift(1).rolling(rule.break_win).min().to_numpy(dtype=float)

        cand_dir = np.zeros(n, dtype=int)
        cd = 0
        warmup = max(200, rule.break_win + 10)
        for t in range(warmup, n):
            if cd > 0:
                cd -= 1
                continue
            if not np.isfinite(atr_pct[t]) or atr_pct[t] <= 0.0:
                continue
            if rule.kind == "breakout":
                if vel_z[t] > 0.8 and close[t] > prev_hi[t] and vol_ratio[t] > 1.15:
                    cand_dir[t] = 1
                    cd = rule.cooldown_bars
                elif vel_z[t] < -0.8 and close[t] < prev_lo[t] and vol_ratio[t] > 1.15:
                    cand_dir[t] = -1
                    cd = rule.cooldown_bars
            else:  # crowding_fade
                if cs[t] > 1.25:
                    cand_dir[t] = -1
                    cd = rule.cooldown_bars
                elif cs[t] < -1.25:
                    cand_dir[t] = 1
                    cd = rule.cooldown_bars

        sign = np.where(cand_dir == 0, 1.0, cand_dir.astype(float))
        raw_mat = f[FEATURE_NAMES].to_numpy(dtype=float)
        # Directional alignment so positive sign aligns with candidate trade direction
        dir_mat = raw_mat * sign[:, None]
        states[coin] = {
            "close": close,
            "high": high,
            "low": low,
            "atr_pct": atr_pct,
            "cand_dir": cand_dir,
            "feats": np.nan_to_num(dir_mat, nan=0.0, posinf=6.0, neginf=-6.0),
        }
    return states


def build_triple_barrier_dataset(
    states: dict[str, dict[str, np.ndarray]],
    rule: Track2RuleConfig,
    min_tp_cost_floor: float = 0.0016,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows_x: list[np.ndarray] = []
    rows_y: list[int] = []
    rows_t: list[int] = []
    rows_end: list[int] = []
    rows_coin: list[str] = []
    rows_dir: list[int] = []

    for coin in COINS_5:
        if coin not in states:
            continue
        st = states[coin]
        close = st["close"]
        high = st["high"]
        low = st["low"]
        atr_pct = st["atr_pct"]
        cand_dir = st["cand_dir"]
        feats = st["feats"]
        n = len(close)

        for t in range(n - 2):
            d = int(cand_dir[t])
            if d == 0:
                continue
            tp_pct = rule.tp_atr * float(atr_pct[t])
            sl_pct = rule.sl_atr * float(atr_pct[t])
            entry_p = float(close[t])
            if entry_p <= 0.0 or tp_pct <= 0.0 or sl_pct <= 0.0:
                continue
            tp_px = entry_p * (1.0 + d * tp_pct)
            sl_px = entry_p * (1.0 - d * sl_pct)
            end_limit = min(n - 1, t + rule.horizon_bars)

            label = 0
            end_bar = end_limit
            for k in range(t + 1, end_limit + 1):
                if d == 1:
                    hit_sl = low[k] <= sl_px
                    hit_tp = high[k] >= tp_px
                else:
                    hit_sl = high[k] >= sl_px
                    hit_tp = low[k] <= tp_px
                if hit_sl:
                    label = 0
                    end_bar = k
                    break
                if hit_tp:
                    label = 1 if tp_pct > min_tp_cost_floor else 0
                    end_bar = k
                    break

            rows_x.append(feats[t])
            rows_y.append(label)
            rows_t.append(t)
            rows_end.append(end_bar)
            rows_coin.append(coin)
            rows_dir.append(d)

    order = np.argsort(np.array(rows_t), kind="mergesort")
    return (
        np.array(rows_x, dtype=float)[order],
        np.array(rows_y, dtype=int)[order],
        np.array(rows_t, dtype=int)[order],
        np.array(rows_end, dtype=int)[order],
        np.array(rows_coin, dtype=object)[order],
        np.array(rows_dir, dtype=int)[order],
    )


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def fit_predict_logreg(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    l2_reg: float = 8.0,
) -> np.ndarray:
    d = x_tr.shape[1]
    y_f = y_tr.astype(float)

    def loss_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:-1]
        b = params[-1]
        probs = _sigmoid(x_tr @ w + b)
        eps = 1e-12
        n_tr = float(len(y_f))
        nll = -np.mean(y_f * np.log(probs + eps) + (1.0 - y_f) * np.log(1.0 - probs + eps))
        reg = 0.5 * (l2_reg / n_tr) * float(np.sum(w * w))
        diff = (probs - y_f) / n_tr
        return float(nll + reg), np.append(x_tr.T @ diff + (l2_reg / n_tr) * w, float(np.sum(diff)))

    res = minimize(loss_grad, np.zeros(d + 1), jac=True, method="L-BFGS-B")
    return _sigmoid(x_te @ res.x[:-1] + res.x[-1])


class _TreeNode:
    __slots__ = ("feat", "thresh", "left", "right", "val")

    def __init__(
        self,
        feat: int = -1,
        thresh: float = 0.0,
        left: _TreeNode | None = None,
        right: _TreeNode | None = None,
        val: float = 0.0,
    ) -> None:
        self.feat = feat
        self.thresh = thresh
        self.left = left
        self.right = right
        self.val = val


class ShallowGBDT:
    def __init__(
        self,
        n_estimators: int = 35,
        max_depth: int = 3,
        lr: float = 0.05,
        l2_reg: float = 6.0,
        min_samples_leaf: int = 18,
        max_bins: int = 16,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.lr = lr
        self.l2_reg = l2_reg
        self.min_samples_leaf = min_samples_leaf
        self.max_bins = max_bins
        self.base_logit = 0.0
        self.trees: list[_TreeNode] = []
        self.platt_a = 1.0
        self.platt_b = 0.0
        self.feat_gains: np.ndarray | None = None

    def _fit_tree(
        self,
        x: np.ndarray,
        g: np.ndarray,
        h: np.ndarray,
        thresholds: list[np.ndarray],
        depth: int,
    ) -> _TreeNode:
        n = len(g)
        sum_g = float(np.sum(g))
        sum_h = float(np.sum(h))
        leaf_val = -sum_g / (sum_h + self.l2_reg)
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf:
            return _TreeNode(val=leaf_val)

        parent_score = (sum_g * sum_g) / (sum_h + self.l2_reg)
        best_gain = 1e-6
        best_feat = -1
        best_thresh = 0.0
        best_left: np.ndarray | None = None

        for j, th_list in enumerate(thresholds):
            col = x[:, j]
            for th in th_list:
                left_mask = col <= th
                nl = int(np.count_nonzero(left_mask))
                nr = n - nl
                if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
                    continue
                gl = float(np.sum(g[left_mask]))
                hl = float(np.sum(h[left_mask]))
                gr = sum_g - gl
                hr = sum_h - hl
                gain = (
                    (gl * gl) / (hl + self.l2_reg)
                    + (gr * gr) / (hr + self.l2_reg)
                    - parent_score
                )
                if gain > best_gain:
                    best_gain = gain
                    best_feat = j
                    best_thresh = float(th)
                    best_left = left_mask

        if best_feat < 0 or best_left is None:
            return _TreeNode(val=leaf_val)
        if self.feat_gains is not None:
            self.feat_gains[best_feat] += best_gain
        right_mask = ~best_left
        return _TreeNode(
            feat=best_feat,
            thresh=best_thresh,
            left=self._fit_tree(
                x[best_left], g[best_left], h[best_left], thresholds, depth + 1
            ),
            right=self._fit_tree(
                x[right_mask], g[right_mask], h[right_mask], thresholds, depth + 1
            ),
        )

    @staticmethod
    def _pred_tree(node: _TreeNode, x: np.ndarray) -> np.ndarray:
        if node.feat < 0 or node.left is None or node.right is None:
            return np.full(len(x), node.val, dtype=float)
        mask = x[:, node.feat] <= node.thresh
        out = np.empty(len(x), dtype=float)
        if np.any(mask):
            out[mask] = ShallowGBDT._pred_tree(node.left, x[mask])
        if np.any(~mask):
            out[~mask] = ShallowGBDT._pred_tree(node.right, x[~mask])
        return out

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        n = len(y)
        cal_split = max(30, int(n * 0.8)) if n >= 80 else n
        x_core, y_core = x[:cal_split], y[:cal_split].astype(float)
        p_pos = float(np.clip(np.mean(y_core), 0.05, 0.95))
        self.base_logit = math.log(p_pos / (1.0 - p_pos))
        self.trees = []
        self.feat_gains = np.zeros(x.shape[1], dtype=float)

        qs = np.linspace(0.05, 0.95, self.max_bins)
        thresholds = [np.unique(np.quantile(x_core[:, j], qs)) for j in range(x_core.shape[1])]

        raw = np.full(len(y_core), self.base_logit, dtype=float)
        for _ in range(self.n_estimators):
            p = _sigmoid(raw)
            g = p - y_core
            h = np.maximum(p * (1.0 - p), 1e-4)
            tree = self._fit_tree(x_core, g, h, thresholds, 0)
            self.trees.append(tree)
            raw += self.lr * self._pred_tree(tree, x_core)

        self.platt_a = 1.0
        self.platt_b = 0.0
        if cal_split < n - 15 and len(np.unique(y[cal_split:])) > 1:
            cal_raw = self._raw_margin(x[cal_split:])
            y_cal = y[cal_split:].astype(float)

            def platt_loss(params: np.ndarray) -> float:
                a, b = params
                pr = _sigmoid(a * cal_raw + b)
                eps = 1e-12
                nll = -np.mean(y_cal * np.log(pr + eps) + (1.0 - y_cal) * np.log(1.0 - pr + eps))
                return float(nll + 0.05 * ((a - 1.0) ** 2 + b * b))

            res = minimize(platt_loss, np.array([1.0, 0.0]), method="BFGS")
            self.platt_a = float(np.clip(res.x[0], 0.2, 3.0))
            self.platt_b = float(np.clip(res.x[1], -2.0, 2.0))

    def _raw_margin(self, x: np.ndarray) -> np.ndarray:
        raw = np.full(len(x), self.base_logit, dtype=float)
        for tree in self.trees:
            raw += self.lr * self._pred_tree(tree, x)
        return raw

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return _sigmoid(self.platt_a * self._raw_margin(x) + self.platt_b)


def compute_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(np.count_nonzero(pos))
    n_neg = int(np.count_nonzero(neg))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = pd.Series(y_prob).rank(method="average").to_numpy(dtype=float)
    return float((np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def build_oos_weights_and_stops(
    data_map: dict[str, pd.DataFrame],
    states: dict[str, dict[str, np.ndarray]],
    rule: Track2RuleConfig,
    ev_t: np.ndarray,
    ev_coin: np.ndarray,
    ev_dir: np.ndarray,
    ev_prob: np.ndarray,
    oos_start_bar: int,
    p_thresh: float,
    prob_scale: bool,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, float]]:
    coins = [c for c in COINS_5 if c in states]
    ref_idx = data_map[coins[0]].index
    n = len(ref_idx)

    accepted: dict[tuple[str, int], tuple[int, float]] = {}
    for t_val, c_val, d_val, p_val in zip(ev_t, ev_coin, ev_dir, ev_prob, strict=True):
        if p_val >= p_thresh:
            accepted[(str(c_val), int(t_val))] = (int(d_val), float(p_val))

    n_oos = n - oos_start_bar
    oos_idx = ref_idx[oos_start_bar:]
    w_arr = np.zeros((n_oos, len(coins)), dtype=float)
    stop_dfs: dict[str, pd.DataFrame] = {}
    trade_rets: list[float] = []

    for j, coin in enumerate(coins):
        st = states[coin]
        close = st["close"]
        high = st["high"]
        low = st["low"]
        atr_pct = st["atr_pct"]
        sl_long = np.full(n_oos, np.nan, dtype=float)
        sl_short = np.full(n_oos, np.nan, dtype=float)

        active_dir = 0
        active_w = 0.0
        entry_bar = -1
        entry_p = 0.0
        tp_px = 0.0
        sl_px = 0.0

        for t in range(oos_start_bar, n):
            oos_i = t - oos_start_bar
            if active_dir != 0:
                if active_dir == 1:
                    sl_long[oos_i] = sl_px
                    hit_sl = low[t] <= sl_px
                    hit_tp = high[t] >= tp_px
                else:
                    sl_short[oos_i] = sl_px
                    hit_sl = high[t] >= sl_px
                    hit_tp = low[t] <= tp_px
                if hit_sl:
                    trade_rets.append((sl_px / entry_p - 1.0) * active_dir)
                    active_dir, active_w = 0, 0.0
                elif hit_tp or (t - entry_bar) >= rule.horizon_bars:
                    trade_rets.append((close[t] / entry_p - 1.0) * active_dir)
                    active_dir, active_w = 0, 0.0

            if active_dir == 0 and (coin, t) in accepted and t < n - 1:
                d_val, p_val = accepted[(coin, t)]
                tp_pct = rule.tp_atr * float(atr_pct[t])
                sl_pct = rule.sl_atr * float(atr_pct[t])
                scale = (
                    float(
                        np.clip(
                            0.75 + (p_val - p_thresh) / max(0.05, 1.0 - p_thresh) * 0.5,
                            0.75,
                            1.25,
                        )
                    )
                    if prob_scale
                    else 1.0
                )
                active_dir = d_val
                active_w = d_val * rule.base_weight * scale
                entry_bar = t
                entry_p = float(close[t])
                tp_px = entry_p * (1.0 + d_val * tp_pct)
                sl_px = entry_p * (1.0 - d_val * sl_pct)

            w_arr[oos_i, j] = active_w

        stop_dfs[coin] = pd.DataFrame({"long": sl_long, "short": sl_short}, index=oos_idx)

    w_df = pd.DataFrame(w_arr, index=oos_idx, columns=coins, dtype=float)
    w_df = _apply_gross_cap(w_df, rule.max_gross)
    wins = sum(1 for r in trade_rets if r > 0.0)
    pos_s = sum(r for r in trade_rets if r > 0.0)
    neg_s = abs(sum(r for r in trade_rets if r < 0.0))
    pf = pos_s / neg_s if neg_s > 1e-12 else (9.99 if pos_s > 0 else 0.0)
    return w_df, stop_dfs, {
        "n_trades": float(len(trade_rets)),
        "win_rate": wins / len(trade_rets) if trade_rets else 0.0,
        "profit_factor": pf,
    }


def run_track2_suite(
    tf: str,
    data_map: dict[str, pd.DataFrame],
    funding_raw: dict[str, pd.Series],
    constraints: dict[str, FuturesSymbolConstraints],
    v5_daily: pd.Series | None,
) -> None:
    bars_per_day = 24 if tf == "1h" else 96
    costs = make_cost_configs(bars_per_day)
    coins = [c for c in COINS_5 if c in data_map]
    ref_idx = data_map[coins[0]].index
    n = len(ref_idx)

    if tf == "1h":
        rules = [
            Track2RuleConfig(
                "T2_Break_1h",
                "breakout",
                break_win=12,
                atr_win=24,
                tp_atr=2.5,
                sl_atr=1.5,
                horizon_bars=24,
                cooldown_bars=2,
            ),
            Track2RuleConfig(
                "T2_CrowdFade_1h",
                "crowding_fade",
                break_win=12,
                atr_win=24,
                tp_atr=2.5,
                sl_atr=1.5,
                horizon_bars=24,
                cooldown_bars=4,
            ),
        ]
    else:
        rules = [
            Track2RuleConfig(
                "T2_Break_15m",
                "breakout",
                break_win=24,
                atr_win=48,
                tp_atr=2.5,
                sl_atr=1.5,
                horizon_bars=24,
                cooldown_bars=4,
            ),
            Track2RuleConfig(
                "T2_CrowdFade_15m",
                "crowding_fade",
                break_win=24,
                atr_win=48,
                tp_atr=2.5,
                sl_atr=1.5,
                horizon_bars=24,
                cooldown_bars=4,
            ),
        ]

    # Causality check on feature matrix + candidate trigger rule
    def _t2_proxy(d: dict[str, pd.DataFrame]) -> pd.DataFrame:
        st = build_track2_states(d, rules[0], funding_raw)
        idx_d = d[coins[0]].index
        out = pd.DataFrame(0.0, index=idx_d, columns=coins, dtype=float)
        for c in coins:
            out[c] = st[c]["feats"][:, 0] + st[c]["feats"][:, 9] + st[c]["cand_dir"].astype(float)
        return out

    audit_slice = {c: df.iloc[:1500].copy() for c, df in data_map.items()}
    assert verify_derivatives_zero_lookahead(_t2_proxy, audit_slice)
    assert verify_extension_invariance(_t2_proxy, audit_slice)
    print(
        f"\n[PASS] Track 2 ({tf}) derivative features + candidate trigger "
        f"causality & extension invariance verified"
    )

    oos_start = int(n * 0.25)
    fold_len = (n - oos_start) // 5
    fold_ranges = [
        (oos_start + f * fold_len, n if f == 4 else oos_start + (f + 1) * fold_len)
        for f in range(5)
    ]
    fold_bounds = [(ref_idx[s], ref_idx[e - 1]) for s, e in fold_ranges]
    oos_ts = ref_idx[oos_start]
    sub_oos = {c: df[df.index >= oos_ts] for c, df in data_map.items()}

    for rule in rules:
        states = build_track2_states(data_map, rule, funding_raw)
        x_all, y_all, t_all, end_all, coin_all, dir_all = build_triple_barrier_dataset(states, rule)
        embargo = rule.horizon_bars

        oos_mask = t_all >= oos_start
        ev_t = t_all[oos_mask]
        ev_y = y_all[oos_mask]
        ev_coin = coin_all[oos_mask]
        ev_dir = dir_all[oos_mask]
        prob_lr = np.full(len(ev_t), 0.5, dtype=float)
        prob_gbdt = np.full(len(ev_t), 0.5, dtype=float)
        total_gains = np.zeros(len(FEATURE_NAMES), dtype=float)

        for f_start, f_end in fold_ranges:
            test_mask_full = (t_all >= f_start) & (t_all < f_end)
            test_mask_oos = (ev_t >= f_start) & (ev_t < f_end)
            train_mask = end_all < (f_start - embargo)
            assert not np.any(end_all[train_mask] >= f_start - embargo)

            x_tr, y_tr = x_all[train_mask], y_all[train_mask]
            x_te = x_all[test_mask_full]
            if len(x_te) == 0:
                continue
            if len(x_tr) < 50 or len(np.unique(y_tr)) < 2:
                prob_lr[test_mask_oos] = float(np.mean(y_tr)) if len(y_tr) else 0.5
                prob_gbdt[test_mask_oos] = prob_lr[test_mask_oos]
                continue

            mu = np.mean(x_tr, axis=0)
            sd = np.maximum(np.std(x_tr, axis=0), 1e-6)
            x_tr_s = np.clip((x_tr - mu) / sd, -5.0, 5.0)
            x_te_s = np.clip((x_te - mu) / sd, -5.0, 5.0)

            prob_lr[test_mask_oos] = fit_predict_logreg(x_tr_s, y_tr, x_te_s, l2_reg=8.0)
            gbdt = ShallowGBDT(
                n_estimators=30,
                max_depth=3,
                lr=0.05,
                l2_reg=6.0,
                min_samples_leaf=20,
                max_bins=16,
            )
            gbdt.fit(x_tr_s, y_tr)
            prob_gbdt[test_mask_oos] = gbdt.predict_proba(x_te_s)
            if gbdt.feat_gains is not None:
                total_gains += gbdt.feat_gains

        auc_lr = compute_auc(ev_y, prob_lr)
        auc_gb = compute_auc(ev_y, prob_gbdt)
        base_rate = float(np.mean(ev_y)) if len(ev_y) else 0.0

        gain_sum = max(1e-9, float(np.sum(total_gains)))
        top_idx = np.argsort(total_gains)[::-1][:6]
        top_feats_s = ", ".join(
            f"{FEATURE_NAMES[i]}({total_gains[i]/gain_sum:.1%})" for i in top_idx
        )

        print(
            f"\n=== Track 2 ({tf}) {rule.name} | OOS Events={len(ev_t)} | "
            f"BaseWin={base_rate:.1%} | LogReg AUC={auc_lr:.3f} | GBDT AUC={auc_gb:.3f} ==="
        )
        print(f"Top 6 GBDT Features: {top_feats_s}")
        print(
            f"{'Filter':<17} | {'Cost':<5} | {'Trades':>6} | {'WinR':>5} | {'PF':>5} | "
            f"{'TotRet':>8} | {'Sharpe':>6} | {'MaxDD':>6} | {'Calmar':>6} | "
            f"{'CostDr':>6} | {'5Fold':>5} | {'CorrV5':>6}"
        )
        print("-" * 114)

        configs = [
            ("Unfiltered", np.ones(len(ev_t)), 0.0, False),
            ("LogReg P>=0.52", prob_lr, 0.52, True),
            ("LogReg P>=0.55", prob_lr, 0.55, True),
            ("GBDT P>=0.52", prob_gbdt, 0.52, True),
            ("GBDT P>=0.55", prob_gbdt, 0.55, True),
        ]
        for label, probs, thr, pscale in configs:
            w_oos, stop_oos, tinfo = build_oos_weights_and_stops(
                data_map, states, rule, ev_t, ev_coin, ev_dir, probs, oos_start, thr, pscale
            )
            for tier in ("Taker", "Maker"):
                if tier == "Maker" and label not in (
                    "Unfiltered",
                    "LogReg P>=0.55",
                    "GBDT P>=0.55",
                ):
                    continue
                bt_cfg = costs[tier]
                res = run_futures_portfolio_backtest(
                    sub_oos,
                    w_oos,
                    bt_cfg,
                    funding_map=funding_raw,
                    stop_levels=stop_oos,
                    constraints=constraints,
                )
                pos_f, _ = evaluate_5fold_slices(
                    sub_oos,
                    w_oos,
                    bt_cfg,
                    funding_raw,
                    constraints,
                    stop_levels=stop_oos,
                    fold_bounds=fold_bounds,
                )
                corr = daily_corr(res, v5_daily)
                corr_s = f"{corr:+.2f}" if math.isfinite(corr) else "  N/A"
                m = res.metrics
                print(
                    f"{label:<17} | {tier:<5} | {int(tinfo['n_trades']):>6d} | "
                    f"{tinfo['win_rate']:>4.1%} | {tinfo['profit_factor']:>5.2f} | "
                    f"{m.total_return:>+7.2%} | {m.sharpe_ratio:>6.2f} | {m.max_drawdown:>5.2%} | "
                    f"{m.calmar_ratio:>6.2f} | {m.total_cost_drag:>5.2%} | {pos_f}/5   | {corr_s}"
                )


def main() -> None:
    data_1h = load_vision_universe("1h", COINS_5)
    data_15m = load_vision_universe("15m", COINS_5)
    if not data_1h:
        raise RuntimeError(
            "No Binance Vision 1h merged parquets found. Run fetch_binance_vision.py first."
        )

    funding_raw, constraints = load_funding_and_constraints(COINS_18)
    vision_start = data_1h[COINS_5[0]].index[0]
    vision_end = data_1h[COINS_5[0]].index[-1]
    print(
        f"Loaded Binance Vision 5-Majors 1h ({len(data_1h['BTC'])} bars: "
        f"{vision_start.strftime('%Y-%m-%d')} -> {vision_end.strftime('%Y-%m-%d')})"
    )
    if data_15m:
        print(f"Loaded Binance Vision 5-Majors 15m ({len(data_15m['BTC'])} bars)")

    # Align FuturesPro V5 18-coin benchmark strictly to identical date window
    u18_1h = load_futures_universe(COINS_18, "1h")
    v5_daily: pd.Series | None = None
    if len(u18_1h) >= 15:
        u18_aligned = {
            c: df[(df.index >= vision_start) & (df.index <= vision_end)].copy()
            for c, df in u18_1h.items()
        }
        w_v5 = generate_futures_pro_weights(u18_aligned, FuturesProConfig())
        bt_v5 = make_cost_configs(24)["Taker"]
        res_v5 = run_futures_portfolio_backtest(
            u18_aligned, w_v5, bt_v5, funding_map=funding_raw, constraints=constraints
        )
        v5_daily = res_v5.daily_returns
        mv5 = res_v5.metrics
        print(
            f"Benchmark FuturesPro V5 (18-coin 1h, Taker+Slip, aligned window): "
            f"Ret={mv5.total_return:+.2%}, Sharpe={mv5.sharpe_ratio:.2f}, "
            f"MaxDD={mv5.max_drawdown:.2%}, Calmar={mv5.calmar_ratio:.2f}"
        )

    # Phase 0
    feats_1h = compute_causal_deriv_features(data_1h, funding_raw)
    run_phase0_ic_audit("1h", feats_1h)
    if data_15m:
        feats_15m = compute_causal_deriv_features(data_15m, funding_raw)
        run_phase0_ic_audit("15m", feats_15m)

    # Track 1
    run_track1_suite(data_1h, funding_raw, constraints, v5_daily)

    # Track 2
    run_track2_suite("1h", data_1h, funding_raw, constraints, v5_daily)
    if data_15m:
        run_track2_suite("15m", data_15m, funding_raw, constraints, v5_daily)


if __name__ == "__main__":
    main()
