"""Production zero-lookahead Multi-Asset USDT-M Perpetual Futures Pro strategy (V5).

Combines three complementary, strictly causal alphas verified on real
2025-2026 Binance USDT-M Perpetual Futures IS/OOS and 5-Fold Walk-Forward data:
  1. Aligned Multi-Horizon TSMOM (7d/14d/21d trend + 36h/144h fast-mid agreement filter)
  2. 14-Day Chandelier Donchian Breakout (low-turnover breakout + 5.5x ATR trailing stop)
  3. Multi-Scale Causal 6h & 8h Supertrend with BTC Macro Regime Filter
Paired with inverse-volatility sizing, panic-volatility brake, turnover hysteresis,
and an optional causal equity-curve drawdown throttle.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from quant.backtest.futures_engine import (
    FuturesBacktestConfig,
    FuturesBacktestResult,
    run_futures_portfolio_backtest,
)


class FuturesProConfig(BaseModel):
    slow_horizons: tuple[int, ...] = (168, 336, 504)
    fast_confirm_span: int = Field(default=36, ge=4)
    mid_confirm_span: int = Field(default=144, ge=12)
    donchian_window: int = Field(default=336, ge=24)
    atr_window: int = Field(default=48, ge=10)
    atr_mult: float = Field(default=5.5, gt=1.0)
    vol_span: int = Field(default=96, ge=12)
    target_daily_vol: float = Field(default=0.022, gt=0.005, le=0.15)
    max_gross_leverage: float = Field(default=1.75, gt=0.5, le=12.0)
    max_single_weight: float = Field(default=0.60, gt=0.1, le=3.0)
    rebalance_every: int = Field(default=24, ge=1)
    turnover_buffer: float = Field(default=0.06, ge=0.0)
    w_tsmom: float = Field(default=0.15, ge=0.0, le=1.0)
    w_chandelier: float = Field(default=0.15, ge=0.0, le=1.0)
    w_supertrend_6h: float = Field(default=0.30, ge=0.0, le=1.0)
    w_supertrend_8h: float = Field(default=0.40, ge=0.0, le=1.0)
    st_atr_window: int = Field(default=14, ge=4)
    st_6h_mult: float = Field(default=5.0, gt=1.0)
    st_8h_mult: float = Field(default=4.5, gt=1.0)
    st_target_daily_vol: float = Field(default=0.016, gt=0.005, le=0.15)
    use_btc_regime_filter: bool = Field(default=True)
    btc_fast_span: int = Field(default=72, ge=6)
    btc_slow_span: int = Field(default=288, ge=24)
    use_dd_throttle: bool = Field(default=False)
    bars_per_day: int = Field(default=24, gt=0)


def _portfolio_corr_factor(n_coins: int) -> float:
    """Portfolio variance normalizer anchored at 8 coins."""
    n = max(1, n_coins)
    return float(np.sqrt(max(1.0, n / 8.0) * (1.0 + 0.65 * (n - 1))))


def _btc_regime_direction(closes: pd.DataFrame, cfg: FuturesProConfig) -> pd.Series:
    """Compute causal macro trend direction (+1/-1/0) using BTC or universe average."""
    btc_c = closes["BTC"] if "BTC" in closes.columns else closes.mean(axis=1)
    fast = btc_c.ewm(span=cfg.btc_fast_span, adjust=False).mean()
    slow = btc_c.ewm(span=cfg.btc_slow_span, adjust=False).mean()
    return np.sign(fast - slow)


def _apply_btc_regime_filter(
    weights: pd.DataFrame,
    closes: pd.DataFrame,
    cfg: FuturesProConfig,
) -> pd.DataFrame:
    """Zero out directional weights that oppose the BTC macro trend."""
    btc_dir = _btc_regime_direction(closes, cfg)
    out = weights.copy()
    for col in out.columns:
        oppose = (np.sign(out[col]) * btc_dir) < 0
        out[col] = np.where(oppose, 0.0, out[col])
    return out


def _aligned_tsmom_weights(
    ohlcv_map: dict[str, pd.DataFrame],
    cfg: FuturesProConfig,
) -> pd.DataFrame:
    closes = pd.DataFrame({k: v["close"] for k, v in ohlcv_map.items()}).sort_index().ffill()
    rets = closes.pct_change()
    bar_vol = rets.ewm(span=cfg.vol_span, min_periods=24, adjust=False).std().clip(lower=1e-4)
    daily_vol = bar_vol * np.sqrt(float(cfg.bars_per_day))

    slow_score = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    for h in cfg.slow_horizons:
        mom_z = closes.pct_change(h) / (bar_vol * np.sqrt(float(h)))
        slow_score += np.tanh(mom_z * 0.9) / len(cfg.slow_horizons)

    ema_fast = closes.ewm(span=cfg.fast_confirm_span, adjust=False).mean()
    ema_mid = closes.ewm(span=cfg.mid_confirm_span, adjust=False).mean()
    fast_dir = np.sign(ema_fast - ema_mid)

    disagree = (np.sign(slow_score) != fast_dir) | (slow_score.abs() < 0.15)
    sig = slow_score.where(~disagree, 0.0)

    n_coins = max(1, closes.shape[1])
    corr_factor = _portfolio_corr_factor(n_coins)
    per_coin_tvol = cfg.target_daily_vol / max(1.0, corr_factor)
    raw_w = (sig * (per_coin_tvol / daily_vol)).fillna(0.0)

    mkt_vol = daily_vol.mean(axis=1)
    med_vol = (
        mkt_vol.rolling(cfg.bars_per_day * 30, min_periods=cfg.bars_per_day * 4)
        .median()
        .fillna(0.03)
        .clip(lower=0.01)
    )
    vol_ratio = (mkt_vol / med_vol).clip(lower=1.0)
    brake = np.where(vol_ratio > 1.5, 1.5 / vol_ratio, 1.0)
    raw_w = raw_w.mul(brake, axis=0)

    raw_w = raw_w.clip(lower=-cfg.max_single_weight, upper=cfg.max_single_weight)
    gross = raw_w.abs().sum(axis=1)
    cap_mult = np.where(
        gross > cfg.max_gross_leverage, cfg.max_gross_leverage / np.maximum(gross, 1e-12), 1.0
    )
    raw_w = raw_w.mul(cap_mult, axis=0)

    warmup = max(max(cfg.slow_horizons), cfg.mid_confirm_span, cfg.vol_span)
    raw_w.iloc[:warmup] = 0.0

    epoch = pd.Timestamp("1970-01-01", tz=closes.index.tz)
    epoch_hours = ((closes.index - epoch) // pd.Timedelta(hours=1)).to_numpy(dtype=np.int64)

    w_arr = raw_w.to_numpy(dtype=float)
    out = np.zeros_like(w_arr)
    cur = np.zeros(w_arr.shape[1], dtype=float)
    for t in range(warmup, len(w_arr)):
        tgt = w_arr[t]
        exit_mask = (tgt == 0.0) & (cur != 0.0)
        if np.any(exit_mask):
            cur = np.where(exit_mask, 0.0, cur)
        if int(epoch_hours[t]) % cfg.rebalance_every == 0:
            diff = np.abs(tgt - cur)
            flip = np.sign(tgt) != np.sign(cur)
            cur = np.where((diff >= cfg.turnover_buffer) | flip, tgt, cur)
        out[t] = cur

    return pd.DataFrame(out, index=closes.index, columns=closes.columns)


def _chandelier_donchian_weights(
    ohlcv_map: dict[str, pd.DataFrame],
    cfg: FuturesProConfig,
) -> pd.DataFrame:
    closes = pd.DataFrame({k: v["close"] for k, v in ohlcv_map.items()}).sort_index().ffill()
    highs = pd.DataFrame({k: v["high"] for k, v in ohlcv_map.items()}).sort_index().ffill()
    lows = pd.DataFrame({k: v["low"] for k, v in ohlcv_map.items()}).sort_index().ffill()

    rets = closes.pct_change()
    bar_vol = rets.ewm(span=cfg.vol_span, min_periods=24, adjust=False).std().clip(lower=1e-4)
    daily_vol = bar_vol * np.sqrt(float(cfg.bars_per_day))

    prior_hi = highs.shift(1).rolling(cfg.donchian_window, min_periods=cfg.donchian_window).max()
    prior_lo = lows.shift(1).rolling(cfg.donchian_window, min_periods=cfg.donchian_window).min()

    prev_c = closes.shift(1)
    tr = np.maximum(
        highs - lows,
        np.maximum((highs - prev_c).abs(), (lows - prev_c).abs()),
    )
    atr = tr.rolling(cfg.atr_window, min_periods=cfg.atr_window).mean()

    c_mat = closes.to_numpy(dtype=float)
    hi_mat = prior_hi.to_numpy(dtype=float)
    lo_mat = prior_lo.to_numpy(dtype=float)
    atr_mat = atr.to_numpy(dtype=float)
    dvol_mat = daily_vol.to_numpy(dtype=float)

    n_rows, n_cols = c_mat.shape
    w_mat = np.zeros((n_rows, n_cols), dtype=float)
    pos = np.zeros(n_cols, dtype=float)
    ext = np.zeros(n_cols, dtype=float)
    held_w = np.zeros(n_cols, dtype=float)

    corr_factor = _portfolio_corr_factor(n_cols)
    per_coin_tvol = cfg.target_daily_vol / max(1.0, corr_factor)
    warmup = max(cfg.donchian_window, cfg.atr_window, cfg.vol_span) + 1

    for t in range(warmup, n_rows):
        for j in range(n_cols):
            p = c_mat[t, j]
            a = atr_mat[t, j]
            dv = dvol_mat[t, j]
            if np.isnan(p) or np.isnan(a) or np.isnan(dv) or dv <= 1e-6:
                continue
            if pos[j] == 0.0:
                if p > hi_mat[t, j]:
                    pos[j] = 1.0
                    ext[j] = p
                    held_w[j] = min(cfg.max_single_weight, per_coin_tvol / dv)
                elif p < lo_mat[t, j]:
                    pos[j] = -1.0
                    ext[j] = p
                    held_w[j] = -min(cfg.max_single_weight, per_coin_tvol / dv)
            elif pos[j] > 0.0:
                ext[j] = max(ext[j], p)
                if p <= ext[j] - cfg.atr_mult * a:
                    pos[j] = 0.0
                    ext[j] = 0.0
                    held_w[j] = 0.0
            elif pos[j] < 0.0:
                ext[j] = min(ext[j], p)
                if p >= ext[j] + cfg.atr_mult * a:
                    pos[j] = 0.0
                    ext[j] = 0.0
                    held_w[j] = 0.0

        gross = float(np.sum(np.abs(held_w)))
        if gross > cfg.max_gross_leverage:
            w_mat[t] = held_w * (cfg.max_gross_leverage / gross)
        else:
            w_mat[t] = held_w

    return pd.DataFrame(w_mat, index=closes.index, columns=closes.columns)


def _supertrend_tf_weights(
    ohlcv_map: dict[str, pd.DataFrame],
    cfg: FuturesProConfig,
    hours: int,
    mult: float,
) -> pd.DataFrame:
    """Compute strictly causal multi-hour Supertrend weights mapped back to 1h bars."""
    cl_df = pd.DataFrame({k: v["close"] for k, v in ohlcv_map.items()}).sort_index().ffill()
    r_df = cl_df.pct_change().fillna(0.0)
    bv = r_df.ewm(span=cfg.vol_span, min_periods=24, adjust=False).std().clip(lower=1e-4)
    dv = bv * np.sqrt(float(cfg.bars_per_day))

    mkt_v = dv.mean(axis=1)
    med_v = (
        mkt_v.rolling(cfg.bars_per_day * 30, min_periods=cfg.bars_per_day * 4)
        .median()
        .fillna(0.03)
        .clip(lower=0.01)
    )
    vr = (mkt_v / med_v).clip(lower=1.0)
    brake = np.where(vr > 1.4, 1.4 / vr, 1.0)

    w_1h = pd.DataFrame(0.0, index=cl_df.index, columns=cl_df.columns)
    corr_f = _portfolio_corr_factor(cl_df.shape[1])
    per_tvol = cfg.st_target_daily_vol / max(1.0, corr_f)
    epoch = pd.Timestamp("1970-01-01", tz=cl_df.index.tz)

    for coin in cl_df.columns:
        df1 = ohlcv_map[coin][["open", "high", "low", "close"]].sort_index()
        bucket = (df1.index - epoch) // pd.Timedelta(hours=hours)
        grp = df1.groupby(bucket)
        end_ts = pd.Series(df1.index, index=df1.index).groupby(bucket).last()
        agg = pd.DataFrame(
            {
                "high": grp["high"].max(),
                "low": grp["low"].min(),
                "close": grp["close"].last(),
                "cnt": grp["close"].count(),
                "end_ts": end_ts,
            }
        )
        agg = agg[agg["cnt"] == hours].set_index("end_ts")
        hi = agg["high"].to_numpy(dtype=float)
        lo = agg["low"].to_numpy(dtype=float)
        cl = agg["close"].to_numpy(dtype=float)
        if len(cl) <= cfg.st_atr_window + 2:
            continue

        pc = np.roll(cl, 1)
        pc[0] = cl[0]
        tr = np.maximum(hi - lo, np.maximum(np.abs(hi - pc), np.abs(lo - pc)))
        atr = pd.Series(tr).rolling(cfg.st_atr_window, min_periods=cfg.st_atr_window).mean()
        atr_arr = atr.to_numpy(dtype=float)
        hl2 = 0.5 * (hi + lo)
        up = hl2 + mult * atr_arr
        dn = hl2 - mult * atr_arr

        st = np.zeros(len(cl), dtype=float)
        f_up = np.copy(up)
        f_dn = np.copy(dn)
        for i in range(cfg.st_atr_window + 1, len(cl)):
            f_up[i] = up[i] if (up[i] < f_up[i - 1] or cl[i - 1] > f_up[i - 1]) else f_up[i - 1]
            f_dn[i] = dn[i] if (dn[i] > f_dn[i - 1] or cl[i - 1] < f_dn[i - 1]) else f_dn[i - 1]
            if st[i - 1] <= 0:
                st[i] = 1.0 if cl[i] > f_up[i] else -1.0
            else:
                st[i] = -1.0 if cl[i] < f_dn[i] else 1.0

        s1 = pd.Series(st, index=agg.index).reindex(cl_df.index, method="ffill").fillna(0.0)
        w_1h[coin] = (s1 * (per_tvol / dv[coin])).clip(
            -cfg.max_single_weight, cfg.max_single_weight
        ).fillna(0.0)

    warmup = min(len(cl_df), max(300, cfg.btc_slow_span))
    w_1h.iloc[:warmup] = 0.0
    w_1h = w_1h.mul(brake, axis=0)
    if cfg.use_btc_regime_filter:
        w_1h = _apply_btc_regime_filter(w_1h, cl_df, cfg)

    epoch_hours = ((cl_df.index - epoch) // pd.Timedelta(hours=1)).to_numpy(dtype=np.int64)
    arr = w_1h.to_numpy(dtype=float)
    out = np.zeros_like(arr)
    cur = np.zeros(arr.shape[1], dtype=float)
    for t in range(warmup, len(arr)):
        tgt = arr[t]
        flip = np.sign(tgt) != np.sign(cur)
        if np.any(flip):
            cur = np.where(flip, tgt, cur)
        if int(epoch_hours[t]) % cfg.rebalance_every == 0:
            cur = np.where(np.abs(tgt - cur) >= 0.08, tgt, cur)
        out[t] = cur

    res = pd.DataFrame(out, index=cl_df.index, columns=cl_df.columns)
    g_sum = res.abs().sum(axis=1)
    cap_mult = np.where(
        g_sum > cfg.max_gross_leverage, cfg.max_gross_leverage / np.maximum(g_sum, 1e-12), 1.0
    )
    return res.mul(cap_mult, axis=0)


def generate_futures_pro_weights(
    ohlcv_map: dict[str, pd.DataFrame],
    config: FuturesProConfig | None = None,
) -> pd.DataFrame:
    """Compute strictly causal target futures leverage weights for each coin."""
    cfg = config or FuturesProConfig()
    closes = pd.DataFrame({k: v["close"] for k, v in ohlcv_map.items()}).sort_index().ffill()
    w1 = _aligned_tsmom_weights(ohlcv_map, cfg)
    w2 = _chandelier_donchian_weights(ohlcv_map, cfg)
    slow_blend = cfg.w_tsmom * w1 + cfg.w_chandelier * w2
    if cfg.use_btc_regime_filter:
        slow_blend = _apply_btc_regime_filter(slow_blend, closes, cfg)

    blended = slow_blend
    if cfg.w_supertrend_6h > 0.0:
        w_st6 = _supertrend_tf_weights(ohlcv_map, cfg, hours=6, mult=cfg.st_6h_mult)
        blended = blended + cfg.w_supertrend_6h * w_st6
    if cfg.w_supertrend_8h > 0.0:
        w_st8 = _supertrend_tf_weights(ohlcv_map, cfg, hours=8, mult=cfg.st_8h_mult)
        blended = blended + cfg.w_supertrend_8h * w_st8

    if cfg.use_dd_throttle:
        rets = closes.pct_change().fillna(0.0)
        port_ret = (blended.shift(1).fillna(0.0) * rets).sum(axis=1)
        shadow_eq = (1.0 + port_ret.clip(lower=-0.5)).cumprod()
        peak_eq = shadow_eq.cummax()
        dd = (peak_eq - shadow_eq) / peak_eq.replace(0.0, np.nan)
        throttle = (1.0 - ((dd - 0.15).clip(lower=0.0) / 0.20) * 0.55).clip(lower=0.45, upper=1.0)
        blended = blended.mul(throttle, axis=0)

    gross = blended.abs().sum(axis=1)
    cap = np.where(
        gross > cfg.max_gross_leverage, cfg.max_gross_leverage / np.maximum(gross, 1e-12), 1.0
    )
    return blended.mul(cap, axis=0)


def run_futures_pro_backtest(
    ohlcv_map: dict[str, pd.DataFrame],
    strategy_cfg: FuturesProConfig | None = None,
    backtest_cfg: FuturesBacktestConfig | None = None,
) -> FuturesBacktestResult:
    """Run full causal Futures Pro backtest with realistic fees, funding, and liquidation checks."""
    weights = generate_futures_pro_weights(ohlcv_map, strategy_cfg)
    return run_futures_portfolio_backtest(ohlcv_map, weights, backtest_cfg)
