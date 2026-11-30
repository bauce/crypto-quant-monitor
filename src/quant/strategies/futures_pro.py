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
    """Tunable parameters for FuturesPro V5.

    The defaults below are the "robust" production tier. Return-sensitivity is
    concentrated in a handful of knobs: the engine blend weights
    (`w_tsmom` / `w_chandelier` / `w_supertrend_*`), the Chandelier `atr_mult`,
    and the Supertrend multipliers (`st_6h_mult` / `st_8h_mult`). Before changing
    any of these, re-run the 5-fold walk-forward plus a +/-20%/-50% sensitivity
    sweep: a Sharpe that spikes sharply around a single value is a strong
    overfitting signal, so prefer a value inside a flat plateau.
    """

    # --- Aligned multi-horizon TSMOM --------------------------------------
    slow_horizons: tuple[int, ...] = Field(
        default=(168, 336, 504), description="Slow momentum lookbacks in bars (7d/14d/21d)."
    )
    fast_confirm_span: int = Field(default=36, ge=4, description="Fast EMA span.")
    mid_confirm_span: int = Field(default=144, ge=12, description="Mid EMA span.")
    tsmom_tanh_scale: float = Field(
        default=0.9, gt=0.0, description="Tanh saturation on momentum z."
    )
    tsmom_min_score: float = Field(
        default=0.15, ge=0.0, le=1.0, description="Min |slow score| to keep a TSMOM position."
    )

    # --- 14-Day Chandelier Donchian breakout ------------------------------
    donchian_window: int = Field(default=336, ge=24, description="Donchian channel lookback (14d).")
    atr_window: int = Field(default=48, ge=10, description="ATR window for the Chandelier stop.")
    atr_mult: float = Field(
        default=5.5,
        gt=1.0,
        description="Chandelier stop width in ATRs. 5.5 is wide; 3-4 cuts DD at higher turnover.",
    )

    # --- Shared vol sizing / leverage / rebalancing -----------------------
    vol_span: int = Field(default=96, ge=12, description="EWMA vol span for inv-vol sizing.")
    target_daily_vol: float = Field(
        default=0.022, gt=0.005, le=0.15, description="Daily vol target for TSMOM/Chandelier."
    )
    max_gross_leverage: float = Field(
        default=1.75, gt=0.5, le=12.0, description="Gross leverage cap."
    )
    max_single_weight: float = Field(default=0.60, gt=0.1, le=3.0, description="Per-coin cap.")
    rebalance_every: int = Field(default=24, ge=1, description="Rebalance cadence in bars.")
    turnover_buffer: float = Field(
        default=0.06, ge=0.0, description="Hysteresis band (anti-churn)."
    )
    vol_brake_threshold: float = Field(
        default=1.5, gt=1.0, description="Vol ratio above which the panic brake scales down."
    )
    corr_anchor_coins: int = Field(
        default=8, ge=1, description="Coin count anchoring the normalizer."
    )
    corr_rho: float = Field(
        default=0.65, ge=0.0, lt=1.0, description="Assumed average pairwise correlation."
    )

    # --- Engine blend weights --------------------------------------------
    w_tsmom: float = Field(default=0.15, ge=0.0, le=1.0, description="Weight of TSMOM sleeve.")
    w_chandelier: float = Field(
        default=0.15, ge=0.0, le=1.0, description="Chandelier sleeve weight."
    )
    w_supertrend_6h: float = Field(
        default=0.30, ge=0.0, le=1.0, description="6h Supertrend weight."
    )
    w_supertrend_8h: float = Field(
        default=0.40, ge=0.0, le=1.0, description="8h Supertrend weight."
    )

    # --- Supertrend sleeves ----------------------------------------------
    st_atr_window: int = Field(default=14, ge=4, description="Supertrend ATR window.")
    st_6h_mult: float = Field(default=5.0, gt=1.0, description="6h Supertrend band multiplier.")
    st_8h_mult: float = Field(default=4.5, gt=1.0, description="8h Supertrend band multiplier.")
    st_target_daily_vol: float = Field(
        default=0.016, gt=0.005, le=0.15, description="Daily vol target for Supertrend sleeves."
    )
    st_vol_brake_threshold: float = Field(
        default=1.4, gt=1.0, description="Vol brake threshold for Supertrend sleeves."
    )
    st_rebalance_buffer: float = Field(
        default=0.08, ge=0.0, description="Weight-change threshold to rebalance a sleeve."
    )
    st_warmup_bars: int = Field(default=300, ge=24, description="Supertrend warmup bars.")
    st_max_buckets: int = Field(
        default=96,
        ge=24,
        description="Max multi-hour buckets fed to the Supertrend loop (bounds history).",
    )

    # --- BTC macro regime filter -----------------------------------------
    use_btc_regime_filter: bool = Field(
        default=True, description="Attenuate (not zero) weights opposing the BTC macro trend."
    )
    btc_fast_span: int = Field(default=72, ge=6, description="BTC trend fast EMA span.")
    btc_slow_span: int = Field(default=288, ge=24, description="BTC trend slow EMA span.")
    btc_filter_decay: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Max attenuation of opposing weights (1.0 = hard zero).",
    )
    btc_strength_scale: float = Field(
        default=0.02, gt=0.0, description="Relative gap at which the filter is full strength."
    )

    use_dd_throttle: bool = Field(default=False, description="Optional causal equity DD throttle.")
    bars_per_day: int = Field(default=24, gt=0, description="Bars per day for annualization.")


def _portfolio_corr_factor(n_coins: int, cfg: FuturesProConfig) -> float:
    """Portfolio variance normalizer anchored at `corr_anchor_coins` coins."""
    n = max(1, n_coins)
    return float(
        np.sqrt(max(1.0, n / cfg.corr_anchor_coins) * (1.0 + cfg.corr_rho * (n - 1)))
    )


def _btc_regime(closes: pd.DataFrame, cfg: FuturesProConfig) -> tuple[pd.Series, pd.Series]:
    """Return (direction, strength) of the BTC macro trend, strictly causal.

    ``direction`` is sign(fast - slow); ``strength`` is the |fast - slow| / slow
    relative gap normalized to [0, 1] by ``btc_strength_scale``. ``strength == 0``
    means no trend (filter inert); ``strength == 1`` applies the full decay.
    """
    btc_c = closes["BTC"] if "BTC" in closes.columns else closes.mean(axis=1)
    fast = btc_c.ewm(span=cfg.btc_fast_span, adjust=False).mean()
    slow = btc_c.ewm(span=cfg.btc_slow_span, adjust=False).mean()
    direction = np.sign(fast - slow)
    rel_gap = (fast - slow) / slow.replace(0.0, np.nan).abs()
    strength = (rel_gap.abs() / cfg.btc_strength_scale).clip(lower=0.0, upper=1.0).fillna(0.0)
    return direction, strength


def _apply_btc_regime_filter(
    weights: pd.DataFrame,
    closes: pd.DataFrame,
    cfg: FuturesProConfig,
) -> pd.DataFrame:
    """Attenuate weights that oppose the BTC macro trend, scaled by trend strength.

    Weights opposing a weak trend are barely touched; weights opposing a strong
    trend are scaled by ``1 - btc_filter_decay * strength``. This replaces the old
    hard zero-out, which over-punished valid counter-trend positions in range-bound
    regimes. With ``btc_filter_decay = 1.0`` the behaviour reduces to the old rule.
    """
    if not cfg.use_btc_regime_filter or cfg.btc_filter_decay <= 0.0:
        return weights.copy()
    btc_dir, btc_strength = _btc_regime(closes, cfg)
    out = weights.copy()
    for col in out.columns:
        oppose = (np.sign(out[col]) * btc_dir) < 0
        scale = (1.0 - cfg.btc_filter_decay * btc_strength).clip(lower=0.0, upper=1.0)
        out[col] = out[col].mul(scale.where(oppose, 1.0))
    return out


def _aligned_tsmom_score(
    ohlcv_map: dict[str, pd.DataFrame],
    cfg: FuturesProConfig,
) -> pd.DataFrame:
    """Raw aligned multi-horizon TSMOM score in [-1, 1] (before inverse-vol sizing)."""
    closes = pd.DataFrame({k: v["close"] for k, v in ohlcv_map.items()}).sort_index().ffill()
    rets = closes.pct_change()
    bar_vol = rets.ewm(span=cfg.vol_span, min_periods=24, adjust=False).std().clip(lower=1e-4)

    slow_score = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    for h in cfg.slow_horizons:
        mom_z = closes.pct_change(h) / (bar_vol * np.sqrt(float(h)))
        slow_score += np.tanh(mom_z * cfg.tsmom_tanh_scale) / len(cfg.slow_horizons)

    ema_fast = closes.ewm(span=cfg.fast_confirm_span, adjust=False).mean()
    ema_mid = closes.ewm(span=cfg.mid_confirm_span, adjust=False).mean()
    fast_dir = np.sign(ema_fast - ema_mid)

    disagree = (np.sign(slow_score) != fast_dir) | (slow_score.abs() < cfg.tsmom_min_score)
    return slow_score.where(~disagree, 0.0)


def _aligned_tsmom_weights(
    ohlcv_map: dict[str, pd.DataFrame],
    cfg: FuturesProConfig,
) -> pd.DataFrame:
    closes = pd.DataFrame({k: v["close"] for k, v in ohlcv_map.items()}).sort_index().ffill()
    rets = closes.pct_change()
    bar_vol = rets.ewm(span=cfg.vol_span, min_periods=24, adjust=False).std().clip(lower=1e-4)
    daily_vol = bar_vol * np.sqrt(float(cfg.bars_per_day))

    sig = _aligned_tsmom_score(ohlcv_map, cfg)

    n_coins = max(1, closes.shape[1])
    corr_factor = _portfolio_corr_factor(n_coins, cfg)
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
    brake = np.where(
        vol_ratio > cfg.vol_brake_threshold, cfg.vol_brake_threshold / vol_ratio, 1.0
    )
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

    corr_factor = _portfolio_corr_factor(n_cols, cfg)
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
    brake = np.where(vr > cfg.st_vol_brake_threshold, cfg.st_vol_brake_threshold / vr, 1.0)

    w_1h = pd.DataFrame(0.0, index=cl_df.index, columns=cl_df.columns)
    corr_f = _portfolio_corr_factor(cl_df.shape[1], cfg)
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
        # Bound the stateful Supertrend recursion to the most recent buckets so the
        # signal does not silently depend on arbitrarily old history (which also
        # keeps live (tail(2000)) and full-history backtests consistent).
        if len(agg) > cfg.st_max_buckets:
            agg = agg.iloc[-cfg.st_max_buckets:]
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

    warmup = min(len(cl_df), max(cfg.st_warmup_bars, cfg.btc_slow_span))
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
            cur = np.where(np.abs(tgt - cur) >= cfg.st_rebalance_buffer, tgt, cur)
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


def _supertrend_direction(
    ohlcv_map: dict[str, pd.DataFrame],
    cfg: FuturesProConfig,
    hours: int,
    mult: float,
) -> pd.DataFrame:
    """Raw multi-hour Supertrend direction (+1/-1/0) mapped back to 1h bars."""
    cl_df = pd.DataFrame({k: v["close"] for k, v in ohlcv_map.items()}).sort_index().ffill()
    out = pd.DataFrame(0.0, index=cl_df.index, columns=cl_df.columns)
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
        if len(agg) > cfg.st_max_buckets:
            agg = agg.iloc[-cfg.st_max_buckets:]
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
        out[coin] = s1

    return out


def _chandelier_direction(
    ohlcv_map: dict[str, pd.DataFrame],
    cfg: FuturesProConfig,
) -> pd.DataFrame:
    """Raw Chandelier Donchian position (+1/-1/0) without inverse-vol sizing."""
    closes = pd.DataFrame({k: v["close"] for k, v in ohlcv_map.items()}).sort_index().ffill()
    highs = pd.DataFrame({k: v["high"] for k, v in ohlcv_map.items()}).sort_index().ffill()
    lows = pd.DataFrame({k: v["low"] for k, v in ohlcv_map.items()}).sort_index().ffill()

    prior_hi = highs.shift(1).rolling(cfg.donchian_window, min_periods=cfg.donchian_window).max()
    prior_lo = lows.shift(1).rolling(cfg.donchian_window, min_periods=cfg.donchian_window).min()

    prev_c = closes.shift(1)
    tr = np.maximum(highs - lows, np.maximum((highs - prev_c).abs(), (lows - prev_c).abs()))
    atr = tr.rolling(cfg.atr_window, min_periods=cfg.atr_window).mean()

    c_mat = closes.to_numpy(dtype=float)
    hi_mat = prior_hi.to_numpy(dtype=float)
    lo_mat = prior_lo.to_numpy(dtype=float)
    atr_mat = atr.to_numpy(dtype=float)

    n_rows, n_cols = c_mat.shape
    out = np.zeros((n_rows, n_cols), dtype=float)
    pos = np.zeros(n_cols, dtype=float)
    ext = np.zeros(n_cols, dtype=float)

    warmup = max(cfg.donchian_window, cfg.atr_window) + 1
    for t in range(warmup, n_rows):
        for j in range(n_cols):
            p = c_mat[t, j]
            a = atr_mat[t, j]
            if np.isnan(p) or np.isnan(a):
                continue
            if pos[j] == 0.0:
                if p > hi_mat[t, j]:
                    pos[j] = 1.0
                    ext[j] = p
                elif p < lo_mat[t, j]:
                    pos[j] = -1.0
                    ext[j] = p
            elif pos[j] > 0.0:
                ext[j] = max(ext[j], p)
                if p <= ext[j] - cfg.atr_mult * a:
                    pos[j] = 0.0
                    ext[j] = 0.0
            elif pos[j] < 0.0:
                ext[j] = min(ext[j], p)
                if p >= ext[j] + cfg.atr_mult * a:
                    pos[j] = 0.0
                    ext[j] = 0.0
        out[t] = pos

    return pd.DataFrame(out, index=closes.index, columns=closes.columns)


def generate_futures_pro_score(
    ohlcv_map: dict[str, pd.DataFrame],
    config: FuturesProConfig | None = None,
) -> pd.DataFrame:
    """Raw FuturesPro trend signal in [-1, 1], WITHOUT inverse-vol sizing.

    Blends the aligned TSMOM score, the 6h/8h Supertrend direction and the
    Chandelier Donchian position (the same components as
    ``generate_futures_pro_weights``) into a single per-coin direction/strength
    score. The Fusion strategy uses this as its trend factor.
    """
    cfg = config or FuturesProConfig()
    closes = pd.DataFrame({k: v["close"] for k, v in ohlcv_map.items()}).sort_index().ffill()

    tsmom = _aligned_tsmom_score(ohlcv_map, cfg).fillna(0.0)
    st6 = _supertrend_direction(ohlcv_map, cfg, hours=6, mult=cfg.st_6h_mult)
    st8 = _supertrend_direction(ohlcv_map, cfg, hours=8, mult=cfg.st_8h_mult)
    chand = _chandelier_direction(ohlcv_map, cfg)

    score = (
        cfg.w_tsmom * tsmom
        + cfg.w_chandelier * chand
        + cfg.w_supertrend_6h * st6
        + cfg.w_supertrend_8h * st8
    )

    if cfg.use_btc_regime_filter:
        score = _apply_btc_regime_filter(score, closes, cfg)

    warmup = min(
        len(closes),
        max(max(cfg.slow_horizons), cfg.mid_confirm_span, cfg.donchian_window, cfg.st_warmup_bars),
    )
    score.iloc[:warmup] = 0.0
    return score.clip(lower=-1.0, upper=1.0)
