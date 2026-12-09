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

from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from quant.backtest.futures_engine import (
    FuturesBacktestConfig,
    FuturesBacktestResult,
    FuturesSymbolConstraints,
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
    fast_reduce_every: int = Field(
        default=1,
        ge=0,
        description=(
            "Fast reduce-only de-risk cadence in bars "
            "(1 = hourly shrink on vol spike/vol brake; 0 = off)."
        ),
    )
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

    # --- Reduce-only crowding risk-throttle -------------------------------
    crowding_scope: Literal["off", "mkt_all_5m", "hybrid_mkt", "5m_only"] = Field(
        default="mkt_all_5m",
        description=(
            "Reduce-only crowding throttle scope: "
            "mkt_all_5m (default), hybrid_mkt, 5m_only, or off."
        ),
    )
    crowding_enter_thr: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "Entry threshold for crowding latch. None resolves to 0.90 (mkt_all_5m) or 1.35."
        ),
    )
    crowding_exit_thr: float | None = Field(
        default=None,
        ge=0.0,
        description=(
            "Release threshold for crowding latch. None resolves to 0.25 (mkt_all_5m) or 0.35."
        ),
    )
    crowding_cut_mult: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
        description="Reduce-only position multiplier while same-direction crowding is latched.",
    )
    crowding_max_hold: int = Field(
        default=48,
        ge=0,
        description="Max bars a crowding latch stays active before auto-release (0 = no cap).",
    )
    crowding_warmup_bars: int = Field(
        default=200,
        ge=1,
        description="Leading bars before crowding latch can activate.",
    )
    crowding_major_coins: tuple[str, ...] = Field(
        default=("BTC", "ETH", "SOL", "BNB", "XRP"),
        description="Major coins forming the 5-major market crowding index.",
    )
    oversold_short_rsi_thr: float = Field(
        default=35.0,
        ge=0.0,
        le=50.0,
        description=(
            "Causal 4h Wilder RSI threshold below which NEW short entries/adds are "
            "blocked (entry_block; 0 = disabled). Never touches existing shorts or longs."
        ),
    )
    oversold_short_rsi_hours: int = Field(
        default=4,
        ge=1,
        le=24,
        description="Completed bar timeframe in hours for oversold short RSI cooling.",
    )
    oversold_short_rsi_period: int = Field(
        default=14,
        ge=2,
        le=50,
        description="Wilder RSI period for oversold short cooling.",
    )

    def resolved_crowding_thresholds(self) -> tuple[float, float]:
        """Resolve effective (enter_thr, exit_thr) from scope defaults or overrides."""
        default_enter = 0.90 if self.crowding_scope == "mkt_all_5m" else 1.35
        default_exit = 0.25 if self.crowding_scope == "mkt_all_5m" else 0.35
        enter = default_enter if self.crowding_enter_thr is None else float(self.crowding_enter_thr)
        exit_ = default_exit if self.crowding_exit_thr is None else float(self.crowding_exit_thr)
        return enter, exit_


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
        if cfg.fast_reduce_every > 0 and int(epoch_hours[t]) % cfg.fast_reduce_every == 0:
            same_sign = (np.sign(tgt) == np.sign(cur)) & (cur != 0.0)
            shrink = same_sign & ((np.abs(cur) - np.abs(tgt)) >= cfg.turnover_buffer)
            if np.any(shrink):
                cur = np.where(shrink, tgt, cur)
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
    rets = closes.pct_change()
    bar_vol = rets.ewm(span=cfg.vol_span, min_periods=24, adjust=False).std().clip(lower=1e-4)
    daily_vol = bar_vol * np.sqrt(float(cfg.bars_per_day))

    direction = _chandelier_direction(ohlcv_map, cfg)
    dvol_mat = daily_vol.to_numpy(dtype=float)
    dir_mat = direction.to_numpy(dtype=float)

    n_rows, n_cols = dir_mat.shape
    w_mat = np.zeros((n_rows, n_cols), dtype=float)
    prev_dir = np.zeros(n_cols, dtype=float)
    held_w = np.zeros(n_cols, dtype=float)

    corr_factor = _portfolio_corr_factor(n_cols, cfg)
    per_coin_tvol = cfg.target_daily_vol / max(1.0, corr_factor)
    warmup = max(cfg.donchian_window, cfg.atr_window, cfg.vol_span) + 1

    epoch = pd.Timestamp("1970-01-01", tz=closes.index.tz)
    epoch_hours = ((closes.index - epoch) // pd.Timedelta(hours=1)).to_numpy(dtype=np.int64)

    for t in range(warmup, n_rows):
        for j in range(n_cols):
            dv = dvol_mat[t, j]
            if np.isnan(dv) or dv <= 1e-6:
                continue
            d = dir_mat[t, j]
            if d != prev_dir[j]:
                if d == 1.0:
                    held_w[j] = min(cfg.max_single_weight, per_coin_tvol / dv)
                elif d == -1.0:
                    held_w[j] = -min(cfg.max_single_weight, per_coin_tvol / dv)
                else:
                    held_w[j] = 0.0
                prev_dir[j] = d
            elif (
                cfg.fast_reduce_every > 0
                and d != 0.0
                and int(epoch_hours[t]) % cfg.fast_reduce_every == 0
            ):
                vol_cap_w = min(cfg.max_single_weight, per_coin_tvol / dv)
                if abs(held_w[j]) - vol_cap_w >= cfg.turnover_buffer:
                    held_w[j] = d * vol_cap_w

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

    s1 = _supertrend_direction(ohlcv_map, cfg, hours, mult)

    corr_f = _portfolio_corr_factor(cl_df.shape[1], cfg)
    per_tvol = cfg.st_target_daily_vol / max(1.0, corr_f)
    w_1h = pd.DataFrame(0.0, index=cl_df.index, columns=cl_df.columns)
    for coin in cl_df.columns:
        w_1h[coin] = (s1[coin] * (per_tvol / dv[coin])).clip(
            -cfg.max_single_weight, cfg.max_single_weight
        ).fillna(0.0)

    warmup = min(len(cl_df), max(cfg.st_warmup_bars, cfg.btc_slow_span))
    w_1h.iloc[:warmup] = 0.0
    w_1h = w_1h.mul(brake, axis=0)
    if cfg.use_btc_regime_filter:
        w_1h = _apply_btc_regime_filter(w_1h, cl_df, cfg)

    epoch = pd.Timestamp("1970-01-01", tz=cl_df.index.tz)
    epoch_hours = ((cl_df.index - epoch) // pd.Timedelta(hours=1)).to_numpy(dtype=np.int64)
    arr = w_1h.to_numpy(dtype=float)
    out = np.zeros_like(arr)
    cur = np.zeros(arr.shape[1], dtype=float)
    for t in range(warmup, len(arr)):
        tgt = arr[t]
        flip = np.sign(tgt) != np.sign(cur)
        if np.any(flip):
            cur = np.where(flip, tgt, cur)
        if cfg.fast_reduce_every > 0 and int(epoch_hours[t]) % cfg.fast_reduce_every == 0:
            same_sign = (np.sign(tgt) == np.sign(cur)) & (cur != 0.0)
            shrink = same_sign & ((np.abs(cur) - np.abs(tgt)) >= cfg.st_rebalance_buffer)
            if np.any(shrink):
                cur = np.where(shrink, tgt, cur)
        if int(epoch_hours[t]) % cfg.rebalance_every == 0:
            cur = np.where(np.abs(tgt - cur) >= cfg.st_rebalance_buffer, tgt, cur)
        out[t] = cur

    res = pd.DataFrame(out, index=cl_df.index, columns=cl_df.columns)
    g_sum = res.abs().sum(axis=1)
    cap_mult = np.where(
        g_sum > cfg.max_gross_leverage, cfg.max_gross_leverage / np.maximum(g_sum, 1e-12), 1.0
    )
    return res.mul(cap_mult, axis=0)


def _rolling_z(s: pd.Series, window: int, min_periods: int, std_floor: float) -> pd.Series:
    """Strictly causal rolling z-score clipped to [-6, 6]."""
    mean = s.rolling(window, min_periods=min_periods).mean()
    std = s.rolling(window, min_periods=min_periods).std(ddof=1).clip(lower=std_floor)
    return ((s - mean) / std).clip(-6.0, 6.0).fillna(0.0)


def align_causal_funding(
    funding_map: dict[str, pd.Series] | None,
    coins: Sequence[str],
    index: pd.DatetimeIndex,
    default_rate: float = 0.0001,
) -> dict[str, pd.Series]:
    """Align settled 8h funding rates onto `index` strictly without future peeking."""
    out: dict[str, pd.Series] = {}
    if index.empty:
        return {c: pd.Series(dtype=float, index=index) for c in coins}
    end_ts = index[-1]
    target_tz = index.tz
    for coin in coins:
        ser = funding_map.get(coin) if funding_map else None
        if ser is None or ser.empty:
            out[coin] = pd.Series(default_rate, index=index, dtype=float)
            continue
        s = ser.copy()
        s_idx = pd.to_datetime(s.index)
        if s_idx.tz != target_tz:
            if s_idx.tz is None and target_tz is not None:
                s_idx = s_idx.tz_localize(target_tz)
            elif s_idx.tz is not None and target_tz is None:
                s_idx = s_idx.tz_localize(None)
            else:
                s_idx = s_idx.tz_convert(target_tz)
        s.index = s_idx.floor("1min")
        s = s[s.index <= end_ts]
        s = s.loc[~s.index.duplicated(keep="last")].sort_index()
        if s.empty:
            out[coin] = pd.Series(default_rate, index=index, dtype=float)
            continue
        aligned = s.reindex(index.union(s.index)).sort_index().ffill().reindex(index)
        out[coin] = aligned.fillna(default_rate).astype(float)
    return out


def compute_crowding_scores(
    deriv_map: dict[str, pd.DataFrame],
    index: pd.DatetimeIndex,
    funding_map: dict[str, pd.Series] | None = None,
    coins: Sequence[str] | None = None,
) -> dict[str, pd.Series]:
    """Compute strictly causal crowding scores from OI, L/S ratio, perp premium, and funding."""
    target_coins = list(coins) if coins is not None else list(deriv_map.keys())
    if index.empty or not target_coins:
        return {}
    req_cols = ("sum_open_interest", "count_long_short_ratio", "premium_close")
    valid_coins = [
        c
        for c in target_coins
        if c in deriv_map and all(col in deriv_map[c].columns for col in req_cols)
    ]
    if not valid_coins:
        return {}

    fund_aligned = align_causal_funding(funding_map, valid_coins, index)
    out: dict[str, pd.Series] = {}
    for coin in valid_coins:
        df = deriv_map[coin].reindex(index)
        coin_oi = df["sum_open_interest"].ffill(limit=6)
        coin_oi_chg_4b = np.log(coin_oi.clip(lower=1e-9)).diff(4).clip(-0.5, 0.5).fillna(0.0)
        coin_oi_z_72b = _rolling_z(coin_oi_chg_4b, 72, 18, 1e-4)

        prem = df["premium_close"].ffill(limit=4).fillna(0.0)
        premium_z_72b = _rolling_z(prem, 72, 18, 1e-5)

        ls_raw = df["count_long_short_ratio"]
        glb_ls = np.log(ls_raw.ffill(limit=6).clip(lower=1e-4))
        global_ls_z = _rolling_z(glb_ls, 168, 36, 1e-4)

        funding_z = _rolling_z(fund_aligned[coin], 168, 24, 1e-5)
        score = 0.25 * (global_ls_z + premium_z_72b + coin_oi_z_72b + funding_z)
        insufficient = (coin_oi.notna().cumsum() < 18) | (ls_raw.notna().cumsum() < 36)
        out[coin] = score.where(~insufficient, 0.0)
    return out


def _run_crowding_latch(
    w_col: np.ndarray,
    cs_col: np.ndarray,
    enter_thr: float,
    exit_thr: float,
    cut_mult: float,
    max_hold: int,
    warmup_start: int = 200,
) -> tuple[np.ndarray, int, int]:
    """Strictly causal hysteresis reduce-only multiplier for one coin."""
    n = len(w_col)
    mult = np.ones(n, dtype=float)
    latched_dir = 0
    hold = 0
    cut_clamped = float(np.clip(cut_mult, 0.0, 1.0))

    for t in range(max(1, warmup_start), n):
        c_val = float(cs_col[t]) if np.isfinite(cs_col[t]) else 0.0
        if latched_dir != 0:
            hold += 1
            rel_long = latched_dir == 1 and c_val <= exit_thr
            rel_short = latched_dir == -1 and c_val >= -exit_thr
            if rel_long or rel_short or (max_hold > 0 and hold >= max_hold):
                latched_dir = 0
                hold = 0

        if latched_dir == 0:
            if c_val > enter_thr:
                latched_dir = 1
                hold = 0
            elif c_val < -enter_thr:
                latched_dir = -1
                hold = 0

        w_t = float(w_col[t])
        if latched_dir != 0 and w_t != 0.0 and (1 if w_t > 0.0 else -1) == latched_dir:
            mult[t] = cut_clamped

    return mult, latched_dir, hold


def _inactive_crowding_summary(
    cfg: FuturesProConfig,
    reason: str,
    majors_used: list[str] | None = None,
) -> dict[str, object]:
    enter_thr, exit_thr = cfg.resolved_crowding_thresholds()
    return {
        "scope": cfg.crowding_scope,
        "active": False,
        "reason": reason,
        "enter_thr": enter_thr,
        "exit_thr": exit_thr,
        "cut_mult": float(cfg.crowding_cut_mult),
        "mkt_cs_5m": None,
        "mkt_latched_dir": 0,
        "throttled_coins": [],
        "majors_used": majors_used or [],
    }


def apply_crowding_throttle(
    weights: pd.DataFrame,
    crowding_scores: dict[str, pd.Series] | None,
    cfg: FuturesProConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Apply strictly causal reduce-only crowding risk-throttle onto target weights."""
    ones = pd.DataFrame(1.0, index=weights.index, columns=weights.columns, dtype=float)
    if cfg.crowding_scope == "off":
        return weights.copy(), ones, _inactive_crowding_summary(cfg, "off")
    if not crowding_scores or weights.empty:
        return weights.copy(), ones, _inactive_crowding_summary(cfg, "no_data")

    majors_used = [c for c in cfg.crowding_major_coins if c in crowding_scores]
    if not majors_used:
        return weights.copy(), ones, _inactive_crowding_summary(cfg, "no_majors")

    enter_thr, exit_thr = cfg.resolved_crowding_thresholds()
    major_set = set(cfg.crowding_major_coins)
    mkt_cs_series = pd.DataFrame(
        {c: crowding_scores[c].reindex(weights.index) for c in majors_used}
    ).mean(axis=1)
    mkt_cs_arr = mkt_cs_series.to_numpy(dtype=float)

    _, mkt_latched_dir, _ = _run_crowding_latch(
        np.ones(len(mkt_cs_arr), dtype=float),
        mkt_cs_arr,
        enter_thr=enter_thr,
        exit_thr=exit_thr,
        cut_mult=cfg.crowding_cut_mult,
        max_hold=cfg.crowding_max_hold,
        warmup_start=cfg.crowding_warmup_bars,
    )

    w_out = weights.copy()
    mult_df = ones.copy()
    aligned_cache: dict[str, np.ndarray] = {}

    for col in weights.columns:
        if cfg.crowding_scope == "mkt_all_5m":
            cs_col: np.ndarray | None = mkt_cs_arr
        elif cfg.crowding_scope == "hybrid_mkt":
            if col in major_set and col in crowding_scores:
                cs_col = aligned_cache.setdefault(
                    col, crowding_scores[col].reindex(weights.index).to_numpy(dtype=float)
                )
            else:
                cs_col = mkt_cs_arr
        elif cfg.crowding_scope == "5m_only":
            if col in major_set and col in crowding_scores:
                cs_col = aligned_cache.setdefault(
                    col, crowding_scores[col].reindex(weights.index).to_numpy(dtype=float)
                )
            else:
                cs_col = None
        else:
            cs_col = None

        if cs_col is None:
            continue

        w_arr = weights[col].to_numpy(dtype=float)
        m_arr, _, _ = _run_crowding_latch(
            w_arr,
            cs_col,
            enter_thr=enter_thr,
            exit_thr=exit_thr,
            cut_mult=cfg.crowding_cut_mult,
            max_hold=cfg.crowding_max_hold,
            warmup_start=cfg.crowding_warmup_bars,
        )
        mult_df[col] = m_arr
        w_out[col] = w_arr * m_arr

    last_mkt_cs = float(mkt_cs_arr[-1]) if np.isfinite(mkt_cs_arr[-1]) else 0.0
    throttled_coins = [
        str(c)
        for c in weights.columns
        if float(mult_df[c].iloc[-1]) < 0.999 and abs(float(weights[c].iloc[-1])) > 1e-6
    ]
    last_idx = weights.index[-1]
    asof_iso = last_idx.isoformat() if hasattr(last_idx, "isoformat") else str(last_idx)

    summary: dict[str, object] = {
        "scope": cfg.crowding_scope,
        "active": True,
        "reason": "ok",
        "enter_thr": enter_thr,
        "exit_thr": exit_thr,
        "cut_mult": float(cfg.crowding_cut_mult),
        "mkt_cs_5m": round(last_mkt_cs, 4),
        "mkt_latched_dir": int(mkt_latched_dir),
        "throttled_coins": throttled_coins,
        "majors_used": majors_used,
        "asof": asof_iso,
    }
    return w_out, mult_df, summary


def compute_causal_rsi(
    ohlcv_map: dict[str, pd.DataFrame],
    index: pd.DatetimeIndex,
    *,
    hours: int = 4,
    period: int = 14,
) -> pd.DataFrame:
    """Compute strictly causal, extension-invariant Wilder RSI mapped to `index`."""
    out = pd.DataFrame(50.0, index=index, columns=list(ohlcv_map.keys()), dtype=float)
    if index.empty or not ohlcv_map:
        return out
    target_tz = index.tz
    epoch = pd.Timestamp("1970-01-01", tz=target_tz)

    for coin, df_raw in ohlcv_map.items():
        if "close" not in df_raw.columns:
            continue
        s = df_raw["close"].sort_index().dropna()
        if s.empty:
            continue
        if s.index.tz != target_tz:
            if s.index.tz is None and target_tz is not None:
                s.index = s.index.tz_localize(target_tz)
            elif s.index.tz is not None and target_tz is None:
                s.index = s.index.tz_localize(None)
            else:
                s.index = s.index.tz_convert(target_tz)

        if hours <= 1:
            closed = s.to_frame(name="close")
        else:
            bucket = (s.index - epoch) // pd.Timedelta(hours=hours)
            hour_off = pd.Series(
                ((s.index - epoch) // pd.Timedelta(hours=1)) % hours,
                index=s.index,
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


def apply_oversold_short_filter(
    weights: pd.DataFrame,
    rsi_df: pd.DataFrame,
    cfg: FuturesProConfig,
) -> tuple[pd.DataFrame, list[str]]:
    """Block NEW short entries or weight INCREASES when causal RSI < threshold.

    Preserves existing profitable short holds/reductions and never alters longs.
    """
    if cfg.oversold_short_rsi_thr <= 0.0 or weights.empty:
        return weights.copy(), []

    thr = float(cfg.oversold_short_rsi_thr)
    w_out = weights.copy()
    blocked_last: list[str] = []
    n_rows = len(w_out)

    for col in weights.columns:
        if col not in rsi_df.columns:
            continue
        w_arr = weights[col].to_numpy(dtype=float)
        rsi_arr = rsi_df[col].reindex(weights.index).fillna(50.0).to_numpy(dtype=float)
        out_col = np.empty(n_rows, dtype=float)
        prev_w = 0.0

        for t in range(n_rows):
            tgt = float(w_arr[t])
            if tgt >= 0.0 or not np.isfinite(rsi_arr[t]) or rsi_arr[t] >= thr:
                new_w = tgt
            else:
                is_short_entry_or_add = prev_w >= -1e-12 or abs(tgt) > abs(prev_w) + 1e-6
                if is_short_entry_or_add:
                    new_w = 0.0 if prev_w >= -1e-12 else prev_w
                    if t == n_rows - 1:
                        blocked_last.append(str(col))
                else:
                    new_w = tgt
            out_col[t] = new_w
            prev_w = new_w
        w_out[col] = out_col

    return w_out, blocked_last


def generate_futures_pro_weights(
    ohlcv_map: dict[str, pd.DataFrame],
    config: FuturesProConfig | None = None,
    *,
    crowding_scores: dict[str, pd.Series] | None = None,
    crowding_info_out: dict[str, object] | None = None,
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
    capped = blended.mul(cap, axis=0)

    oversold_blocked: list[str] = []
    if cfg.oversold_short_rsi_thr > 0.0 and not capped.empty:
        rsi_df = compute_causal_rsi(
            ohlcv_map,
            capped.index,
            hours=cfg.oversold_short_rsi_hours,
            period=cfg.oversold_short_rsi_period,
        )
        capped, oversold_blocked = apply_oversold_short_filter(capped, rsi_df, cfg)

    if crowding_scores is not None and cfg.crowding_scope != "off":
        capped, _, info = apply_crowding_throttle(capped, crowding_scores, cfg)
        if crowding_info_out is not None:
            crowding_info_out.update(info)
    elif crowding_info_out is not None:
        reason = "off" if cfg.crowding_scope == "off" else "no_data"
        crowding_info_out.update(_inactive_crowding_summary(cfg, reason))

    if crowding_info_out is not None:
        crowding_info_out["oversold_short_rsi_thr"] = float(cfg.oversold_short_rsi_thr)
        crowding_info_out["oversold_short_blocked"] = oversold_blocked

    return capped


def run_futures_pro_backtest(
    ohlcv_map: dict[str, pd.DataFrame],
    strategy_cfg: FuturesProConfig | None = None,
    backtest_cfg: FuturesBacktestConfig | None = None,
    *,
    funding_map: dict[str, pd.Series] | None = None,
    constraints: dict[str, FuturesSymbolConstraints] | None = None,
    use_intrabar_stops: bool = True,
    crowding_scores: dict[str, pd.Series] | None = None,
) -> FuturesBacktestResult:
    """Full causal Futures Pro backtest with realistic fees, funding, liquidation,
    intrabar Chandelier stop fills, realized per-symbol funding and exchange listing
    constraints (all fidelity layers optional; `use_intrabar_stops` is on by default).
    """
    weights = generate_futures_pro_weights(
        ohlcv_map, strategy_cfg, crowding_scores=crowding_scores
    )
    stops = None
    if use_intrabar_stops:
        cfg = strategy_cfg or FuturesProConfig()
        _, stops = _chandelier_direction_with_stops(ohlcv_map, cfg)
    return run_futures_portfolio_backtest(
        ohlcv_map,
        weights,
        backtest_cfg,
        funding_map=funding_map,
        stop_levels=stops,
        constraints=constraints,
    )


def _supertrend_direction(
    ohlcv_map: dict[str, pd.DataFrame],
    cfg: FuturesProConfig,
    hours: int,
    mult: float,
) -> pd.DataFrame:
    """Raw multi-hour Supertrend direction (+1/-1/0) mapped back to 1h bars."""
    cl_df = pd.DataFrame({k: v["close"] for k, v in ohlcv_map.items()}).sort_index().ffill()
    out = pd.DataFrame(0.0, index=cl_df.index, columns=cl_df.columns)
    target_tz = cl_df.index.tz
    epoch = pd.Timestamp("1970-01-01", tz=target_tz)

    for coin in cl_df.columns:
        df1 = ohlcv_map[coin][["open", "high", "low", "close"]].sort_index().dropna(
            subset=["high", "low", "close"]
        )
        if df1.empty:
            continue
        if df1.index.tz != target_tz:
            if df1.index.tz is None and target_tz is not None:
                df1.index = df1.index.tz_localize(target_tz)
            elif df1.index.tz is not None and target_tz is None:
                df1.index = df1.index.tz_localize(None)
            else:
                df1.index = df1.index.tz_convert(target_tz)

        bucket = (df1.index - epoch) // pd.Timedelta(hours=hours)
        hour_offset = pd.Series(
            ((df1.index - epoch) // pd.Timedelta(hours=1)) % hours,
            index=df1.index,
        )
        grp = df1.groupby(bucket)
        end_ts = pd.Series(df1.index, index=df1.index).groupby(bucket).last()
        last_offset = hour_offset.groupby(bucket).last()
        agg = pd.DataFrame(
            {
                "high": grp["high"].max(),
                "low": grp["low"].min(),
                "close": grp["close"].last(),
                "cnt": grp["close"].count(),
                "last_offset": last_offset,
                "end_ts": end_ts,
            }
        )
        # Keep any bucket that completed (either full `hours` bars or reached the
        # bucket's closing hour despite an intrabucket gap), while holding back
        # unfinished trailing buckets so extension invariance holds strictly.
        closed_mask = (agg["cnt"] == hours) | (agg["last_offset"] == hours - 1)
        agg = agg[closed_mask]
        if agg.empty:
            continue
        bucket_ids = agg.index.to_numpy(dtype=np.int64)
        agg = agg.set_index("end_ts")
        hi = agg["high"].to_numpy(dtype=float)
        lo = agg["low"].to_numpy(dtype=float)
        cl = agg["close"].to_numpy(dtype=float)
        if len(cl) <= cfg.st_atr_window + 2:
            continue

        pc = np.roll(cl, 1)
        pc[0] = cl[0]
        tr = np.maximum(hi - lo, np.maximum(np.abs(hi - pc), np.abs(lo - pc)))
        # Do not carry prior close across multi-bucket data gaps.
        gap_mask = np.zeros(len(cl), dtype=bool)
        gap_mask[1:] = (bucket_ids[1:] - bucket_ids[:-1]) > 1
        tr = np.where(gap_mask, hi - lo, tr)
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
    direction, _ = _chandelier_direction_with_stops(ohlcv_map, cfg)
    return direction


def _chandelier_core(
    ohlcv_map: dict[str, pd.DataFrame],
    cfg: FuturesProConfig,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, dict[str, float]]]:
    """Compute Chandelier position matrix, historical bar stops, and upcoming bar live stops.

    The level for bar ``t`` uses only data up to bar ``t-1`` (trailing extreme
    and ATR before the current bar is observed), so the backtest engine can fill an
    intrabar touch at the stop price without look-ahead. ``next_stops`` projects the
    same trailing stop formula from the last closed bar onto the upcoming live bar.
    """
    if not ohlcv_map:
        empty = pd.DataFrame()
        return empty, {}, {}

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
    stop_l = np.full((n_rows, n_cols), np.nan)
    stop_s = np.full((n_rows, n_cols), np.nan)
    pos = np.zeros(n_cols, dtype=float)
    ext = np.zeros(n_cols, dtype=float)
    trail = np.full(n_cols, np.nan)
    # A protective stop may fire on any bar, but a stop-out must not be followed by an
    # off-cadence re-entry: the sleeve waits for the next rebalance boundary.
    cadence = np.ones(n_rows, dtype=bool)
    if isinstance(closes.index, pd.DatetimeIndex) and int(cfg.rebalance_every) > 1:
        cadence = (closes.index.asi8 // 3_600_000_000_000) % int(cfg.rebalance_every) == 0
    blocked = np.zeros(n_cols, dtype=int)

    def _next_cadence(t: int) -> int:
        nxt = np.flatnonzero(cadence[t + 1 :])
        return int(t + 1 + nxt[0]) if len(nxt) else n_rows

    warmup = max(cfg.donchian_window, cfg.atr_window) + 1
    for t in range(warmup, n_rows):
        for j in range(n_cols):
            p = c_mat[t, j]
            a = atr_mat[t, j]
            a_prev = atr_mat[t - 1, j]
            # Protective stop for THIS bar, from state through the previous bar. The level
            # only ever ratchets toward the market, so an ATR expansion on an adverse move
            # can never push the stop further away than the level already in force.
            if pos[j] > 0.0 and np.isfinite(a_prev):
                lvl = ext[j] - cfg.atr_mult * a_prev
                if np.isfinite(trail[j]):
                    lvl = max(lvl, trail[j])
                trail[j] = lvl
                stop_l[t, j] = lvl
            elif pos[j] < 0.0 and np.isfinite(a_prev):
                lvl = ext[j] + cfg.atr_mult * a_prev
                if np.isfinite(trail[j]):
                    lvl = min(lvl, trail[j])
                trail[j] = lvl
                stop_s[t, j] = lvl
            if np.isnan(p) or np.isnan(a):
                continue
            if pos[j] == 0.0:
                if t < blocked[j]:
                    continue
                if p > hi_mat[t, j]:
                    pos[j] = 1.0
                    ext[j] = p
                    trail[j] = np.nan
                elif p < lo_mat[t, j]:
                    pos[j] = -1.0
                    ext[j] = p
                    trail[j] = np.nan
            elif pos[j] > 0.0:
                ext[j] = max(ext[j], p)
                if np.isfinite(trail[j]) and p <= trail[j]:
                    pos[j] = 0.0
                    ext[j] = 0.0
                    trail[j] = np.nan
                    blocked[j] = _next_cadence(t)
            elif pos[j] < 0.0:
                ext[j] = min(ext[j], p)
                if np.isfinite(trail[j]) and p >= trail[j]:
                    pos[j] = 0.0
                    ext[j] = 0.0
                    trail[j] = np.nan
                    blocked[j] = _next_cadence(t)
        out[t] = pos

    direction = pd.DataFrame(out, index=closes.index, columns=closes.columns)
    stops = {
        col: pd.DataFrame(
            {"long": stop_l[:, j], "short": stop_s[:, j]},
            index=closes.index,
        )
        for j, col in enumerate(closes.columns)
    }
    next_stops: dict[str, dict[str, float]] = {}
    if n_rows > 0:
        for j, col in enumerate(closes.columns):
            a_last = atr_mat[-1, j]
            if not np.isfinite(a_last) or pos[j] == 0.0:
                continue
            if pos[j] > 0.0:
                lvl = float(ext[j] - cfg.atr_mult * a_last)
                if np.isfinite(trail[j]):
                    lvl = max(lvl, float(trail[j]))
                if lvl > 0.0:
                    next_stops[str(col)] = {"long": round(lvl, 8)}
            elif pos[j] < 0.0:
                lvl = float(ext[j] + cfg.atr_mult * a_last)
                if np.isfinite(trail[j]):
                    lvl = min(lvl, float(trail[j]))
                if lvl > 0.0:
                    next_stops[str(col)] = {"short": round(lvl, 8)}
    return direction, stops, next_stops


def _chandelier_direction_with_stops(
    ohlcv_map: dict[str, pd.DataFrame],
    cfg: FuturesProConfig,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Chandelier position matrix PLUS the protective ATR-trail stop in force during each bar."""
    direction, stops, _ = _chandelier_core(ohlcv_map, cfg)
    return direction, stops


def compute_live_chandelier_stops(
    ohlcv_map: dict[str, pd.DataFrame],
    config: FuturesProConfig | None = None,
) -> dict[str, dict[str, float]]:
    """Compute causal Chandelier protective stop levels for the upcoming live 1h bar."""
    if not ohlcv_map:
        return {}
    _, _, next_stops = _chandelier_core(ohlcv_map, config or FuturesProConfig())
    return next_stops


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
