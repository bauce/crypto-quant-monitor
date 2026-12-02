"""Regime-aware multi-factor fusion strategy (Fusion V1).

Combines three strictly causal factor scores into per-coin target leverage weights:

1. **Trend** (long/short): the FuturesPro Supertrend/TSMOM/Chandelier signal
   (``generate_futures_pro_score``) — the proven trend engine — by default; an
   EMA+momentum score is available as a fallback (``trend_source``).
2. **Mean reversion** (long/short): short-window z-score, fading extreme spikes.
3. **Forecast drift** (long/short): Kalman velocity normalized by volatility — a
   one-step-ahead conditional drift "prediction" / direction confidence.

Plus a **smart-money confirmation** (volume-confirmed Donchian breakout) used to
*attenuate* (not open) positions that oppose the dominant flow.

The factor blend is sized by inverse volatility, capped per-coin and gross, and
passed through a turnover-buffer rebalancer. Dynamic rolling-Sharpe re-weighting
and the OHLCV-proxy macro regime overlay default OFF (they overfit / hurt OOS on
real data). Output is directly consumable by ``run_futures_portfolio_backtest``.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from quant.backtest.futures_engine import (
    FuturesBacktestConfig,
    FuturesBacktestResult,
    run_futures_portfolio_backtest,
)
from quant.strategies.denoise import kalman_filter
from quant.strategies.futures_alphas import _aligned_panel, _causal_vol
from quant.strategies.futures_pro import FuturesProConfig, generate_futures_pro_score
from quant.strategies.regime import RegimeConfig, detect_regime


class FusionConfig(BaseModel):
    """Tunable parameters for Fusion V1."""

    # --- base factor weights (blend before dynamic re-weighting) ----------
    # Evidence-tuned on real 18-coin 60/40 IS/OOS: trend-dominant with a small
    # reversal/forecast overlay keeps OOS Sharpe high while holding drawdown low
    # (reversal + forecast add churn without clear OOS edge when weighted higher).
    w_trend: float = Field(default=0.70, ge=0.0, le=1.0)
    w_reversal: float = Field(default=0.15, ge=0.0, le=1.0)
    w_forecast: float = Field(default=0.15, ge=0.0, le=1.0)
    w_whale: float = Field(default=0.10, ge=0.0, le=1.0)

    # --- trend ------------------------------------------------------------
    # trend_source selects the trend factor: the proven FuturesPro Supertrend+TSMOM
    # signal (default), or the lighter EMA+momentum score used by early Fusion V1.
    trend_source: Literal["ema_momentum", "futures_pro"] = "futures_pro"
    futures_pro: FuturesProConfig = Field(default_factory=FuturesProConfig)
    fast_span: int = Field(default=12, ge=2)
    slow_span: int = Field(default=48, ge=5)
    mom_span: int = Field(default=168, ge=8)
    vol_span: int = Field(default=48, ge=12)

    # --- mean reversion ---------------------------------------------------
    rev_window: int = Field(default=24, ge=5)
    rev_entry_z: float = Field(default=2.0, gt=0.0)

    # --- Kalman forecast / denoise ----------------------------------------
    kalman_q: float = Field(default=1e-4, gt=0.0)
    kalman_r: float = Field(default=1e-3, gt=0.0)
    forecast_scale: float = Field(default=2.0, gt=0.0)

    # --- smart-money (volume) confirmation --------------------------------
    vol_ratio_span: int = Field(default=72, ge=12)
    vol_ratio_min: float = Field(default=1.5, gt=1.0)
    whale_breakout_span: int = Field(default=96, ge=12)

    # --- dynamic weighting -------------------------------------------------
    # Dynamic rolling-Sharpe re-weighting overfits in-sample and hurts OOS on real
    # data, so it defaults OFF. Re-enable only with a dedicated walk-forward check.
    use_dynamic_weights: bool = Field(default=False)
    perf_window: int = Field(default=336, ge=24)

    # --- macro regime filter ----------------------------------------------
    # The OHLCV-proxy regime was net-negative in backtests; default OFF until real
    # cross-market data (SPX/DXY/GLD/VIX) is wired in. The machinery stays available.
    use_regime_filter: bool = Field(default=False)
    regime: RegimeConfig = Field(default_factory=RegimeConfig)
    regime_leverage_floor: float = Field(
        default=0.4, ge=0.0, le=1.0, description="Min leverage multiplier in risk-off."
    )

    # --- sizing / rebalancing ---------------------------------------------
    target_daily_vol: float = Field(default=0.015, gt=0.005, le=0.15)
    max_gross_leverage: float = Field(default=1.75, gt=0.5, le=12.0)
    max_single_weight: float = Field(default=0.6, gt=0.1, le=3.0)
    rebalance_every: int = Field(default=24, ge=1)
    turnover_buffer: float = Field(default=0.12, ge=0.0)
    bars_per_day: int = Field(default=24, gt=0)


def _trend_score(closes: pd.DataFrame, cfg: FusionConfig) -> pd.DataFrame:
    """Long/short trend score in [-1, 1] from momentum z + EMA agreement."""
    rets = closes.pct_change()
    bar_vol = _causal_vol(rets, span=cfg.vol_span)
    mom_z = closes.pct_change(cfg.mom_span) / (bar_vol * np.sqrt(float(cfg.mom_span)))
    mom_score = np.tanh(mom_z * 0.9)
    ema_f = closes.ewm(span=cfg.fast_span, adjust=False).mean()
    ema_s = closes.ewm(span=cfg.slow_span, adjust=False).mean()
    agree = np.sign(mom_score) == np.sign(ema_f - ema_s)
    weak = mom_score.abs() < 0.1
    return mom_score.where(agree & ~weak, 0.0)


def _reversal_score(closes: pd.DataFrame, cfg: FusionConfig) -> pd.DataFrame:
    """Short-term z-score mean reversion in [-1, 1], fading extreme spikes."""
    ma = closes.rolling(cfg.rev_window, min_periods=cfg.rev_window).mean()
    std = closes.rolling(cfg.rev_window, min_periods=cfg.rev_window).std(ddof=1)
    z = (closes - ma) / std.replace(0.0, np.nan)
    slow_ema = closes.ewm(span=max(cfg.slow_span * 2, cfg.rev_window), adjust=False).mean()
    score = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    score[(z <= -cfg.rev_entry_z) & (closes >= slow_ema * 0.97)] = 1.0
    score[(z >= cfg.rev_entry_z) & (closes <= slow_ema * 1.03)] = -1.0
    return score


def _forecast_score(closes: pd.DataFrame, cfg: FusionConfig) -> pd.DataFrame:
    """Kalman drift normalized by volatility -> direction confidence in [-1, 1]."""
    rets = closes.pct_change()
    vol = _causal_vol(rets, span=cfg.vol_span).clip(lower=1e-4)
    out = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    for col in closes.columns:
        logp = np.log(closes[col].replace(0.0, np.nan)).ffill()
        # Feed the filter only valid observations; leading NaNs (late-listed coins)
        # would otherwise poison the Kalman state for the whole series.
        valid = logp.notna().to_numpy()
        if not valid.any():
            continue
        _, vel = kalman_filter(logp.to_numpy(dtype=float)[valid], q=cfg.kalman_q, r=cfg.kalman_r)
        vel_s = pd.Series(vel, index=logp.index[valid]).reindex(closes.index)
        out[col] = np.tanh(vel_s / vol[col] * cfg.forecast_scale).fillna(0.0)
    return out


def _whale_score(ohlcv_map: dict[str, pd.DataFrame], cfg: FusionConfig) -> pd.DataFrame:
    """Volume-confirmed Donchian breakout (smart-money proxy) in {-1, 0, +1}."""
    closes = _aligned_panel(ohlcv_map, "close")
    highs = _aligned_panel(ohlcv_map, "high")
    lows = _aligned_panel(ohlcv_map, "low")
    volumes = _aligned_panel(ohlcv_map, "volume")
    med_vol = volumes.rolling(cfg.vol_ratio_span, min_periods=cfg.vol_ratio_span // 2).median()
    vol_ratio = volumes / med_vol.replace(0.0, np.nan)
    prior_hi = (
        highs.shift(1)
        .rolling(cfg.whale_breakout_span, min_periods=cfg.whale_breakout_span // 2)
        .max()
    )
    prior_lo = (
        lows.shift(1)
        .rolling(cfg.whale_breakout_span, min_periods=cfg.whale_breakout_span // 2)
        .min()
    )
    score = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    score[(closes > prior_hi) & (vol_ratio >= cfg.vol_ratio_min)] = 1.0
    score[(closes < prior_lo) & (vol_ratio >= cfg.vol_ratio_min)] = -1.0
    return score


def _dynamic_factor_weights(
    scores: dict[str, pd.DataFrame],
    closes: pd.DataFrame,
    base_weights: dict[str, float],
    cfg: FusionConfig,
) -> dict[str, pd.Series]:
    """Per-timestamp factor weights via a causal softmax over rolling Sharpe."""
    rets = closes.pct_change().fillna(0.0)
    sharpes: dict[str, pd.Series] = {}
    for name, sig in scores.items():
        factor_ret = (sig.shift(1).fillna(0.0) * rets).mean(axis=1)
        mean = factor_ret.rolling(cfg.perf_window, min_periods=24).mean()
        std = factor_ret.rolling(cfg.perf_window, min_periods=24).std()
        sharpes[name] = (mean / std.replace(0.0, np.nan)).fillna(0.0)

    names = list(scores.keys())
    sh = np.stack([sharpes[n].to_numpy(dtype=float) for n in names], axis=0)  # (F, T)
    exp = np.exp(np.clip(sh, -5.0, 5.0))
    soft = exp / exp.sum(axis=0, keepdims=True)
    base = np.array([base_weights[n] for n in names], dtype=float)[:, None]
    w = base * soft
    w = w / w.sum(axis=0, keepdims=True)
    return {name: pd.Series(w[i], index=closes.index) for i, name in enumerate(names)}


def generate_fusion_weights(
    ohlcv_map: dict[str, pd.DataFrame],
    config: FusionConfig | None = None,
) -> pd.DataFrame:
    """Compute strictly causal target futures leverage weights for each coin."""
    cfg = config or FusionConfig()
    closes = _aligned_panel(ohlcv_map, "close")

    trend = (
        generate_futures_pro_score(ohlcv_map, cfg.futures_pro)
        if cfg.trend_source == "futures_pro"
        else _trend_score(closes, cfg)
    )
    scores: dict[str, pd.DataFrame] = {
        "trend": trend,
        "reversal": _reversal_score(closes, cfg),
        "forecast": _forecast_score(closes, cfg),
    }
    whale = _whale_score(ohlcv_map, cfg)

    if cfg.use_dynamic_weights:
        dyn = _dynamic_factor_weights(
            scores,
            closes,
            {"trend": cfg.w_trend, "reversal": cfg.w_reversal, "forecast": cfg.w_forecast},
            cfg,
        )
        blended = sum(scores[name].mul(dyn[name], axis=0) for name in scores)
    else:
        blended = (
            cfg.w_trend * scores["trend"]
            + cfg.w_reversal * scores["reversal"]
            + cfg.w_forecast * scores["forecast"]
        )

    # Smart-money confirmation: attenuate (not zero) positions opposing the flow.
    oppose = (np.sign(blended) * np.sign(whale)) < 0
    attenuation = (1.0 - cfg.w_whale * whale.abs()).clip(lower=0.0, upper=1.0)
    blended = blended.mul(attenuation.where(oppose, 1.0))

    # Inverse-volatility sizing.
    rets = closes.pct_change()
    daily_vol = _causal_vol(rets, span=cfg.vol_span) * np.sqrt(float(cfg.bars_per_day))
    n_coins = max(1, closes.shape[1])
    corr_factor = float(np.sqrt(max(1.0, n_coins / 8.0) * (1.0 + 0.65 * (n_coins - 1))))
    per_coin_tvol = cfg.target_daily_vol / max(1.0, corr_factor)
    inv_vol = (per_coin_tvol / daily_vol.clip(lower=1e-4)).fillna(0.0)
    raw_w = blended.mul(inv_vol)

    raw_w = raw_w.clip(lower=-cfg.max_single_weight, upper=cfg.max_single_weight)
    gross = raw_w.abs().sum(axis=1)
    cap = np.where(
        gross > cfg.max_gross_leverage, cfg.max_gross_leverage / np.maximum(gross, 1e-12), 1.0
    )
    raw_w = raw_w.mul(cap, axis=0)

    # Macro regime overlay: scale down gross leverage in risk-off (crisis/bear).
    if cfg.use_regime_filter:
        regime = detect_regime(closes, cfg.regime)
        risk_off = (-regime).clip(lower=0.0)
        lev_mult = (
            1.0 - (1.0 - cfg.regime_leverage_floor) * risk_off
        ).clip(lower=cfg.regime_leverage_floor, upper=1.0)
        raw_w = raw_w.mul(lev_mult, axis=0)

    warmup = max(
        cfg.mom_span,
        cfg.slow_span,
        cfg.rev_window,
        cfg.vol_span,
        cfg.whale_breakout_span,
    )
    if cfg.trend_source == "futures_pro":
        # The FuturesPro trend score needs its own warmup (longest slow horizon,
        # Donchian window and Supertrend warmup bars); without this the fusion
        # would trade reversal+forecast only (no trend) during those bars.
        warmup = max(
            warmup,
            max(cfg.futures_pro.slow_horizons),
            cfg.futures_pro.mid_confirm_span,
            cfg.futures_pro.donchian_window,
            cfg.futures_pro.st_warmup_bars,
        )
    raw_w = raw_w.fillna(0.0)
    raw_w.iloc[:warmup] = 0.0

    # Turnover-buffer rebalancing (strictly causal, absolute-hour cadence +
    # immediate intra-day exits/flips and flat startup seeding).
    epoch = pd.Timestamp("1970-01-01", tz=closes.index.tz)
    epoch_hours = ((closes.index - epoch) // pd.Timedelta(hours=1)).to_numpy(dtype=np.int64)
    w_arr = np.nan_to_num(raw_w.to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    out = np.zeros_like(w_arr)
    cur = np.zeros(w_arr.shape[1], dtype=float)
    for t in range(warmup, len(w_arr)):
        tgt = w_arr[t]
        exit_mask = (tgt == 0.0) & (cur != 0.0)
        if np.any(exit_mask):
            cur = np.where(exit_mask, 0.0, cur)
        intraday_flip = (cur != 0.0) & (tgt != 0.0) & (np.sign(tgt) != np.sign(cur))
        if np.any(intraday_flip):
            cur = np.where(intraday_flip, tgt, cur)
        seed_flat = t == warmup and not np.any(cur != 0.0)
        if seed_flat or int(epoch_hours[t]) % cfg.rebalance_every == 0:
            diff = np.abs(tgt - cur)
            flip = np.sign(tgt) != np.sign(cur)
            cur = np.where((diff >= cfg.turnover_buffer) | flip, tgt, cur)
        out[t] = cur

    return pd.DataFrame(out, index=closes.index, columns=closes.columns)


def run_fusion_backtest(
    ohlcv_map: dict[str, pd.DataFrame],
    strategy_cfg: FusionConfig | None = None,
    backtest_cfg: FuturesBacktestConfig | None = None,
) -> FuturesBacktestResult:
    """Run a full causal Fusion backtest with realistic fees, funding, and liquidation."""
    weights = generate_fusion_weights(ohlcv_map, strategy_cfg)
    return run_futures_portfolio_backtest(ohlcv_map, weights, backtest_cfg)
