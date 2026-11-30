"""Crypto market regime detection from OHLCV.

A transparent, OHLCV-only proxy for the global macro regime. It combines three
strictly causal components into a single per-timestamp score in [-1, 1]:

* **Trend** (BTC / universe-average): fast-vs-slow EMA gap -> direction + strength.
* **Breadth**: fraction of coins above their slow EMA -> broad vs narrow market.
* **Drawdown risk-off**: BTC drawdown from its rolling peak -> crisis / risk-off.

``+1`` means risk-on (broad uptrend), ``-1`` means risk-off (drawdown / bear).

The caller can later swap in real cross-market data (SPX / DXY / GLD / VIX) by
feeding an equivalent score series; the interface stays the same.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


class RegimeConfig(BaseModel):
    fast_span: int = Field(default=72, ge=6, description="Fast EMA span for trend.")
    slow_span: int = Field(default=288, ge=24, description="Slow EMA span for trend/breadth.")
    dd_span: int = Field(default=720, ge=48, description="Rolling peak window for drawdown.")
    dd_threshold: float = Field(
        default=0.15, gt=0.0, lt=1.0, description="Drawdown that maps to full risk-off."
    )
    trend_scale: float = Field(
        default=0.02, gt=0.0, description="Relative EMA gap for full trend strength."
    )
    w_trend: float = Field(default=0.50, ge=0.0, le=1.0, description="Trend component weight.")
    w_breadth: float = Field(default=0.25, ge=0.0, le=1.0, description="Breadth component weight.")
    w_risk_off: float = Field(
        default=0.25, ge=0.0, le=1.0, description="Drawdown/risk-off component weight."
    )


def detect_regime(
    closes: pd.DataFrame,
    cfg: RegimeConfig | None = None,
) -> pd.Series:
    """Return a per-timestamp regime score in [-1, 1] (+1 risk-on, -1 risk-off)."""
    cfg = cfg or RegimeConfig()

    btc = closes["BTC"] if "BTC" in closes.columns else closes.mean(axis=1)
    fast = btc.ewm(span=cfg.fast_span, adjust=False).mean()
    slow = btc.ewm(span=cfg.slow_span, adjust=False).mean()
    trend = np.tanh((fast - slow) / slow.replace(0.0, np.nan).abs() / cfg.trend_scale)

    peak = btc.rolling(cfg.dd_span, min_periods=cfg.dd_span // 2).max()
    drawdown = (peak - btc) / peak.replace(0.0, np.nan)
    risk_off = (drawdown / cfg.dd_threshold).clip(lower=0.0, upper=1.0)

    slow_ma = closes.ewm(span=cfg.slow_span, adjust=False).mean()
    above_ratio = (closes > slow_ma).sum(axis=1) / max(1, closes.shape[1])
    breadth = 2.0 * above_ratio - 1.0

    score = cfg.w_trend * trend + cfg.w_breadth * breadth - cfg.w_risk_off * risk_off
    return score.clip(lower=-1.0, upper=1.0).fillna(0.0)
