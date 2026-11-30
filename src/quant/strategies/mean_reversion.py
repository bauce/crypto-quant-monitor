"""Strictly causal Bollinger Bands + RSI mean-reversion strategy backtester."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from quant.backtest.metrics import HOURS_PER_YEAR, PerformanceMetrics, compute_metrics


class MeanReversionConfig(BaseModel):
    bb_window: int = Field(default=24, ge=5)
    bb_std: float = Field(default=2.0, gt=0.0)
    rsi_window: int = Field(default=14, ge=2)
    rsi_oversold: float = Field(default=32.0, gt=0.0, lt=50.0)
    rsi_overbought: float = Field(default=68.0, gt=50.0, lt=100.0)
    allow_short: bool = Field(default=True)
    stop_loss_pct: float = Field(default=0.04, gt=0.0, lt=1.0)
    initial_capital: float = Field(default=10_000.0, gt=0.0)
    taker_fee: float = Field(default=0.0005, ge=0.0)
    slippage: float = Field(default=0.0002, ge=0.0)
    periods_per_year: int = Field(default=HOURS_PER_YEAR, gt=0)


@dataclass
class MeanReversionResult:
    equity_curve: pd.Series
    signals: pd.DataFrame
    metrics: PerformanceMetrics


def compute_rsi(closes: pd.Series, window: int = 14) -> pd.Series:
    """Strictly causal Wilder-style RSI with explicit zero-denominator handling.

    Branches (instead of letting avg_loss==0 become NaN and silently fall back to 50):
    - avg_loss == 0 and avg_gain > 0  -> pure uptrend -> RSI 100.0
    - avg_gain == 0 and avg_loss > 0  -> pure downtrend -> RSI 0.0
    - avg_gain == 0 and avg_loss == 0 -> flat series -> neutral 50.0
    Warmup rows (min_periods not yet reached, NaN averages) also map to neutral 50.
    """
    delta = closes.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.mask((avg_loss == 0.0) & (avg_gain > 0.0), 100.0)
    rsi = rsi.mask((avg_gain == 0.0) & (avg_loss > 0.0), 0.0)
    rsi = rsi.mask((avg_gain == 0.0) & (avg_loss == 0.0), 50.0)
    return rsi.fillna(50.0)


def run_mean_reversion_backtest(
    ohlcv: pd.DataFrame,
    config: MeanReversionConfig,
) -> MeanReversionResult:
    """Backtest a causal Bollinger + RSI mean-reversion strategy."""
    if ohlcv.empty or len(ohlcv) < max(config.bb_window, config.rsi_window) + 2:
        raise ValueError("Not enough OHLCV bars for mean reversion backtest")

    closes = ohlcv["close"].astype(float)
    ma = closes.rolling(config.bb_window).mean()
    std = closes.rolling(config.bb_window).std(ddof=1)
    upper = ma + config.bb_std * std
    lower = ma - config.bb_std * std
    rsi = compute_rsi(closes, window=config.rsi_window)

    c_arr = closes.to_numpy()
    ma_arr = ma.to_numpy()
    up_arr = upper.to_numpy()
    lo_arr = lower.to_numpy()
    rsi_arr = rsi.to_numpy()
    n = len(c_arr)

    positions = np.zeros(n, dtype=int)
    pos = 0
    entry_price = 0.0

    for t in range(n):
        if np.isnan(ma_arr[t]) or np.isnan(up_arr[t]):
            positions[t] = 0
            continue

        price = c_arr[t]
        if pos == 0:
            if price <= lo_arr[t] and rsi_arr[t] <= config.rsi_oversold:
                pos = 1
                entry_price = price
            elif config.allow_short and price >= up_arr[t] and rsi_arr[t] >= config.rsi_overbought:
                pos = -1
                entry_price = price
        elif pos == 1:
            hit_stop = entry_price > 0 and (price / entry_price - 1.0) <= -config.stop_loss_pct
            if price >= ma_arr[t] or hit_stop:
                pos = 0
                entry_price = 0.0
        elif pos == -1:
            hit_stop = entry_price > 0 and (entry_price / price - 1.0) <= -config.stop_loss_pct
            if price <= ma_arr[t] or hit_stop:
                pos = 0
                entry_price = 0.0

        positions[t] = pos

    equities = np.empty(n, dtype=float)
    equities[0] = config.initial_capital
    total_fees = 0.0
    total_trades = 0
    cost_rate = config.taker_fee + config.slippage

    for t in range(1, n):
        eq = equities[t - 1]
        prev_pos = positions[t - 1]
        if prev_pos != 0:
            bar_ret = (c_arr[t] / c_arr[t - 1]) - 1.0
            eq = max(0.0, eq * (1.0 + prev_pos * bar_ret))

        if positions[t] != prev_pos:
            turnover = abs(positions[t] - prev_pos)
            fee = eq * cost_rate * turnover
            eq = max(0.0, eq - fee)
            total_fees += fee
            total_trades += 1

        equities[t] = eq

    equity_curve = pd.Series(equities, index=ohlcv.index, name="mean_reversion_equity")
    signals = pd.DataFrame(
        {
            "close": c_arr,
            "ma": ma_arr,
            "upper": up_arr,
            "lower": lo_arr,
            "rsi": rsi_arr,
            "position": positions,
        },
        index=ohlcv.index,
    )
    metrics = compute_metrics(
        equity_curve,
        periods_per_year=config.periods_per_year,
        total_trades=total_trades,
        total_fees=total_fees,
    )
    return MeanReversionResult(equity_curve=equity_curve, signals=signals, metrics=metrics)
