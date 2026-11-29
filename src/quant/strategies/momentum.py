"""Strictly causal Dual-EMA + ATR trailing-stop trend-following strategy backtester."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator

from quant.backtest.metrics import HOURS_PER_YEAR, PerformanceMetrics, compute_metrics


class TrendConfig(BaseModel):
    fast_span: int = Field(default=12, ge=2)
    slow_span: int = Field(default=48, ge=5)
    atr_window: int = Field(default=14, ge=2)
    atr_stop_mult: float = Field(default=2.5, gt=0.0)
    allow_short: bool = Field(default=False)
    initial_capital: float = Field(default=10_000.0, gt=0.0)
    taker_fee: float = Field(default=0.0005, ge=0.0)
    slippage: float = Field(default=0.0002, ge=0.0)
    periods_per_year: int = Field(default=HOURS_PER_YEAR, gt=0)

    @model_validator(mode="after")
    def validate_spans(self) -> TrendConfig:
        if self.fast_span >= self.slow_span:
            raise ValueError("fast_span must be strictly less than slow_span")
        return self


@dataclass
class TrendBacktestResult:
    equity_curve: pd.Series
    signals: pd.DataFrame
    metrics: PerformanceMetrics


def compute_atr(ohlcv: pd.DataFrame, window: int = 14) -> pd.Series:
    """Strictly causal Average True Range."""
    high = ohlcv["high"].astype(float)
    low = ohlcv["low"].astype(float)
    prev_close = ohlcv["close"].astype(float).shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window).mean()


def run_trend_backtest(ohlcv: pd.DataFrame, config: TrendConfig) -> TrendBacktestResult:
    """Backtest a causal Dual-EMA trend-following strategy with ATR trailing stop."""
    if ohlcv.empty or len(ohlcv) < config.slow_span + 2:
        raise ValueError("Not enough OHLCV bars for trend backtest")

    closes = ohlcv["close"].astype(float)
    ema_fast = closes.ewm(span=config.fast_span, adjust=False).mean()
    ema_slow = closes.ewm(span=config.slow_span, adjust=False).mean()
    atr = compute_atr(ohlcv, window=config.atr_window)

    c_arr = closes.to_numpy()
    f_arr = ema_fast.to_numpy()
    s_arr = ema_slow.to_numpy()
    atr_arr = atr.to_numpy()
    n = len(c_arr)

    positions = np.zeros(n, dtype=int)
    pos = 0
    trail_stop = 0.0

    for t in range(config.slow_span, n):
        price = c_arr[t]
        cur_atr = atr_arr[t] if not np.isnan(atr_arr[t]) else 0.0

        if pos == 0:
            if f_arr[t] > s_arr[t]:
                pos = 1
                trail_stop = price - config.atr_stop_mult * cur_atr
            elif config.allow_short and f_arr[t] < s_arr[t]:
                pos = -1
                trail_stop = price + config.atr_stop_mult * cur_atr
        elif pos == 1:
            trail_stop = max(trail_stop, price - config.atr_stop_mult * cur_atr)
            if f_arr[t] < s_arr[t] or price <= trail_stop:
                pos = 0
                trail_stop = 0.0
        elif pos == -1:
            trail_stop = min(trail_stop, price + config.atr_stop_mult * cur_atr)
            if f_arr[t] > s_arr[t] or price >= trail_stop:
                pos = 0
                trail_stop = 0.0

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

    equity_curve = pd.Series(equities, index=ohlcv.index, name="trend_equity")
    signals = pd.DataFrame(
        {
            "close": c_arr,
            "ema_fast": f_arr,
            "ema_slow": s_arr,
            "atr": atr_arr,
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
    return TrendBacktestResult(equity_curve=equity_curve, signals=signals, metrics=metrics)
