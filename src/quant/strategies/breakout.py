"""Aggressive Donchian channel + momentum breakout strategy with tight trailing stop."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from quant.backtest.metrics import HOURS_PER_YEAR, PerformanceMetrics, compute_metrics


class BreakoutConfig(BaseModel):
    channel_window: int = Field(default=16, ge=3, description="Lookback bars for high/low channel")
    roc_window: int = Field(default=6, ge=1, description="Momentum rate-of-change lookback")
    min_roc_threshold: float = Field(
        default=0.004,
        ge=0.0,
        description="Minimum momentum burst required to confirm breakout (e.g. 0.4%)",
    )
    trailing_stop_pct: float = Field(
        default=0.018,
        gt=0.0,
        lt=0.5,
        description="Tight trailing stop from peak/trough price (e.g. 1.8%)",
    )
    allow_short: bool = Field(default=True)
    leverage: float = Field(default=1.5, gt=0.0, le=5.0)
    initial_capital: float = Field(default=10_000.0, gt=0.0)
    taker_fee: float = Field(default=0.0005, ge=0.0)
    slippage: float = Field(default=0.0002, ge=0.0)
    periods_per_year: int = Field(default=HOURS_PER_YEAR, gt=0)


@dataclass
class BreakoutResult:
    equity_curve: pd.Series
    signals: pd.DataFrame
    metrics: PerformanceMetrics


def run_breakout_backtest(
    ohlcv: pd.DataFrame,
    config: BreakoutConfig,
) -> BreakoutResult:
    """Backtest an aggressive channel + momentum breakout strategy (strictly causal).

    At bar `t`, channel high/low is computed over `[t - channel_window, t - 1]`
    (strictly prior bars) and compared against `close[t]`. Position decided at
    bar `t` close earns the return from `t` to `t + 1`.
    """
    warmup = max(config.channel_window, config.roc_window) + 1
    if ohlcv.empty or len(ohlcv) < warmup + 2:
        raise ValueError("Not enough OHLCV bars for breakout backtest")

    closes = ohlcv["close"].astype(float)
    highs = ohlcv["high"].astype(float)
    lows = ohlcv["low"].astype(float)

    # Prior-bar Donchian channel (shifted by 1 so close[t] can break above prior N-bar high)
    upper_chan = highs.shift(1).rolling(config.channel_window).max()
    lower_chan = lows.shift(1).rolling(config.channel_window).min()
    roc = closes.pct_change(config.roc_window)

    c_arr = closes.to_numpy()
    up_arr = upper_chan.to_numpy()
    lo_arr = lower_chan.to_numpy()
    roc_arr = roc.to_numpy()
    n = len(c_arr)

    positions = np.zeros(n, dtype=int)
    pos = 0
    peak_price = 0.0
    trough_price = 0.0

    for t in range(warmup, n):
        price = c_arr[t]
        up_lv = up_arr[t]
        lo_lv = lo_arr[t]
        mom = roc_arr[t]
        if np.isnan(up_lv) or np.isnan(lo_lv) or np.isnan(mom):
            # Force a full flat reset on missing indicator bars: emitting 0 while
            # keeping the internal pos/peak state would leak the pre-gap position
            # into the first post-gap bar. The equity loop charges the nonzero ->
            # zero transition (trade + fee), keeping accounting consistent.
            pos = 0
            peak_price = 0.0
            trough_price = 0.0
            positions[t] = 0
            continue

        if pos == 0:
            if price > up_lv and mom >= config.min_roc_threshold:
                pos = 1
                peak_price = price
            elif config.allow_short and price < lo_lv and mom <= -config.min_roc_threshold:
                pos = -1
                trough_price = price
        elif pos == 1:
            peak_price = max(peak_price, price)
            stop_lv = peak_price * (1.0 - config.trailing_stop_pct)
            if price <= stop_lv or price < lo_lv:
                pos = 0
                peak_price = 0.0
        elif pos == -1:
            trough_price = min(trough_price, price)
            stop_lv = trough_price * (1.0 + config.trailing_stop_pct)
            if price >= stop_lv or price > up_lv:
                pos = 0
                trough_price = 0.0

        positions[t] = pos

    equities = np.empty(n, dtype=float)
    equities[0] = config.initial_capital
    total_fees = 0.0
    total_trades = 0
    cost_rate = (config.taker_fee + config.slippage) * config.leverage

    for t in range(1, n):
        eq = equities[t - 1]
        prev_pos = positions[t - 1]
        if prev_pos != 0:
            bar_ret = (c_arr[t] / c_arr[t - 1]) - 1.0
            eq = max(0.0, eq * (1.0 + prev_pos * config.leverage * bar_ret))

        if positions[t] != prev_pos:
            turnover = abs(positions[t] - prev_pos)
            fee = eq * cost_rate * turnover
            eq = max(0.0, eq - fee)
            total_fees += fee
            total_trades += 1

        equities[t] = eq

    equity_curve = pd.Series(equities, index=ohlcv.index, name="breakout_equity")
    signals = pd.DataFrame(
        {
            "close": c_arr,
            "upper_channel": up_arr,
            "lower_channel": lo_arr,
            "roc": roc_arr,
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
    return BreakoutResult(equity_curve=equity_curve, signals=signals, metrics=metrics)
