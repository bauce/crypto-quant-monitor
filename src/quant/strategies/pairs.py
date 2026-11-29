"""Cointegration analysis and causal rolling Z-Score pairs trading backtester."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator
from statsmodels.tsa.stattools import coint

from quant.backtest.metrics import HOURS_PER_YEAR, PerformanceMetrics, compute_metrics


class CointegrationResult(BaseModel):
    t_stat: float
    p_value: float
    is_cointegrated: bool
    hedge_ratio: float
    intercept: float


class PairsConfig(BaseModel):
    lookback: int = Field(ge=20, default=120)
    entry_z: float = Field(gt=0.0, default=2.0)
    exit_z: float = Field(ge=0.0, default=0.5)
    stop_z: float = Field(gt=0.0, default=4.0)
    initial_capital: float = Field(gt=0.0, default=10_000.0)
    taker_fee: float = Field(ge=0.0, default=0.0005)
    slippage: float = Field(ge=0.0, default=0.0002)
    periods_per_year: int = Field(default=HOURS_PER_YEAR, gt=0)

    @model_validator(mode="after")
    def validate_thresholds(self) -> PairsConfig:
        if self.exit_z >= self.entry_z:
            raise ValueError("exit_z must be strictly less than entry_z")
        if self.stop_z <= self.entry_z:
            raise ValueError("stop_z must be strictly greater than entry_z")
        return self


@dataclass
class PairsBacktestResult:
    equity_curve: pd.Series
    signals: pd.DataFrame
    cointegration: CointegrationResult
    metrics: PerformanceMetrics


def check_cointegration(
    price_a: pd.Series,
    price_b: pd.Series,
    significance: float = 0.05,
) -> CointegrationResult:
    """Run Engle-Granger cointegration test and OLS hedge ratio on log prices."""
    aligned = pd.concat([price_a.rename("a"), price_b.rename("b")], axis=1).dropna()
    if len(aligned) < 30:
        raise ValueError("Need at least 30 aligned observations for cointegration test")

    log_a = np.log(aligned["a"].to_numpy(dtype=float))
    log_b = np.log(aligned["b"].to_numpy(dtype=float))

    t_stat, p_value, _ = coint(log_a, log_b)
    beta, intercept = np.polyfit(log_b, log_a, deg=1)

    return CointegrationResult(
        t_stat=float(t_stat),
        p_value=float(p_value),
        is_cointegrated=bool(p_value < significance),
        hedge_ratio=float(beta),
        intercept=float(intercept),
    )


def compute_rolling_spread_zscore(
    price_a: pd.Series,
    price_b: pd.Series,
    lookback: int,
) -> pd.DataFrame:
    """Strictly causal rolling OLS hedge ratio, spread, and Z-score.

    At index `t`, only observations in `[t - lookback + 1, t]` are used.
    Modifying any price at index `> t` cannot change outputs at `<= t`.
    """
    aligned = pd.concat([price_a.rename("a"), price_b.rename("b")], axis=1).dropna()
    n = len(aligned)
    log_a = np.log(aligned["a"].to_numpy(dtype=float))
    log_b = np.log(aligned["b"].to_numpy(dtype=float))

    betas = np.full(n, np.nan, dtype=float)
    spreads = np.full(n, np.nan, dtype=float)
    zscores = np.full(n, np.nan, dtype=float)

    for t in range(lookback - 1, n):
        win_a = log_a[t - lookback + 1 : t + 1]
        win_b = log_b[t - lookback + 1 : t + 1]

        b_mean = win_b.mean()
        a_mean = win_a.mean()
        b_centered = win_b - b_mean
        denom = float(np.dot(b_centered, b_centered))
        if denom <= 1e-12:
            continue

        beta = float(np.dot(b_centered, win_a - a_mean) / denom)
        intercept = float(a_mean - beta * b_mean)
        win_spread = win_a - (intercept + beta * win_b)

        spread_mean = float(win_spread.mean())
        spread_std = float(win_spread.std(ddof=1))

        betas[t] = beta
        spreads[t] = float(win_spread[-1])
        zscores[t] = (win_spread[-1] - spread_mean) / spread_std if spread_std > 1e-12 else 0.0

    return pd.DataFrame(
        {
            "price_a": aligned["a"].to_numpy(dtype=float),
            "price_b": aligned["b"].to_numpy(dtype=float),
            "beta": betas,
            "spread": spreads,
            "zscore": zscores,
        },
        index=aligned.index,
    )


def run_pairs_backtest(
    price_a: pd.Series,
    price_b: pd.Series,
    config: PairsConfig,
) -> PairsBacktestResult:
    """Backtest a dollar-neutral rolling Z-Score pairs trading strategy with zero look-ahead."""
    coint_res = check_cointegration(price_a, price_b)
    df = compute_rolling_spread_zscore(price_a, price_b, lookback=config.lookback)

    n = len(df)
    z_arr = df["zscore"].to_numpy(dtype=float)
    beta_arr = df["beta"].to_numpy(dtype=float)
    pa = df["price_a"].to_numpy(dtype=float)
    pb = df["price_b"].to_numpy(dtype=float)

    positions = np.zeros(n, dtype=int)
    pos = 0
    for t in range(n):
        z = z_arr[t]
        if np.isnan(z):
            positions[t] = 0
            continue

        if pos == 0:
            if z <= -config.entry_z and z > -config.stop_z:
                pos = 1  # Long spread: Long A, Short beta * B
            elif z >= config.entry_z and z < config.stop_z:
                pos = -1  # Short spread: Short A, Long beta * B
        elif pos == 1:
            if z >= -config.exit_z or z <= -config.stop_z:
                pos = 0
        elif pos == -1:
            if z <= config.exit_z or z >= config.stop_z:
                pos = 0

        positions[t] = pos

    # Position decided at close of bar t earns return from bar t to bar t + 1
    equities = np.empty(n, dtype=float)
    equities[0] = config.initial_capital
    total_fees = 0.0
    total_trades = 0
    cost_rate = config.taker_fee + config.slippage

    for t in range(1, n):
        prev_pos = positions[t - 1]
        prev_beta = beta_arr[t - 1]
        eq = equities[t - 1]

        # Realized PnL from holding prev_pos across (t-1 -> t)
        if prev_pos != 0 and not np.isnan(prev_beta):
            ret_a = (pa[t] / pa[t - 1]) - 1.0
            ret_b = (pb[t] / pb[t - 1]) - 1.0
            # Normalize gross exposure to 1.0 of equity across both legs
            weight_sum = 1.0 + abs(prev_beta)
            w_a = 1.0 / weight_sum
            w_b = abs(prev_beta) / weight_sum
            sign_b = 1.0 if prev_beta >= 0 else -1.0
            bar_ret = prev_pos * (w_a * ret_a - w_b * sign_b * ret_b)
            eq = max(0.0, eq * (1.0 + bar_ret))

        # Transaction cost when changing position at close of bar t
        curr_pos = positions[t]
        if curr_pos != prev_pos:
            # Closing previous position and/or opening new position (gross notional = 1.0x equity)
            legs_turned = abs(curr_pos - prev_pos)
            fee = eq * cost_rate * legs_turned
            eq = max(0.0, eq - fee)
            total_fees += fee
            total_trades += 1

        equities[t] = eq

    df["position"] = positions
    equity_curve = pd.Series(equities, index=df.index, name="pairs_equity")
    metrics = compute_metrics(
        equity_curve,
        periods_per_year=config.periods_per_year,
        total_trades=total_trades,
        total_fees=total_fees,
    )
    return PairsBacktestResult(
        equity_curve=equity_curve,
        signals=df,
        cointegration=coint_res,
        metrics=metrics,
    )
