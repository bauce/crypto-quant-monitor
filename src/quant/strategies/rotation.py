"""Aggressive cross-sectional market leader momentum rotation backtester."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from quant.backtest.metrics import HOURS_PER_YEAR, PerformanceMetrics, compute_metrics


class RotationConfig(BaseModel):
    fast_lookback: int = Field(default=6, ge=1, description="Short-term burst lookback bars")
    slow_lookback: int = Field(default=24, ge=2, description="Medium-term momentum lookback bars")
    entry_score_threshold: float = Field(
        default=0.005,
        ge=0.0,
        description="Minimum composite momentum score to hold the top leader",
    )
    switch_buffer: float = Field(
        default=0.003,
        ge=0.0,
        description="Extra score margin required to switch from current leader to a new one",
    )
    initial_capital: float = Field(default=10_000.0, gt=0.0)
    taker_fee: float = Field(default=0.0005, ge=0.0)
    slippage: float = Field(default=0.0002, ge=0.0)
    periods_per_year: int = Field(default=HOURS_PER_YEAR, gt=0)


@dataclass
class RotationResult:
    equity_curve: pd.Series
    held_asset: pd.Series
    metrics: PerformanceMetrics


def generate_synthetic_multi_asset_prices(
    n_bars: int = 2000,
    seed: int = 33,
) -> pd.DataFrame:
    """Generate multi-asset hourly prices with rotating momentum regimes for offline testing."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n_bars, freq="1h", tz="UTC")
    symbols = ["BTC", "ETH", "SOL", "BNB"]
    bases = [60000.0, 2000.0, 100.0, 550.0]
    log_p = np.zeros((n_bars, len(symbols)), dtype=float)
    log_p[0] = np.log(bases)

    for t in range(1, n_bars):
        # Every 80 bars one asset gets a positive momentum drift regime
        leader_idx = (t // 80) % (len(symbols) + 1)
        shocks = rng.normal(0.0, 0.011, size=len(symbols))
        if leader_idx < len(symbols):
            shocks[leader_idx] += 0.0035
        else:
            shocks -= 0.0025  # Risk-off market-wide pullback regime
        log_p[t] = log_p[t - 1] + shocks

    return pd.DataFrame(np.exp(log_p), index=idx, columns=symbols)


def run_rotation_backtest(
    prices: pd.DataFrame,
    config: RotationConfig,
) -> RotationResult:
    """Backtest cross-sectional leader rotation across multiple crypto assets (zero look-ahead).

    At bar `t`, ranks all columns by composite momentum `(0.65 * fast_ret + 0.35 * slow_ret)`
    using prices up to `t`. Holds the #1 asset over `(t -> t + 1)` if its score exceeds
    `entry_score_threshold`, or moves to cash (USDT) when the entire market turns weak.
    """
    warmup = max(config.fast_lookback, config.slow_lookback)
    if prices.empty or len(prices) < warmup + 2 or prices.shape[1] < 2:
        raise ValueError("Need at least 2 assets and sufficient bars for rotation backtest")

    clean = prices.astype(float).ffill().dropna()
    fast_ret = clean.pct_change(config.fast_lookback)
    slow_ret = clean.pct_change(config.slow_lookback)
    scores = 0.65 * fast_ret + 0.35 * slow_ret

    p_mat = clean.to_numpy()
    s_mat = scores.to_numpy()
    cols = list(clean.columns)
    n, k = p_mat.shape

    held_idx = np.full(n, -1, dtype=int)  # -1 means Cash (USDT)
    cur_idx = -1

    for t in range(warmup, n):
        row_scores = s_mat[t]
        if np.isnan(row_scores).all():
            held_idx[t] = -1
            continue

        valid_scores = np.where(np.isnan(row_scores), -np.inf, row_scores)
        best_i = int(np.argmax(valid_scores))
        best_score = float(valid_scores[best_i])

        if cur_idx == -1:
            if best_score >= config.entry_score_threshold:
                cur_idx = best_i
        else:
            cur_score = float(valid_scores[cur_idx])
            if best_score < 0.0 and cur_score < 0.0:
                # Market-wide risk-off -> exit to USDT cash
                cur_idx = -1
            elif best_i != cur_idx and (best_score - cur_score) >= config.switch_buffer:
                cur_idx = best_i
            elif cur_score < -config.switch_buffer:
                cur_idx = best_i if best_score >= config.entry_score_threshold else -1

        held_idx[t] = cur_idx

    equities = np.empty(n, dtype=float)
    equities[0] = config.initial_capital
    total_fees = 0.0
    total_trades = 0
    leg_cost = config.taker_fee + config.slippage

    for t in range(1, n):
        eq = equities[t - 1]
        prev_i = held_idx[t - 1]
        if 0 <= prev_i < k:
            asset_ret = (p_mat[t, prev_i] / p_mat[t - 1, prev_i]) - 1.0
            eq = max(0.0, eq * (1.0 + asset_ret))

        next_i = held_idx[t]
        if next_i != prev_i:
            # Cash -> Asset = 1 leg; Asset A -> Asset B = 2 legs (sell A + buy B)
            legs = (1 if prev_i >= 0 else 0) + (1 if next_i >= 0 else 0)
            fee = eq * leg_cost * legs
            eq = max(0.0, eq - fee)
            total_fees += fee
            total_trades += 1

        equities[t] = eq

    held_names = pd.Series(
        [cols[i] if i >= 0 else "USDT" for i in held_idx],
        index=clean.index,
        name="held_asset",
    )
    equity_curve = pd.Series(equities, index=clean.index, name="rotation_equity")
    metrics = compute_metrics(
        equity_curve,
        periods_per_year=config.periods_per_year,
        total_trades=total_trades,
        total_fees=total_fees,
    )
    return RotationResult(equity_curve=equity_curve, held_asset=held_names, metrics=metrics)
