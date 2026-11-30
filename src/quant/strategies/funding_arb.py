"""Delta-neutral Spot + Perpetual Funding Rate Arbitrage backtester."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator

from quant.backtest.metrics import PerformanceMetrics, compute_metrics

FUNDING_PERIODS_PER_YEAR = 365 * 3  # Crypto perp funding settles every 8 hours (3x/day)


class FundingArbConfig(BaseModel):
    entry_annualized_rate: float = Field(
        default=0.10,
        ge=0.0,
        description="Enter delta-neutral position when annualized funding >= this rate (e.g. 10%)",
    )
    exit_annualized_rate: float = Field(
        default=0.02,
        description="Exit position when annualized funding drops below this rate (e.g. 2%)",
    )
    initial_capital: float = Field(default=10_000.0, gt=0.0)
    taker_fee: float = Field(default=0.0005, ge=0.0)
    slippage: float = Field(default=0.0002, ge=0.0)
    leverage_margin_ratio: float = Field(
        default=0.5,
        gt=0.0,
        le=1.0,
        description="Fraction of capital deployed per leg (0.5 = 1x spot + 1x perp hedged)",
    )

    @model_validator(mode="after")
    def validate_thresholds(self) -> FundingArbConfig:
        # Entry fires when annualized funding >= entry; exit fires when < exit.
        # If exit >= entry the position re-enters and immediately round-trips out at
        # the next settlement (funding often sits between the two thresholds), paying
        # entry/exit fees every period on a structurally unprofitable config.
        # Require a strictly lower exit threshold (hysteresis band).
        if self.exit_annualized_rate >= self.entry_annualized_rate:
            raise ValueError(
                "exit_annualized_rate must be strictly less than entry_annualized_rate "
                "(otherwise every settlement churns open/close and bleeds fees)"
            )
        return self


@dataclass
class FundingArbResult:
    equity_curve: pd.Series
    signals: pd.DataFrame
    metrics: PerformanceMetrics


def generate_synthetic_funding_rates(
    n_periods: int = 1095,
    mean_8h_rate: float = 0.00012,
    reversion: float = 0.06,
    vol: float = 0.00010,
    seed: int = 21,
) -> pd.Series:
    """Generate realistic 8-hour perpetual funding rates (e.g. ~0.01% baseline with bull spikes)."""
    rng = np.random.default_rng(seed)
    rates = np.empty(n_periods, dtype=float)
    rates[0] = mean_8h_rate
    for i in range(1, n_periods):
        shock = rng.normal(0.0, vol)
        rates[i] = rates[i - 1] + reversion * (mean_8h_rate - rates[i - 1]) + shock
        rates[i] = float(np.clip(rates[i], -0.0015, 0.0030))

    idx = pd.date_range("2025-01-01", periods=n_periods, freq="8h", tz="UTC")
    return pd.Series(rates, index=idx, name="funding_rate")


def run_funding_arb_backtest(
    funding_rates: pd.Series,
    config: FundingArbConfig,
) -> FundingArbResult:
    """Backtest Cash-and-Carry (Long Spot + Short Perp) funding rate arbitrage.

    Strictly causal: decision at settlement `t` uses only `funding_rates[t]`,
    and earns the funding payment settled at `t + 1`.
    """
    if funding_rates.empty or len(funding_rates) < 2:
        raise ValueError("funding_rates must contain at least 2 observations")

    rates = funding_rates.astype(float).to_numpy()
    ann_rates = rates * FUNDING_PERIODS_PER_YEAR
    n = len(rates)

    positions = np.zeros(n, dtype=int)
    pos = 0
    for t in range(n):
        if pos == 0 and ann_rates[t] >= config.entry_annualized_rate:
            pos = 1
        elif pos == 1 and ann_rates[t] < config.exit_annualized_rate:
            pos = 0
        positions[t] = pos

    equities = np.empty(n, dtype=float)
    equities[0] = config.initial_capital
    total_fees = 0.0
    total_trades = 0
    # Opening/closing requires trading both spot and perp legs (2 legs * leg notional)
    round_leg_cost = 2.0 * (config.taker_fee + config.slippage) * config.leverage_margin_ratio

    for t in range(1, n):
        eq = equities[t - 1]
        prev_pos = positions[t - 1]

        # Collect (or pay if negative) funding on hedged notional
        if prev_pos == 1:
            notional = eq * config.leverage_margin_ratio
            eq = max(0.0, eq + notional * rates[t])

        # Entry / Exit execution cost on both legs
        if positions[t] != prev_pos:
            fee = eq * round_leg_cost
            eq = max(0.0, eq - fee)
            total_fees += fee
            total_trades += 1

        equities[t] = eq

    equity_curve = pd.Series(equities, index=funding_rates.index, name="funding_arb_equity")
    signals = pd.DataFrame(
        {
            "funding_rate_8h": rates,
            "annualized_rate": ann_rates,
            "position": positions,
        },
        index=funding_rates.index,
    )
    metrics = compute_metrics(
        equity_curve,
        periods_per_year=FUNDING_PERIODS_PER_YEAR,
        total_trades=total_trades,
        total_fees=total_fees,
    )
    return FundingArbResult(equity_curve=equity_curve, signals=signals, metrics=metrics)
