"""Performance metrics calculation for Crypto strategies (24/7 market convention)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel

HOURS_PER_YEAR = 365 * 24


class PerformanceMetrics(BaseModel):
    total_return: float
    cagr: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    calmar_ratio: float
    total_trades: int
    total_fees: float
    final_equity: float


def compute_metrics(
    equity_curve: pd.Series,
    periods_per_year: int = HOURS_PER_YEAR,
    total_trades: int = 0,
    total_fees: float = 0.0,
) -> PerformanceMetrics:
    """Compute standard risk-adjusted performance metrics from an equity curve."""
    if equity_curve.empty or len(equity_curve) < 2:
        final_eq = float(equity_curve.iloc[-1]) if not equity_curve.empty else 0.0
        return PerformanceMetrics(
            total_return=0.0,
            cagr=0.0,
            annualized_volatility=0.0,
            sharpe_ratio=0.0,
            sortino_ratio=0.0,
            max_drawdown=0.0,
            calmar_ratio=0.0,
            total_trades=total_trades,
            total_fees=total_fees,
            final_equity=final_eq,
        )

    eq = equity_curve.astype(float)
    start_eq = float(eq.iloc[0])
    end_eq = float(eq.iloc[-1])
    total_return = (end_eq / start_eq) - 1.0 if start_eq > 0 else 0.0

    n_periods = len(eq) - 1
    years = n_periods / periods_per_year
    if start_eq > 0 and end_eq > 0 and years > 0:
        cagr = (end_eq / start_eq) ** (1.0 / years) - 1.0
    else:
        cagr = -1.0 if end_eq <= 0 else 0.0

    returns = eq.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    mean_ret = float(returns.mean()) if not returns.empty else 0.0
    std_ret = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0

    ann_vol = std_ret * np.sqrt(periods_per_year)
    sharpe = (mean_ret / std_ret) * np.sqrt(periods_per_year) if std_ret > 1e-12 else 0.0

    downside = returns[returns < 0.0]
    downside_std = float(np.sqrt(np.mean(downside**2))) if not downside.empty else 0.0
    sortino = (
        (mean_ret / downside_std) * np.sqrt(periods_per_year) if downside_std > 1e-12 else 0.0
    )

    running_max = eq.cummax()
    drawdowns = (eq - running_max) / running_max.replace(0.0, np.nan)
    max_drawdown = float(abs(drawdowns.min())) if not drawdowns.empty else 0.0
    calmar = cagr / max_drawdown if max_drawdown > 1e-12 else 0.0

    return PerformanceMetrics(
        total_return=total_return,
        cagr=cagr,
        annualized_volatility=ann_vol,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown=max_drawdown,
        calmar_ratio=calmar,
        total_trades=total_trades,
        total_fees=total_fees,
        final_equity=end_eq,
    )


def format_metrics_table(results: dict[str, PerformanceMetrics]) -> str:
    """Format a dictionary of strategy name -> PerformanceMetrics as an ASCII table."""
    header = (
        f"{'Strategy':<24} | {'Return':>9} | {'CAGR':>9} | {'Sharpe':>7} | "
        f"{'MaxDD':>8} | {'Trades':>6} | {'Fees':>9} | {'FinalEq':>10}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for name, m in results.items():
        lines.append(
            f"{name:<24} | {m.total_return:>8.2%} | {m.cagr:>8.2%} | {m.sharpe_ratio:>7.2f} | "
            f"{m.max_drawdown:>7.2%} | {m.total_trades:>6d} | {m.total_fees:>9.2f} | "
            f"{m.final_equity:>10.2f}"
        )
    return "\n".join(lines)
