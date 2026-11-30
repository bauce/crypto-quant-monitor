"""Trade-sequence Monte-Carlo via bootstrap resampling of realized trade returns.

Point estimates (total return, win rate, MaxDD) hide how much of a backtest's
path is luck: a 120-trade sample with 60% WR has a ~-9% P5 tail on win rate
alone. This module resamples the per-trade net contribution series WITH
replacement (iid bootstrap) to produce quantile bands for total return, max
drawdown and win rate, turning single-number backtest claims into intervals.

Limitation to keep in mind: iid resampling destroys return autocorrelation
(clustering of losses in regimes), so tail drawdowns are if anything
UNDERSTATED for regime-bound trend strategies. It is a sanity band, not a risk model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from quant.backtest.futures_engine import FuturesBacktestResult


@dataclass(frozen=True)
class MonteCarloStats:
    n_trades: int
    n_sims: int
    # Quantiles of the simulated DISTRIBUTION, each as (p5, p50, p95).
    total_return: tuple[float, float, float]
    max_drawdown: tuple[float, float, float]  # fraction of equity peak (positive number)
    win_rate: tuple[float, float, float]
    prob_losing: float  # P(final total return < 0)
    prob_deep_dd: float  # P(max drawdown exceeds `deep_dd_threshold`)
    deep_dd_threshold: float


def bootstrap_trade_returns(
    trade_returns: np.ndarray,
    n_sims: int = 1000,
    seed: int = 42,
    deep_dd_threshold: float = 0.50,
) -> MonteCarloStats:
    """Bootstrap per-trade portfolio-return contributions into quantile bands.

    `trade_returns` should be one net contribution per closed round trip (see
    `FuturesTrade.net_contrib`); each is treated as a return on current equity.
    """
    r = np.asarray(trade_returns, dtype=float).ravel()
    r = r[np.isfinite(r)]
    n = r.size
    if n == 0:
        raise ValueError("bootstrap_trade_returns requires at least one finite trade")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n, size=(n_sims, n))
    sampled = r[draws]
    paths = np.cumprod(1.0 + sampled, axis=1)
    finals = paths[:, -1] - 1.0
    running_max = np.maximum.accumulate(paths, axis=1)
    dd = 1.0 - paths / running_max
    maxdd = dd.max(axis=1)
    wr = (sampled > 0.0).mean(axis=1)

    q = np.quantile(finals, [0.05, 0.5, 0.95])
    dq = np.quantile(maxdd, [0.05, 0.5, 0.95])
    wq = np.quantile(wr, [0.05, 0.5, 0.95])
    return MonteCarloStats(
        n_trades=n,
        n_sims=n_sims,
        total_return=(float(q[0]), float(q[1]), float(q[2])),
        max_drawdown=(float(dq[0]), float(dq[1]), float(dq[2])),
        win_rate=(float(wq[0]), float(wq[1]), float(wq[2])),
        prob_losing=float((finals < 0.0).mean()),
        prob_deep_dd=float((maxdd > deep_dd_threshold).mean()),
        deep_dd_threshold=deep_dd_threshold,
    )


def stats_from_backtest_result(
    result: FuturesBacktestResult,
    n_sims: int = 1000,
    seed: int = 42,
    deep_dd_threshold: float = 0.50,
    only_closed: bool = True,
) -> MonteCarloStats:
    """Convenience wrapper: bootstrap the engine's per-leg trade ledger."""
    trades = result.trades
    if only_closed:
        trades = [t for t in trades if t.closed]
    if not trades:
        raise ValueError("backtest result has no closed trades to bootstrap")
    return bootstrap_trade_returns(
        np.array([t.net_contrib for t in trades], dtype=float),
        n_sims=n_sims,
        seed=seed,
        deep_dd_threshold=deep_dd_threshold,
    )
