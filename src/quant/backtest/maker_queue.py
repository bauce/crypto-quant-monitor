"""Order-book queue-position model for post-only (maker) fills (nautilus-inspired).

Reality ignored by close-execution backtests: a GTX/post-only limit order joins a
price-time priority QUEUE at the touch. Even when price later trades through the
order's level, the fill only reaches you after the aggressor volume consumed the
queue AHEAD of you. So "bar low <= my bid" is necessary but NOT sufficient.

Bar-data approximation (historical L2 is not stored, by design):

    queue_ahead   = beta            * top_size_at_placement
    touch_volume  = kappa           * bar_volume * horizon_frac   (if bar crossed px)
    filled        = min(qty, max(0, touch_volume - queue_ahead))

- `beta`: how much of the displayed queue you arrive behind (1.0 = strictly last).
- `kappa`: fraction of the bar's volume that traded AT the best level (a market
  order sweeps many levels; only the touch-level flow works your queue).
- `horizon_frac`: the live engine cancels+fallbacks after `maker_timeout_sec`, so
  only that slice of the bar's volume is available to your queue.

Bar granularity is the known weakness: a 20s window's touch flow is approximated
by uniform-intrabar volume. The recorded `maker_attempts` rows from the live
engine let `scripts/calibrate_maker_queue.py` fit beta/kappa back out, which is
the point of this module: predictions must converge to testnet outcomes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MakerQueueParams:
    beta: float = 1.0  # queue fraction arrived behind
    kappa: float = 0.15  # fraction of bar volume traded at the best level
    top_depth_of_volume: float = 0.01  # fallback: top size as a fraction of 1h volume
    maker_timeout_sec: float = 20.0  # live cancel/fallback horizon

    def __post_init__(self) -> None:
        if not 0.0 <= self.beta <= 2.0:
            raise ValueError("beta must be in [0, 2]")
        if not 0.0 <= self.kappa <= 1.0:
            raise ValueError("kappa must be in [0, 1]")
        if self.top_depth_of_volume <= 0.0 or self.maker_timeout_sec <= 0.0:
            raise ValueError("top_depth_of_volume and maker_timeout_sec must be > 0")


@dataclass(frozen=True)
class MakerAttempt:
    ts: pd.Timestamp
    symbol: str
    side: str  # "buy" | "sell"
    price: float
    qty: float
    top_size: float | None = None  # observed same-side top-of-book size at placement


@dataclass(frozen=True)
class MakerOutcome:
    attempt: MakerAttempt
    crossed: bool
    queue_ahead: float
    touch_volume: float
    filled_qty: float

    @property
    def fill_fraction(self) -> float:
        return self.filled_qty / self.attempt.qty if self.attempt.qty > 0 else 0.0


@dataclass(frozen=True)
class MakerFillReport:
    n_orders: int
    n_full: int
    n_partial: int
    n_none: int
    fill_rate: float  # fraction of orders that filled at all
    mean_fill_fraction: float
    outcomes: Sequence[MakerOutcome] = field(default_factory=tuple)


def _bar_seconds(df: pd.DataFrame) -> float:
    diffs = np.diff(df.index.view("int64"))
    if diffs.size == 0:
        return 3600.0
    return float(np.median(diffs)) / 1e9


def expected_fill(
    attempt: MakerAttempt, bar: pd.Series, params: MakerQueueParams, horizon_frac: float
) -> MakerOutcome:
    """Resolve one posted order against the bar it was placed in."""
    side = attempt.side.lower()
    if side not in ("buy", "sell"):
        raise ValueError(f"side must be buy/sell, got {attempt.side!r}")
    vol = float(bar["volume"])
    # A resting buy at the bid works only once takers trade down to its level.
    crossed = bool(bar["low"] <= attempt.price) if side == "buy" else bool(
        bar["high"] >= attempt.price
    )
    top = attempt.top_size if attempt.top_size is not None else vol * params.top_depth_of_volume
    queue_ahead = params.beta * max(0.0, float(top))
    touch = params.kappa * vol * min(1.0, max(0.0, horizon_frac)) if crossed else 0.0
    filled = min(attempt.qty, max(0.0, touch - queue_ahead))
    return MakerOutcome(attempt, crossed, queue_ahead, touch, filled)


def simulate_post_only_schedule(
    orders: Sequence[MakerAttempt],
    ohlcv_map: dict[str, pd.DataFrame],
    params: MakerQueueParams | None = None,
) -> list[MakerOutcome]:
    """Replay posted maker attempts against 1h (or any freq) OHLCV bars."""
    p = params or MakerQueueParams()
    outcomes: list[MakerOutcome] = []
    for a in orders:
        df = ohlcv_map.get(a.symbol)
        if df is None or df.empty:
            raise KeyError(f"no bars for symbol {a.symbol!r}")
        hz = _bar_seconds(df)
        bar_t = df.index.searchsorted(a.ts, side="right") - 1
        if bar_t < 0:
            raise ValueError(f"attempt ts {a.ts} precedes the bar history of {a.symbol}")
        outcomes.append(
            expected_fill(a, df.iloc[bar_t], p, p.maker_timeout_sec / hz)
        )
    return outcomes


def summarize(outcomes: Sequence[MakerOutcome]) -> MakerFillReport:
    n = len(outcomes)
    full = sum(1 for o in outcomes if o.filled_qty >= o.attempt.qty - 1e-12)
    partial = sum(1 for o in outcomes if 0.0 < o.filled_qty < o.attempt.qty - 1e-12)
    none = n - full - partial
    frac = np.mean([o.fill_fraction for o in outcomes]) if n else 0.0
    return MakerFillReport(
        n_orders=n,
        n_full=full,
        n_partial=partial,
        n_none=none,
        fill_rate=(full + partial) / n if n else 0.0,
        mean_fill_fraction=float(frac),
        outcomes=tuple(outcomes),
    )
