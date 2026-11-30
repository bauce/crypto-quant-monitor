"""Arithmetic and geometric spot grid trading backtester."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator

from quant.backtest.metrics import HOURS_PER_YEAR, PerformanceMetrics, compute_metrics


class GridConfig(BaseModel):
    lower_price: float = Field(gt=0.0)
    upper_price: float = Field(gt=0.0)
    num_grids: int = Field(ge=2, le=500, default=20)
    mode: Literal["arithmetic", "geometric"] = "geometric"
    initial_capital: float = Field(gt=0.0, default=10_000.0)
    maker_fee: float = Field(ge=0.0, default=0.0002)
    taker_fee: float = Field(ge=0.0, default=0.0005)
    stop_loss_pct: float | None = Field(default=None, gt=0.0, lt=1.0)
    periods_per_year: int = Field(default=HOURS_PER_YEAR, gt=0)

    @model_validator(mode="after")
    def validate_bounds(self) -> GridConfig:
        if self.upper_price <= self.lower_price:
            raise ValueError("upper_price must be strictly greater than lower_price")
        return self


@dataclass
class GridBacktestResult:
    equity_curve: pd.Series
    trades: pd.DataFrame
    metrics: PerformanceMetrics
    grid_levels: np.ndarray


def build_grid_levels(config: GridConfig) -> np.ndarray:
    """Build sorted grid price boundaries (num_grids + 1 price levels -> num_grids slots)."""
    if config.mode == "arithmetic":
        return np.linspace(config.lower_price, config.upper_price, config.num_grids + 1)
    return np.geomspace(config.lower_price, config.upper_price, config.num_grids + 1)


def run_grid_backtest(ohlcv: pd.DataFrame, config: GridConfig) -> GridBacktestResult:
    """Run a spot grid backtest with explicit maker fees and per-slot inventory tracking.

    Model:
    - `num_grids + 1` price boundaries define `num_grids` slots: slot `i` buys at `levels[i]`
      and takes profit by selling at `levels[i + 1]`.
    - Each slot is allocated `initial_capital / num_grids` quote currency.
    - At bar 0 close (`p0`), slots whose take-profit target `levels[i + 1] > p0` AND buy level
      `levels[i] >= p0` are initialized by buying inventory at `p0` so rises can be sold.
    - On each subsequent bar, intrabar `low` triggers resting buys (empty slots with
      `low <= levels[i]`), and intrabar `high` triggers resting sells (held slots with
      `high >= levels[i + 1]`).
    - Path assumption (conservative): a bar only provides OHLC, so the intrabar price path
      is unknown. Processing buys-by-low before sells-by-high implicitly assumes the price
      hit the low first and then the high, which fabricates a buy->sell round trip inside
      one wide-oscillation bar. To stay conservative, a slot's inventory is tagged with
      the bar index where it was opened, and the sell loop skips slots opened on the
      current bar: reversals may only fill from the NEXT bar onward.
    """
    if ohlcv.empty:
        raise ValueError("ohlcv DataFrame must not be empty")

    levels = build_grid_levels(config)
    n_slots = config.num_grids
    capital_per_slot = config.initial_capital / n_slots

    # Track base-asset quantity held in each grid slot (0.0 means slot is waiting to buy)
    slot_qty = np.zeros(n_slots, dtype=float)
    # Bar index at which each slot's current inventory was opened (-1 = flat). Used to
    # forbid same-bar buy->sell round trips (see path-assumption note in docstring).
    slot_open_bar = np.full(n_slots, -1, dtype=np.int64)
    cash = float(config.initial_capital)
    total_fees = 0.0
    trade_records: list[dict[str, object]] = []

    p0 = float(ohlcv["close"].iloc[0])
    t0 = ohlcv.index[0]

    # Initial inventory setup for grid slots above current price
    for i in range(n_slots):
        if levels[i] >= p0:
            cost_with_fee = capital_per_slot
            notional = cost_with_fee / (1.0 + config.maker_fee)
            fee = cost_with_fee - notional
            qty = notional / p0
            slot_qty[i] = qty
            slot_open_bar[i] = 0
            cash -= cost_with_fee
            total_fees += fee
            trade_records.append(
                {
                    "timestamp": t0,
                    "slot": i,
                    "side": "init_buy",
                    "price": p0,
                    "qty": qty,
                    "fee": fee,
                }
            )

    equities = np.empty(len(ohlcv), dtype=float)
    equities[0] = cash + float(slot_qty.sum()) * p0
    stopped = False

    lows = ohlcv["low"].to_numpy(dtype=float)
    highs = ohlcv["high"].to_numpy(dtype=float)
    closes = ohlcv["close"].to_numpy(dtype=float)
    timestamps = ohlcv.index

    for bar_idx in range(1, len(ohlcv)):
        ts = timestamps[bar_idx]
        low = lows[bar_idx]
        high = highs[bar_idx]
        close = closes[bar_idx]

        if not stopped:
            # 1. Process resting buy orders triggered by bar low
            for i in range(n_slots):
                if slot_qty[i] == 0.0 and low <= levels[i]:
                    spend = min(capital_per_slot, cash)
                    if spend <= 1e-8:
                        continue
                    notional = spend / (1.0 + config.maker_fee)
                    fee = spend - notional
                    qty = notional / levels[i]
                    slot_qty[i] = qty
                    slot_open_bar[i] = bar_idx
                    cash -= spend
                    total_fees += fee
                    trade_records.append(
                        {
                            "timestamp": ts,
                            "slot": i,
                            "side": "buy",
                            "price": float(levels[i]),
                            "qty": qty,
                            "fee": fee,
                        }
                    )

            # 2. Process resting sell orders triggered by bar high. Slots opened on THIS
            #    bar are skipped: reversing them intrabar would assume a low->high path.
            for i in range(n_slots):
                if slot_qty[i] > 0.0 and high >= levels[i + 1] and slot_open_bar[i] != bar_idx:
                    qty = slot_qty[i]
                    gross_proceeds = qty * levels[i + 1]
                    fee = gross_proceeds * config.maker_fee
                    cash += gross_proceeds - fee
                    slot_qty[i] = 0.0
                    slot_open_bar[i] = -1
                    total_fees += fee
                    trade_records.append(
                        {
                            "timestamp": ts,
                            "slot": i,
                            "side": "sell",
                            "price": float(levels[i + 1]),
                            "qty": qty,
                            "fee": fee,
                        }
                    )

            equity = cash + float(slot_qty.sum()) * close

            # 3. Optional portfolio stop-loss at bar close
            if config.stop_loss_pct is not None:
                stop_floor = config.initial_capital * (1.0 - config.stop_loss_pct)
                if equity <= stop_floor:
                    rem_qty = float(slot_qty.sum())
                    if rem_qty > 0.0:
                        gross = rem_qty * close
                        fee = gross * config.taker_fee
                        cash += gross - fee
                        total_fees += fee
                        slot_qty[:] = 0.0
                        trade_records.append(
                            {
                                "timestamp": ts,
                                "slot": -1,
                                "side": "stop_loss",
                                "price": close,
                                "qty": rem_qty,
                                "fee": fee,
                            }
                        )
                    stopped = True
                    equity = cash
        else:
            equity = cash

        equities[bar_idx] = equity

    equity_curve = pd.Series(equities, index=timestamps, name="grid_equity")
    trades_df = pd.DataFrame(trade_records)
    metrics = compute_metrics(
        equity_curve,
        periods_per_year=config.periods_per_year,
        total_trades=len(trade_records),
        total_fees=total_fees,
    )
    return GridBacktestResult(
        equity_curve=equity_curve,
        trades=trades_df,
        metrics=metrics,
        grid_levels=levels,
    )
