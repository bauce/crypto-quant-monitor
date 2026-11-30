"""Unit tests for exchange-fidelity features: realized funding, intrabar stops, constraints."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant.backtest.futures_engine import (
    FuturesBacktestConfig,
    FuturesSymbolConstraints,
    run_futures_portfolio_backtest,
)
from quant.strategies.futures_pro import (
    FuturesProConfig,
    _chandelier_direction_with_stops,
)


def _flat_universe(n: int = 48, closes: np.ndarray | None = None) -> dict[str, pd.DataFrame]:
    idx = pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC")
    cl = np.full(n, 100.0) if closes is None else closes
    df = pd.DataFrame(
        {"open": cl, "high": cl * 1.001, "low": cl * 0.999, "close": cl, "volume": 1.0},
        index=idx,
    )
    return {"BTC": df}, idx


def test_realized_funding_overrides_proxy() -> None:
    ohlcv, idx = _flat_universe(72)
    weights = pd.DataFrame({"BTC": np.full(72, 1.0)}, index=idx)
    zero_fee = FuturesBacktestConfig(
        taker_fee=0.0, slippage=0.0, vol_slippage_k=0.0, execution_delay_bps=0.0
    )
    # Proxy (dynamic) funding at flat prices = constant 0.0001 per settlement.
    res_proxy = run_futures_portfolio_backtest(ohlcv, weights, zero_fee)
    # Realized funding: strongly negative (shorts receive) -> long pays negative = gains.
    funding = pd.Series(-0.002, index=idx)
    res_real = run_futures_portfolio_backtest(
        ohlcv, weights, zero_fee, funding_map={"BTC": funding}
    )
    assert res_proxy.metrics.total_funding_pnl < 0.0
    assert res_real.metrics.total_funding_pnl > 0.0
    # 8 settlements (t=8..64) over 72h at +0.002 each on weight 1.0.
    assert abs(res_real.metrics.total_funding_pnl - 8 * 0.002) < 1e-9


def test_intrabar_stop_fills_at_touch_price_not_close() -> None:
    n = 24
    # Flat at 100, then a bar whose LOW pierces the stop but CLOSE recovers.
    closes = np.full(n, 100.0)
    ohlcv, idx = _flat_universe(n, closes)
    df = ohlcv["BTC"].copy()
    df.loc[idx[5], "low"] = 90.0  # wick pierces the 95 stop, close stays 100
    ohlcv = {"BTC": df}
    weights = pd.DataFrame({"BTC": np.full(n, 1.0)}, index=idx)
    cfg = FuturesBacktestConfig(
        taker_fee=0.0, slippage=0.0, vol_slippage_k=0.0, execution_delay_bps=0.0,
        dynamic_funding=False, funding_rate_8h=0.0,
    )
    res_no_stop = run_futures_portfolio_backtest(ohlcv, weights, cfg)
    stops = {"BTC": pd.DataFrame(
        {"long": np.where(np.arange(n) >= 4, 95.0, np.nan), "short": np.nan}, index=idx
    )}
    res_stop = run_futures_portfolio_backtest(ohlcv, weights, cfg, stop_levels=stops)
    # Without the stop, the wick is invisible at close -> no loss. With it: ~-5%.
    assert res_no_stop.metrics.total_return > -0.001
    assert res_stop.metrics.total_stop_exits == 1
    assert res_stop.metrics.total_return < -0.04


def test_constraints_reject_dust_round_lots_and_cap_leverage() -> None:
    n = 24
    ohlcv, idx = _flat_universe(n)
    cfg = FuturesBacktestConfig(initial_capital=1_000.0)
    # Tiny weight -> notional $0.4 < min_notional $5 -> order rejected, zero turnover.
    weights_dust = pd.DataFrame({"BTC": np.full(n, 0.0004)}, index=idx)
    res_dust = run_futures_portfolio_backtest(
        ohlcv,
        weights_dust,
        cfg,
        constraints={"BTC": FuturesSymbolConstraints(min_notional=5.0, max_leverage=20.0)},
    )
    assert res_dust.metrics.total_turnover == 0.0
    # Lot step 10 units at price 100 -> notional steps of $1000: weight 0.55 on $1000
    # equity = $550 -> floors to 0 units -> rejected.
    weights_lot = pd.DataFrame({"BTC": np.full(n, 0.55)}, index=idx)
    res_lot = run_futures_portfolio_backtest(
        ohlcv,
        weights_lot,
        cfg,
        constraints={
            "BTC": FuturesSymbolConstraints(
                min_notional=5.0, step_size=10.0, max_leverage=20.0
            )
        },
    )
    assert res_lot.metrics.total_turnover == 0.0
    # Leverage cap: target weight 2.0 must execute at 0.5x.
    weights_lev = pd.DataFrame({"BTC": np.full(n, 2.0)}, index=idx)
    res_lev = run_futures_portfolio_backtest(
        ohlcv,
        weights_lev,
        FuturesBacktestConfig(initial_capital=1_000.0, max_gross_leverage=10.0),
        constraints={"BTC": FuturesSymbolConstraints(min_notional=5.0, max_leverage=0.5)},
    )
    assert abs(res_lev.weights["BTC"].iloc[-1] - 0.5) < 1e-9


def test_chandelier_stop_levels_are_extension_invariant() -> None:
    rng = np.random.default_rng(9)
    n = 700
    idx = pd.date_range("2026-01-01", periods=n, freq="1h", tz="UTC")
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, n)))
    df = pd.DataFrame(
        {
            "open": close,
            "high": close * 1.006,
            "low": close * 0.994,
            "close": close,
            "volume": 1.0,
        },
        index=idx,
    )
    universe = {"BTC": df}
    cfg = FuturesProConfig(donchian_window=96, atr_window=24)
    _, stops_full = _chandelier_direction_with_stops(universe, cfg)
    cut_ts = idx[400]
    _, stops_trunc = _chandelier_direction_with_stops({"BTC": df[df.index <= cut_ts]}, cfg)
    pd.testing.assert_frame_equal(
        stops_full["BTC"].iloc[:401], stops_trunc["BTC"], check_exact=False, rtol=1e-12
    )
