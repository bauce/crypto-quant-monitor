"""Unit tests for exchange-fidelity features: realized funding, intrabar stops, constraints."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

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


def test_stop_cooldown_blocks_reentry_for_n_bars() -> None:
    n = 40
    closes = np.full(n, 100.0)
    ohlcv, idx = _flat_universe(n, closes)
    df = ohlcv["BTC"].copy()
    df.loc[idx[5], "low"] = 90.0  # wick pierces the 95 stop at bar 5
    df.loc[idx[6], "low"] = 90.0  # a second wick one bar later -> churn trap
    ohlcv = {"BTC": df}
    weights = pd.DataFrame({"BTC": np.full(n, 1.0)}, index=idx)
    stops = {"BTC": pd.DataFrame(
        {"long": np.where(np.arange(n) >= 4, 95.0, np.nan), "short": np.nan}, index=idx
    )}
    base = dict(taker_fee=0.0, slippage=0.0, vol_slippage_k=0.0,
                execution_delay_bps=0.0, dynamic_funding=False, funding_rate_8h=0.0)
    res_no_cool = run_futures_portfolio_backtest(
        ohlcv, weights, FuturesBacktestConfig(**base), stop_levels=stops
    )
    res_cool = run_futures_portfolio_backtest(
        ohlcv, weights, FuturesBacktestConfig(stop_cooldown_bars=10, **base),
        stop_levels=stops,
    )
    # Without cooldown the engine re-enters at bar 5's close and is stopped again
    # by the bar 6 wick. A single wick alone changes nothing: exit+re-enter
    # happens either way, so the churn win needs the repeat stop.
    assert res_no_cool.weights["BTC"].iloc[5] == pytest.approx(1.0)
    assert res_no_cool.metrics.total_stop_exits == 2
    # With cooldown the leg stays flat through bar 15 and re-enters afterwards.
    assert res_cool.weights["BTC"].iloc[5:16].abs().max() == 0.0
    assert res_cool.weights["BTC"].iloc[16] == pytest.approx(1.0)
    assert res_cool.metrics.total_stop_exits == 1
    assert res_cool.metrics.total_cooldown_skips == 11  # bars 5..15 incl. stop bar
    # The second stop-exit/re-entry cycle never happens.
    assert res_cool.metrics.total_turnover < res_no_cool.metrics.total_turnover


def test_trade_ledger_records_entries_exits_and_costs() -> None:
    n = 48
    closes = np.full(n, 100.0)
    ohlcv, idx = _flat_universe(n, closes)
    weights = pd.DataFrame({"BTC": np.full(n, 0.5)}, index=idx)
    cfg = FuturesBacktestConfig(taker_fee=0.001, slippage=0.0005,
                                vol_slippage_k=0.0, execution_delay_bps=0.0,
                                dynamic_funding=False, funding_rate_8h=0.0)
    res = run_futures_portfolio_backtest(ohlcv, weights, cfg)
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.side == "long" and t.entry_weight == pytest.approx(0.5)
    assert t.gross_ret == pytest.approx(0.0)
    # Flat prices -> the only PnL is cost: entry + exit fees/slippage on 0.5 weight.
    assert t.net_contrib < 0.0
    assert t.net_contrib == pytest.approx(-0.5 * 2 * (0.001 + 0.0005), abs=1e-9)
    assert t.closed is False  # still open at sample end


def test_trade_ledger_stop_exit_closes_and_reopens_trade() -> None:
    n = 30
    closes = np.full(n, 100.0)
    ohlcv, idx = _flat_universe(n, closes)
    df = ohlcv["BTC"].copy()
    df.loc[idx[5], "low"] = 90.0
    ohlcv = {"BTC": df}
    weights = pd.DataFrame({"BTC": np.full(n, 1.0)}, index=idx)
    stops = {"BTC": pd.DataFrame(
        {"long": np.where(np.arange(n) >= 4, 95.0, np.nan), "short": np.nan}, index=idx
    )}
    cfg = FuturesBacktestConfig(taker_fee=0.0, slippage=0.0, vol_slippage_k=0.0,
                                execution_delay_bps=0.0, dynamic_funding=False,
                                funding_rate_8h=0.0)
    res = run_futures_portfolio_backtest(ohlcv, weights, cfg, stop_levels=stops)
    assert len(res.trades) == 2  # stopped trade closed at fill, fresh trade opened
    first = res.trades[0]
    assert first.closed is True
    assert first.bars_held == 5
    assert first.gross_ret == pytest.approx(-0.05)
    assert res.trades[1].closed is False


def test_monte_carlo_bootstrap_bands() -> None:
    from quant.backtest.monte_carlo import bootstrap_trade_returns

    rng = np.random.default_rng(3)
    trades = np.concatenate([
        np.abs(rng.normal(0.01, 0.004, 160)),   # winners
        -np.abs(rng.normal(0.008, 0.003, 90)),  # losers
    ])
    stats = bootstrap_trade_returns(trades, n_sims=300, seed=7)
    p5, p50, p95 = stats.total_return
    assert p5 < p50 < p95
    lo, mid, hi = stats.win_rate
    assert lo < 160 / 250 < hi  # empirical win rate sits inside the band
    assert 0.0 <= stats.prob_losing < 0.2
    assert stats.max_drawdown[0] <= stats.max_drawdown[1] <= stats.max_drawdown[2]
    # Determinism for a fixed seed.
    again = bootstrap_trade_returns(trades, n_sims=300, seed=7)
    assert again.total_return == stats.total_return
