"""Maker queue model, attempt persistence, and dispatch attempt recording."""

from __future__ import annotations

import threading

import pandas as pd
import pytest

from quant.backtest.maker_queue import (
    MakerAttempt,
    MakerQueueParams,
    expected_fill,
    simulate_post_only_schedule,
    summarize,
)
from quant.web.database import Database
from quant.web.live_engine import LiveStrategyEngine


def _bars() -> dict[str, pd.DataFrame]:
    idx = pd.date_range("2026-01-01", periods=3, freq="1h", tz="UTC")
    df = pd.DataFrame(
        {
            "open": [100.0] * 3,
            "high": [101.0, 101.0, 101.0],
            "low": [99.0, 99.0, 99.0],
            "close": [100.0] * 3,
            "volume": [10_000.0] * 3,
        },
        index=idx,
    )
    return {"BTC": df}


def test_expected_fill_requires_touch_and_queue_clear() -> None:
    bar = _bars()["BTC"].iloc[0]
    p = MakerQueueParams(beta=1.0, kappa=0.2, top_depth_of_volume=0.01)

    # Buy at 99.5: low 99.0 crossed it; touch flow 0.2*10000=2000 clears the
    # 100-unit queue ahead -> full fill.
    a = MakerAttempt(ts=bar.name, symbol="BTC", side="buy", price=99.5, qty=100.0,
                     top_size=100.0)
    o = expected_fill(a, bar, p, horizon_frac=1.0)
    assert o.crossed and o.filled_qty == 100.0 and o.fill_fraction == 1.0

    # 4000 units queued ahead never clear within 2000 of touch flow.
    a2 = MakerAttempt(ts=bar.name, symbol="BTC", side="buy", price=99.5, qty=5000.0,
                      top_size=4000.0)
    o2 = expected_fill(a2, bar, p, horizon_frac=1.0)
    assert o2.crossed and o2.filled_qty == 0.0

    # No touch: bid resting above the bar low cannot be hit.
    a3 = MakerAttempt(ts=bar.name, symbol="BTC", side="buy", price=98.0, qty=1.0,
                      top_size=10.0)
    o3 = expected_fill(a3, bar, p, horizon_frac=1.0)
    assert not o3.crossed and o3.filled_qty == 0.0 and o3.touch_volume == 0.0

    # Horizon scaling: 50% of the bar time halves available touch flow ->
    # partial fill of 2000/... = min(3000, 1000-100).
    a4 = MakerAttempt(ts=bar.name, symbol="BTC", side="buy", price=99.5, qty=3000.0,
                      top_size=100.0)
    o4 = expected_fill(a4, bar, p, horizon_frac=0.5)
    assert o4.filled_qty == 900.0


def test_sell_side_and_depth_fallback() -> None:
    bar = _bars()["BTC"].iloc[0]
    p = MakerQueueParams(beta=1.0, kappa=0.2)
    # Sell at 100.5: high 101 crossed; no observed top size -> 0.01*10000=100
    # queued ahead, 2000 touch flow -> 1900 of a 2500 order fills.
    a = MakerAttempt(ts=bar.name, symbol="BTC", side="sell", price=100.5, qty=2500.0)
    o = expected_fill(a, bar, p, horizon_frac=1.0)
    assert o.crossed and o.queue_ahead == 100.0
    assert o.filled_qty == 1900.0

    # Sell resting above the high is never touched.
    a2 = MakerAttempt(ts=bar.name, symbol="BTC", side="sell", price=102.0, qty=10.0)
    assert not expected_fill(a2, bar, p, horizon_frac=1.0).crossed


def test_simulate_schedule_and_summary() -> None:
    bars = _bars()
    t0 = bars["BTC"].index[0]
    orders = [
        MakerAttempt(ts=t0, symbol="BTC", side="buy", price=99.5, qty=100.0,
                     top_size=100.0),
        MakerAttempt(ts=t0, symbol="BTC", side="buy", price=98.0, qty=100.0,
                     top_size=100.0),
    ]
    rep = summarize(
        simulate_post_only_schedule(orders, bars, MakerQueueParams(kappa=0.2))
    )
    assert rep.n_orders == 2
    assert rep.n_full == 1 and rep.n_none == 1
    assert rep.fill_rate == 0.5
    assert rep.mean_fill_fraction == 0.5


def test_invalid_params_and_side() -> None:
    with pytest.raises(ValueError):
        MakerQueueParams(kappa=1.5)
    with pytest.raises(ValueError):
        MakerQueueParams(beta=-0.1)
    bar = _bars()["BTC"].iloc[0]
    bad = MakerAttempt(ts=bar.name, symbol="BTC", side="hold", price=99.0, qty=1.0)
    with pytest.raises(ValueError):
        expected_fill(bad, bar, MakerQueueParams(), 1.0)


def test_db_maker_attempt_roundtrip_and_clear() -> None:
    db = Database("sqlite://")
    db.record_maker_attempt(
        {
            "ts": 1_767_225_600,
            "symbol": "BTC/USDT:USDT",
            "side": "buy",
            "price": 100.0,
            "qty": 5.0,
            "best_bid": 100.0,
            "bid_size": 2.0,
            "best_ask": 100.1,
            "ask_size": 3.0,
            "outcome": "unfilled_timeout",
            "filled_qty": 0.0,
            "timeout_sec": 20.0,
        }
    )
    rows = db.get_maker_attempts()
    assert len(rows) == 1
    r = rows[0]
    assert r["outcome"] == "unfilled_timeout" and r["bid_size"] == 2.0
    db.clear_all()
    assert db.get_maker_attempts() == []


def test_dispatch_records_unfilled_maker_attempt() -> None:
    """A timed-out post-only order must still land in the attempts table."""

    class _NoFillExchange:
        def __init__(self) -> None:
            self.market_calls = 0

        def fetch_order_book(self, sym, limit=5):  # type: ignore[no-untyped-def]
            return {"bids": [[99.5, 2.0]], "asks": [[100.5, 3.0]]}

        def create_order(self, sym, order_type, side, amount, price=None, params=None):  # type: ignore[no-untyped-def]
            if order_type == "market":
                self.market_calls += 1
                return {
                    "id": "mkt-1", "status": "closed", "average": 100.6,
                    "filled": amount, "remaining": 0.0, "fee": {"cost": 0.01},
                }
            return {"id": "lim-1", "status": "open", "remaining": amount, "filled": 0.0}

        def fetch_order(self, oid, sym):  # type: ignore[no-untyped-def]
            return {"status": "open", "remaining": 5.0, "filled": 0.0}

        def cancel_order(self, oid, sym):  # type: ignore[no-untyped-def]
            return {"id": oid}

    ex = _NoFillExchange()
    attempts: list[dict] = []
    st = LiveStrategyEngine._dispatch_testnet_order(
        ex,  # type: ignore[arg-type]
        True,
        "BTC/USDT",
        "BUY",
        5.0,
        market_type="future",
        order_style="maker_post_only",
        ref_price=100.0,
        maker_timeout_sec=0.01,
        maker_poll_sec=0.005,
        sync_exec=True,
        on_maker_attempt=attempts.append,
    )
    assert st == "FILLED"
    assert ex.market_calls == 1, "timeout must market-fallback the remainder"
    assert len(attempts) == 1
    ev = attempts[0]
    assert ev["outcome"] == "unfilled_timeout"
    assert ev["filled_qty"] == 0.0
    assert ev["price"] == 99.5
    assert ev["best_bid"] == 99.5 and ev["bid_size"] == 2.0
    assert ev["symbol"] == "BTC/USDT:USDT"


def test_dispatch_records_immediate_maker_fill() -> None:
    class _InstantFillExchange:
        def fetch_order_book(self, sym, limit=5):  # type: ignore[no-untyped-def]
            return {"bids": [[99.5, 2.0]], "asks": [[100.5, 3.0]]}

        def create_order(self, sym, order_type, side, amount, price=None, params=None):  # type: ignore[no-untyped-def]
            return {
                "id": "lim-9", "status": "closed", "average": 99.5,
                "filled": amount, "remaining": 0.0, "fee": {"cost": 0.001},
            }

    attempts: list[dict] = []
    LiveStrategyEngine._dispatch_testnet_order(
        _InstantFillExchange(),  # type: ignore[arg-type]
        True,
        "BTC/USDT",
        "BUY",
        5.0,
        market_type="future",
        order_style="maker_post_only",
        ref_price=100.0,
        sync_exec=True,
        on_maker_attempt=attempts.append,
    )
    assert len(attempts) == 1
    assert attempts[0]["outcome"] == "filled"
    assert attempts[0]["filled_qty"] == 5.0


def test_futures_pro_forwards_maker_attempts_and_records_gtx_rejection() -> None:
    """FuturesPro V5 must forward every Post-Only attempt (including GTX rejections)."""

    class _RejectOnceThenFillExchange:
        def __init__(self) -> None:
            self.limit_calls = 0

        def fetch_order_book(self, sym, limit=5):  # type: ignore[no-untyped-def]
            return {"bids": [[99.5, 2.0]], "asks": [[100.5, 3.0]]}

        def create_order(self, sym, order_type, side, amount, price=None, params=None):  # type: ignore[no-untyped-def]
            if order_type == "limit":
                self.limit_calls += 1
                if self.limit_calls == 1:
                    raise RuntimeError("Post Only order would immediately match")
                return {
                    "id": "lim-ok",
                    "status": "closed",
                    "average": 99.5,
                    "filled": amount,
                    "remaining": 0.0,
                    "fee": {"cost": 0.001},
                }
            return {
                "id": "mkt-fb",
                "status": "closed",
                "average": 100.0,
                "filled": amount,
                "remaining": 0.0,
                "fee": {"cost": 0.01},
            }

    attempts: list[dict] = []
    done = threading.Event()

    def _on_attempt(ev: dict) -> None:
        attempts.append(ev)
        if len(attempts) >= 2:
            done.set()

    engine = LiveStrategyEngine(["BTC/USDT", "ETH/USDT"])
    engine.market_type = "future"
    engine.use_maker_orders = True
    engine.testnet_order_enabled = True
    engine.set_maker_attempt_callback(_on_attempt)
    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    pro.status = "running"

    ex = _RejectOnceThenFillExchange()
    engine.on_market_tick(
        {"BTC/USDT": 100.0, "ETH/USDT": 100.0},
        {"BTC/USDT": 0.0, "ETH/USDT": 0.0},
        futures_pro_targets={"BTC/USDT": 0.30, "ETH/USDT": -0.30},
        exchange=ex,  # type: ignore[arg-type]
        is_sandbox=True,
    )
    assert done.wait(timeout=2.0), f"expected 2 maker attempts, got {attempts}"
    outcomes = {a["outcome"] for a in attempts}
    assert outcomes == {"rejected", "filled"}
