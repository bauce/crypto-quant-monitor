"""Regression tests for live-engine P0/P1 fixes (MacroTrend, DipBuyer, shared execution)."""

from __future__ import annotations

import threading
import time

import pytest

from quant.web.live_engine import HARD_STOP_PCT, ExchangeFill, LiveStrategyEngine


def _wait_until(pred, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_pro_legs_snaps_to_exchange_precision_and_syncs_partial_fill_qty() -> None:
    class _StepPrecisionExchange:
        def __init__(self) -> None:
            self.markets = {
                "BNB/USDT:USDT": {
                    "active": True,
                    "limits": {"amount": {"min": 0.01}, "cost": {"min": 5.0}},
                    "precision": {"price": 0.01},
                }
            }
            self.orders: list[dict[str, object]] = []

        def amount_to_precision(self, sym: str, amount: float) -> float:
            step = 0.01
            return float(int(float(amount) / step + 1e-12) * step)

        def fetch_order_book(self, sym: str, limit: int = 5) -> dict[str, list[list[float]]]:
            return {"bids": [[444.0, 10.0]], "asks": [[444.2, 10.0]]}

        def set_leverage(self, lev: int, sym: str) -> None:
            return None

        def create_order(
            self,
            sym: str,
            order_type: str,
            side: str,
            amount: float,
            price: float | None = None,
            params: dict | None = None,
        ) -> dict[str, object]:
            self.orders.append(
                {
                    "sym": sym,
                    "type": order_type,
                    "side": side,
                    "amount": float(amount),
                    "price": price,
                    "params": dict(params or {}),
                }
            )
            return {
                "id": "bnb-1",
                "status": "closed",
                "average": float(price or 444.2),
                "filled": float(amount),
                "remaining": 0.0,
                "fee": {"cost": 0.0027},
            }

    engine = LiveStrategyEngine(["BNB/USDT"])
    engine.market_type = "future"
    engine.testnet_order_enabled = True
    engine.use_maker_orders = True

    mt = next(s for s in engine.strategies if s.id == "macro-trend-majors")
    mt.status = "running"
    mt.allocated_capital = 126.13

    ex = _StepPrecisionExchange()
    prices = {"BNB/USDT": 444.2}
    # Target weight -0.20 * 126.13 / 444.2 ~= 0.05679 -> snaps down to 0.05 (exchange lot size).
    engine.on_market_tick(
        prices,
        {"BNB/USDT": 0.0},
        macro_trend_targets={"BNB/USDT": -0.20},
        exchange=ex,  # type: ignore[arg-type]
        is_sandbox=True,
    )
    assert _wait_until(lambda: len(ex.orders) == 1)
    assert ex.orders[0]["amount"] == pytest.approx(0.05)
    assert mt.pro_legs["BNB/USDT"][0] == pytest.approx(-0.05)

    # Clear recent order-id binding so we can drive an aliased partial-cancel -> fallback cycle.
    rec = engine.logs[0]
    rec.fill_confirmed = False
    rec.order_id = "maker-bnb-1"

    # Partial maker fill of 0.03 before cancel shrinks pro_legs from -0.05 to -0.03.
    applied_1 = engine.apply_exchange_fill(
        ExchangeFill(
            symbol="BNB/USDT",
            side="SELL",
            avg_price=445.0,
            filled_qty=0.03,
            fee_usdt=0.0027,
            is_maker=True,
            order_id="maker-bnb-1",
        )
    )
    assert applied_1 is True
    assert mt.pro_legs["BNB/USDT"][0] == pytest.approx(-0.03)
    assert mt.pro_legs["BNB/USDT"][1] == pytest.approx(445.0)
    assert rec.qty == pytest.approx(0.03)
    assert rec.notional_usdt == pytest.approx(0.03 * 445.0, abs=0.02)

    # Aliased superseding combined fill (0.05 total) restores pro_legs to -0.05 and qty to 0.05.
    engine._order_id_aliases["mkt-bnb-2"] = "maker-bnb-1"
    rec.order_id = "mkt-bnb-2"
    applied_2 = engine.apply_exchange_fill(
        ExchangeFill(
            symbol="BNB/USDT",
            side="SELL",
            avg_price=444.4,
            filled_qty=0.05,
            fee_usdt=0.007,
            is_maker=False,
            order_id="mkt-bnb-2",
        )
    )
    assert applied_2 is True
    assert mt.pro_legs["BNB/USDT"][0] == pytest.approx(-0.05)
    assert mt.pro_legs["BNB/USDT"][1] == pytest.approx(444.4)
    assert rec.qty == pytest.approx(0.05)


def test_empty_targets_runs_emergency_hard_stops_and_ignores_stale_price() -> None:
    class _CloseRecordingExchange:
        def __init__(self) -> None:
            self.orders: list[tuple[str, str, float, dict]] = []

        def set_leverage(self, lev: int, sym: str) -> None:
            return None

        def create_order(
            self,
            sym: str,
            order_type: str,
            side: str,
            amount: float,
            price: float | None = None,
            params: dict | None = None,
        ) -> dict[str, object]:
            self.orders.append((sym, side, float(amount), dict(params or {})))
            return {
                "id": f"close-{len(self.orders)}",
                "status": "closed",
                "average": 90.0,
                "filled": float(amount),
                "remaining": 0.0,
                "fee": {"cost": 0.01},
            }

    engine = LiveStrategyEngine(["BTC/USDT", "SOL/USDT"])
    engine.market_type = "future"
    engine.testnet_order_enabled = True

    mt = next(s for s in engine.strategies if s.id == "macro-trend-majors")
    mt.status = "running"
    mt.allocated_capital = 500.0
    mt.pro_legs = {"SOL/USDT": (-2.0, 100.0)}  # short @ 100

    db = next(s for s in engine.strategies if s.id == "dip-buyer-swing")
    db.status = "running"
    db.allocated_capital = 500.0
    db.pro_legs = {"BTC/USDT": (0.05, 100.0)}  # long @ 100

    ex = _CloseRecordingExchange()

    # Stale/missing prices (0.0) with empty targets must NEVER falsely close legs.
    engine.on_market_tick(
        {"BTC/USDT": 0.0, "SOL/USDT": 0.0},
        {"BTC/USDT": 0.0, "SOL/USDT": 0.0},
        macro_trend_targets={},
        dip_buyer_targets={},
        exchange=ex,  # type: ignore[arg-type]
        is_sandbox=True,
    )
    assert "SOL/USDT" in mt.pro_legs
    assert "BTC/USDT" in db.pro_legs
    assert ex.orders == []

    # Breach HARD_STOP_PCT on both legs while target matrices remain empty -> emergency stop fires.
    breach_short = 100.0 * (1.0 + HARD_STOP_PCT + 0.02)
    breach_long = 100.0 * (1.0 - HARD_STOP_PCT - 0.02)
    engine.on_market_tick(
        {"BTC/USDT": breach_long, "SOL/USDT": breach_short},
        {"BTC/USDT": 0.0, "SOL/USDT": 0.0},
        macro_trend_targets={},
        dip_buyer_targets={},
        exchange=ex,  # type: ignore[arg-type]
        is_sandbox=True,
    )
    assert _wait_until(lambda: len(ex.orders) == 2)
    assert mt.pro_legs == {}
    assert db.pro_legs == {}
    assert "SOL/USDT" in mt.pro_stop_cooldowns
    assert mt.pro_stop_cooldowns["SOL/USDT"][0] == -1
    assert "BTC/USDT" in db.pro_stop_cooldowns
    assert db.pro_stop_cooldowns["BTC/USDT"][0] == 1
    assert all((p or {}).get("reduceOnly") is True for _, _, _, p in ex.orders)


def test_inflight_order_blocks_duplicate_rebalance_but_allows_hard_stop_canceling_resting() -> None:
    class _CancelCheckExchange:
        def __init__(self) -> None:
            self.canceled_ids: list[tuple[str, str]] = []
            self.orders: list[tuple[str, str, str, float, dict]] = []

        def set_leverage(self, lev: int, sym: str) -> None:
            return None

        def cancel_order(self, order_id: str, sym: str) -> dict[str, object]:
            self.canceled_ids.append((order_id, sym))
            return {"id": order_id, "status": "canceled"}

        def fetch_open_orders(self, sym: str, params: dict | None = None) -> list[dict]:
            return [{"id": "resting-lim-1", "type": "limit", "info": {"orderType": "LIMIT"}}]

        def create_order(
            self,
            sym: str,
            order_type: str,
            side: str,
            amount: float,
            price: float | None = None,
            params: dict | None = None,
        ) -> dict[str, object]:
            self.orders.append((sym, order_type, side, float(amount), dict(params or {})))
            return {
                "id": "stop-close-1",
                "status": "closed",
                "average": 120.0,
                "filled": float(amount),
                "remaining": 0.0,
                "fee": {"cost": 0.01},
            }

    engine = LiveStrategyEngine(["SOL/USDT"])
    engine.market_type = "future"
    engine.testnet_order_enabled = True
    engine.use_maker_orders = True

    mt = next(s for s in engine.strategies if s.id == "macro-trend-majors")
    mt.status = "running"
    mt.allocated_capital = 500.0
    mt.pro_legs = {"SOL/USDT": (-1.0, 100.0)}  # $100 short (-0.20x)

    with engine._lock:
        release_inflight = engine._mark_order_inflight_locked(mt.id, "SOL/USDT")

    ex = _CancelCheckExchange()
    # Normal rebalance (-0.20x -> -0.50x) must be skipped while an order on SOL/USDT is in-flight.
    engine.on_market_tick(
        {"SOL/USDT": 100.0},
        {"SOL/USDT": 0.0},
        macro_trend_targets={"SOL/USDT": -0.50},
        exchange=ex,  # type: ignore[arg-type]
        is_sandbox=True,
    )
    time.sleep(0.05)
    assert ex.orders == []
    assert mt.pro_legs["SOL/USDT"][0] == pytest.approx(-1.0)

    # Hard-stop breach must NOT be blocked by the in-flight rebalance guard,
    # and must cancel resting non-stop orders before closing.
    release_inflight()
    with engine._lock:
        engine._mark_order_inflight_locked(mt.id, "SOL/USDT")
    breach_p = 100.0 * (1.0 + HARD_STOP_PCT + 0.02)
    engine.on_market_tick(
        {"SOL/USDT": breach_p},
        {"SOL/USDT": 0.0},
        macro_trend_targets={"SOL/USDT": -0.50},
        exchange=ex,  # type: ignore[arg-type]
        is_sandbox=True,
    )
    assert _wait_until(lambda: len(ex.orders) == 1)
    assert ("resting-lim-1", "SOL/USDT:USDT") in ex.canceled_ids
    assert ex.orders[0][1] == "market"
    assert ex.orders[0][2] == "buy"
    assert (ex.orders[0][4] or {}).get("reduceOnly") is True


def test_should_abort_fallback_rechecked_inside_exchange_lock() -> None:
    class _TrackingExchange:
        def __init__(self) -> None:
            self.create_calls = 0

        def set_leverage(self, lev: int, sym: str) -> None:
            return None

        def fetch_order_book(self, sym: str, limit: int = 5) -> dict[str, list[list[float]]]:
            return {"bids": [[99.5, 5.0]], "asks": [[100.5, 5.0]]}

        def create_order(self, *args, **kwargs) -> dict[str, object]:
            self.create_calls += 1
            return {"id": "unexpected", "status": "closed"}

    for style in ("maker_post_only", "market"):
        ex = _TrackingExchange()
        ex_lock = threading.Lock()
        aborted = {"flag": False}
        results: list[str] = []

        ex_lock.acquire()

        def _worker(_style=style, _ex=ex, _lock=ex_lock, _aborted=aborted, _res=results) -> None:
            st = LiveStrategyEngine._dispatch_testnet_order(
                _ex,  # type: ignore[arg-type]
                True,
                "SOL/USDT",
                "BUY",
                1.0,
                market_type="future",
                order_style=_style,  # type: ignore[arg-type]
                ref_price=100.0,
                sync_exec=True,
                exchange_lock=_lock,
                should_abort_fallback=lambda: _aborted["flag"],
            )
            _res.append(st)

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        # Thread enters _dispatch_testnet_order with aborted=False and blocks on _lock.
        time.sleep(0.05)
        aborted["flag"] = True
        ex_lock.release()
        t.join(timeout=2.0)

        assert not t.is_alive()
        assert ex.create_calls == 0, f"expected 0 orders for {style} after lock-held abort"
        assert results == ["FILLED"]


def test_min_amount_exact_lot_passes_and_gtx_expired_breaks_polling_and_retries_once() -> None:
    class _MinLotExchange:
        markets = {
            "BIGLOT/USDT:USDT": {
                "active": True,
                "limits": {"amount": {"min": 0.1}, "cost": {"min": 5.0}},
            }
        }

        def amount_to_precision(self, sym: str, amt: float) -> float:
            step = 0.1
            return float(int(float(amt) / step + 1e-12) * step)

    engine = LiveStrategyEngine(["BIGLOT/USDT"])
    ex_min = _MinLotExchange()
    assert LiveStrategyEngine._exchange_min_notional(
        ex_min, "BIGLOT/USDT:USDT", price=100.0, include_min_amount_buffer=True
    ) == pytest.approx(10.5)
    assert engine._passes_live_entry_limits(
        ex_min,  # type: ignore[arg-type]
        True,
        "BIGLOT/USDT",
        0.1,
        100.0,
    )

    # Terminal status ('expired') from fetch_order must break polling immediately (<0.5s).
    class _ExpiredExchange:
        def __init__(self) -> None:
            self.limit_prices: list[float] = []
            self.market_calls = 0
            self.cancel_calls = 0

        def set_leverage(self, lev: int, sym: str) -> None:
            return None

        def fetch_order_book(self, sym: str, limit: int = 5) -> dict[str, list[list[float]]]:
            return {"bids": [[100.0, 5.0]], "asks": [[100.5, 5.0]]}

        def create_order(
            self,
            sym: str,
            order_type: str,
            side: str,
            amount: float,
            price: float | None = None,
            params: dict | None = None,
        ) -> dict[str, object]:
            if order_type == "limit":
                self.limit_prices.append(float(price or 0.0))
                return {"id": "lim-exp-1", "status": "open", "remaining": amount}
            self.market_calls += 1
            return {"id": "mkt-fb", "status": "closed", "average": 100.2, "filled": amount}

        def fetch_order(self, order_id: str, sym: str) -> dict[str, object]:
            return {"id": order_id, "status": "expired", "filled": 0.0, "remaining": 1.0}

        def cancel_order(self, order_id: str, sym: str) -> dict[str, object]:
            self.cancel_calls += 1
            return {"id": order_id, "status": "canceled"}

    ex_exp = _ExpiredExchange()
    t0 = time.monotonic()
    st_exp = LiveStrategyEngine._dispatch_testnet_order(
        ex_exp,  # type: ignore[arg-type]
        True,
        "SOL/USDT",
        "BUY",
        1.0,
        market_type="future",
        order_style="maker_post_only",
        ref_price=100.0,
        maker_timeout_sec=5.0,
        maker_poll_sec=2.0,
        sync_exec=True,
    )
    elapsed = time.monotonic() - t0
    assert st_exp == "FILLED"
    assert elapsed < 0.5, f"polling should exit immediately on expired, took {elapsed:.2f}s"
    assert ex_exp.cancel_calls == 0
    assert ex_exp.market_calls == 1

    # One passive GTX retry on -5022 steps 1 tick passive and succeeds without hitting market.
    class _RetryGtxExchange:
        markets = {
            "SOL/USDT:USDT": {
                "active": True,
                "precision": {"price": 0.01},
            }
        }

        def __init__(self) -> None:
            self.limit_prices: list[float] = []
            self.market_calls = 0

        def set_leverage(self, lev: int, sym: str) -> None:
            return None

        def fetch_order_book(self, sym: str, limit: int = 5) -> dict[str, list[list[float]]]:
            return {"bids": [[100.00, 5.0]], "asks": [[100.05, 5.0]]}

        def price_to_precision(self, sym: str, p: float) -> float:
            return round(float(p), 2)

        def create_order(
            self,
            sym: str,
            order_type: str,
            side: str,
            amount: float,
            price: float | None = None,
            params: dict | None = None,
        ) -> dict[str, object]:
            if order_type == "limit":
                self.limit_prices.append(float(price or 0.0))
                if len(self.limit_prices) == 1:
                    raise RuntimeError(
                        'binance {"code":-5022,"msg":"Post Only order will be rejected."}'
                    )
                return {
                    "id": "lim-retry-ok",
                    "status": "closed",
                    "average": float(price or 0.0),
                    "filled": float(amount),
                    "remaining": 0.0,
                    "fee": {"cost": 0.001},
                }
            self.market_calls += 1
            return {"id": "mkt-bad", "status": "closed", "average": 100.05, "filled": amount}

    ex_retry = _RetryGtxExchange()
    st_retry = LiveStrategyEngine._dispatch_testnet_order(
        ex_retry,  # type: ignore[arg-type]
        True,
        "SOL/USDT",
        "BUY",
        1.0,
        market_type="future",
        order_style="maker_post_only",
        ref_price=100.0,
        sync_exec=True,
        maker_gtx_retries=1,
    )
    assert st_retry == "FILLED"
    assert ex_retry.market_calls == 0
    assert ex_retry.limit_prices == [100.00, 99.99]


def test_flatten_all_positions_cooldown_blocks_immediate_reopen_and_clears_on_resize() -> None:
    class _SimpleFlatEx:
        def __init__(self) -> None:
            self.orders: list[tuple[str, str, float]] = []

        def set_leverage(self, lev: int, sym: str) -> None:
            return None

        def cancel_all_orders(self, sym: str) -> list[dict]:
            return []

        def fetch_open_orders(self, sym: str, params: dict | None = None) -> list[dict]:
            return []

        def create_order(
            self,
            sym: str,
            order_type: str,
            side: str,
            amount: float,
            price: float | None = None,
            params: dict | None = None,
        ) -> dict[str, object]:
            self.orders.append((sym, side, float(amount)))
            return {
                "id": f"ord-{len(self.orders)}",
                "status": "closed",
                "average": 100.0,
                "filled": float(amount),
                "remaining": 0.0,
                "fee": {"cost": 0.01},
            }

    engine = LiveStrategyEngine(["SOL/USDT"])
    engine.market_type = "future"
    engine.testnet_order_enabled = True
    engine.use_maker_orders = False

    mt = next(s for s in engine.strategies if s.id == "macro-trend-majors")
    mt.status = "running"
    mt.allocated_capital = 500.0
    mt.allocation_pct = 50.0
    mt.pro_legs = {"SOL/USDT": (-2.0, 100.0)}

    ex = _SimpleFlatEx()
    prices = {"SOL/USDT": 100.0}
    closed = engine.flatten_all_positions(prices, exchange=ex, is_sandbox=True)  # type: ignore[arg-type]
    assert closed == 1
    assert mt.pro_legs == {}
    assert mt.flatten_cooldown_until > time.monotonic()

    # Immediate tick after flatten must NOT reopen SOL/USDT!
    orders_before = len(ex.orders)
    engine.on_market_tick(
        prices,
        {"SOL/USDT": 0.0},
        macro_trend_targets={"SOL/USDT": -0.40},
        exchange=ex,  # type: ignore[arg-type]
        is_sandbox=True,
    )
    assert mt.pro_legs == {}
    assert len(ex.orders) == orders_before

    # Explicit resize clears flatten_cooldown_until and allows immediate reopen.
    engine.set_allocation("macro-trend-majors", 1000.0, allocation_pct=60.0, confirm_running=True)
    assert mt.flatten_cooldown_until == 0.0
    engine.on_market_tick(
        prices,
        {"SOL/USDT": 0.0},
        macro_trend_targets={"SOL/USDT": -0.40},
        exchange=ex,  # type: ignore[arg-type]
        is_sandbox=True,
    )
    assert "SOL/USDT" in mt.pro_legs
