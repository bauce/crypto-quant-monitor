"""Targeted regression tests for P0/P1/P2 audit fixes in engine, reconciler, and strategies."""

from __future__ import annotations

import threading
import time

import numpy as np
import pandas as pd
import pytest

from quant.strategies.fusion import FusionConfig, generate_fusion_weights
from quant.strategies.futures_pro import FuturesProConfig, _supertrend_direction
from quant.web.live_engine import (
    HARD_STOP_PCT,
    ExchangeFill,
    LiveLogRecord,
    LiveStrategyEngine,
    TechIndicators,
)
from quant.web.reconciler import PositionReconciler

SYMS = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT"]


def _wait_until(pred, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


# --------------------------------------------------------------------------- P0 #1 & P2 #44


def test_p0_1_futures_pro_long_exit_and_partial_trim_keep_reduce_only() -> None:
    calls: list[tuple[str, str, float, dict | None]] = []

    class _RecExchange:
        def set_leverage(self, lev: int, sym: str) -> None:
            pass

        def create_order(self, sym, order_type, side, amount, price=None, params=None):  # type: ignore[no-untyped-def]
            calls.append((order_type, side, float(amount), dict(params or {})))
            return {"id": f"o{len(calls)}", "status": "closed", "average": 100.0, "filled": amount}

    engine = LiveStrategyEngine(SYMS)
    engine.use_maker_orders = False
    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    pro.status = "running"
    pro.allocated_capital = 5_000.0
    pro.pro_legs["BTC/USDT"] = (10.0, 100.0)
    pro.last_trade_mono = 0.0

    # Full exit on long leg: must sell EXACT 10.0 with reduceOnly=True (no slip inflation)
    prices = {s: 100.0 for s in SYMS}
    engine.on_market_tick(
        prices,
        {s: 0.0 for s in SYMS},
        futures_pro_targets={"BTC/USDT": 0.0},
        exchange=_RecExchange(),  # type: ignore[arg-type]
        is_sandbox=True,
    )
    assert _wait_until(lambda: len(calls) >= 1)
    assert calls[0][1] == "sell"
    assert calls[0][2] == pytest.approx(10.0)
    assert calls[0][3] == {"reduceOnly": True}
    assert "BTC/USDT" not in pro.pro_legs

    # Non-flip partial trim (+100 -> +0.035x = $35 -> trim $65 < $105 BTC entry floor)
    # ReduceOnly trim must NOT be blocked by entry min-notional.
    calls.clear()
    pro.allocated_capital = 1_000.0
    pro.pro_legs["BTC/USDT"] = (1.0, 100.0)
    pro.last_trade_mono = 0.0
    engine.on_market_tick(
        prices,
        {s: 0.0 for s in SYMS},
        futures_pro_targets={"BTC/USDT": 0.035},
        exchange=_RecExchange(),  # type: ignore[arg-type]
        is_sandbox=True,
    )
    assert _wait_until(lambda: len(calls) >= 1)
    assert calls[0][1] == "sell"
    assert calls[0][2] <= 1.0 + 1e-8
    assert calls[0][3] == {"reduceOnly": True}


def test_p2_44_stale_ohlcv_leg_exit_and_per_symbol_stop_throttle() -> None:
    prices = {"BTC/USDT": 80.0, "ETH/USDT": 100.0, "SOL/USDT": 100.0, "BNB/USDT": 100.0}

    class _OkEx:
        def __init__(self) -> None:
            self.orders: list[tuple[str, str]] = []

        def set_leverage(self, lev: int, sym: str) -> None:
            pass

        def create_order(self, sym, order_type, side, amount, price=None, params=None):  # type: ignore[no-untyped-def]
            self.orders.append((sym, side))
            return {
                "id": f"o{len(self.orders)}",
                "status": "closed",
                "average": 80.0,
                "filled": amount,
            }

    engine2 = LiveStrategyEngine(SYMS)
    engine2.use_maker_orders = False
    pro2 = next(s for s in engine2.strategies if s.id == "futures-pro-v4")
    pro2.status = "running"
    pro2.allocated_capital = 5_000.0
    pro2.pro_legs["BTC/USDT"] = (10.0, 100.0)
    pro2.pro_legs["ETH/USDT"] = (10.0, 100.0)
    pro2.pro_legs["SOL/USDT"] = (10.0, 100.0)
    pro2.last_trade_mono = time.monotonic()  # inside 300s rebalance throttle
    ex2 = _OkEx()
    # BTC triggers software HARD_STOP_PCT; ETH dropped out of targets (full exit);
    # SOL wants to grow (+0.50). Inside the 300s throttle the two de-risking legs must
    # execute immediately while the exposure increase must NOT bypass the throttle.
    engine2.on_market_tick(
        prices,
        {s: 0.0 for s in SYMS},
        futures_pro_targets={"BTC/USDT": 0.20, "SOL/USDT": 0.50},
        exchange=ex2,  # type: ignore[arg-type]
        is_sandbox=True,
    )
    assert _wait_until(lambda: len(ex2.orders) >= 2)
    time.sleep(0.05)
    assert "BTC/USDT" not in pro2.pro_legs
    assert "ETH/USDT" not in pro2.pro_legs
    # SOL was NOT touched during the 300s throttle (only de-risking bypasses it)
    assert "SOL/USDT" in pro2.pro_legs
    assert {sym for sym, _ in ex2.orders} == {"BTC/USDT:USDT", "ETH/USDT:USDT"}

    # Once the throttle expires, the blocked SOL increase finally rebalances
    pro2.last_trade_mono = 0.0
    engine2.on_market_tick(
        prices,
        {s: 0.0 for s in SYMS},
        futures_pro_targets={"SOL/USDT": 0.50},
        exchange=ex2,  # type: ignore[arg-type]
        is_sandbox=True,
    )
    assert _wait_until(lambda: "SOL/USDT:USDT" in {sym for sym, _ in ex2.orders})


# --------------------------------------------------------------------------- P0 #2 & #3


def test_p0_2_partial_maker_fill_preserved_on_small_remainder_and_fallback_error() -> None:
    # Case A: remaining formats to 0.0 -> skip _place_market and emit maker fill
    class _PartialTinyRemEx:
        def __init__(self) -> None:
            self.market_calls = 0

        def amount_to_precision(self, sym: str, amt: float) -> str:
            if amt < 0.01:
                raise ValueError("minimum amount precision 0.01")
            return f"{amt:.2f}"

        def fetch_order_book(self, sym: str, limit: int = 5):  # type: ignore[no-untyped-def]
            return {"bids": [[99.5, 5.0]], "asks": [[100.5, 5.0]]}

        def create_order(self, sym, order_type, side, amount, price=None, params=None):  # type: ignore[no-untyped-def]
            if order_type == "market":
                self.market_calls += 1
            return {"id": "lim-p1", "status": "open", "remaining": amount}

        def fetch_order(self, oid: str, sym: str):  # type: ignore[no-untyped-def]
            return {
                "id": oid,
                "status": "canceled",
                "filled": 0.995,
                "remaining": 0.005,
                "average": 99.5,
                "fee": {"cost": 0.0198},
            }

        def cancel_order(self, oid: str, sym: str):  # type: ignore[no-untyped-def]
            return {"id": oid}

    fills: list[ExchangeFill] = []
    ex_a = _PartialTinyRemEx()
    st_a = LiveStrategyEngine._dispatch_testnet_order(
        ex_a,  # type: ignore[arg-type]
        True,
        "ETH/USDT",
        "BUY",
        1.0,
        order_style="maker_post_only",
        ref_price=100.0,
        maker_timeout_sec=0.01,
        maker_poll_sec=0.005,
        sync_exec=True,
        on_fill=fills.append,
    )
    assert st_a == "FILLED"
    assert ex_a.market_calls == 0
    assert len(fills) == 1
    assert fills[0].is_maker is True
    assert fills[0].filled_qty == pytest.approx(0.995)
    assert fills[0].avg_price == pytest.approx(99.5)
    assert fills[0].fee_usdt == pytest.approx(0.0198)

    # Case B: fallback raises after partial maker fill -> maker fill emitted, rollback suppressed
    class _PartialFailFallbackEx(_PartialTinyRemEx):
        def create_order(self, sym, order_type, side, amount, price=None, params=None):  # type: ignore[no-untyped-def]
            if order_type == "market":
                raise RuntimeError("fallback market rejected")
            return {"id": "lim-p2", "status": "open", "remaining": amount}

        def fetch_order(self, oid: str, sym: str):  # type: ignore[no-untyped-def]
            return {
                "id": oid,
                "status": "canceled",
                "filled": 0.6,
                "remaining": 0.4,
                "average": 99.5,
                "fee": {"cost": 0.012},
            }

    engine = LiveStrategyEngine(SYMS)
    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    pro.pro_legs["ETH/USDT"] = (1.0, 99.5)
    rolled_back = {"called": False}

    def _rb() -> None:
        rolled_back["called"] = True
        pro.pro_legs.pop("ETH/USDT", None)

    on_f, on_fail = engine._guarded_fill(_rb)
    fills_b: list[ExchangeFill] = []
    st_b = LiveStrategyEngine._dispatch_testnet_order(
        _PartialFailFallbackEx(),  # type: ignore[arg-type]
        True,
        "ETH/USDT",
        "BUY",
        1.0,
        order_style="maker_post_only",
        ref_price=100.0,
        maker_timeout_sec=0.01,
        maker_poll_sec=0.005,
        sync_exec=True,
        on_fill=lambda f: (fills_b.append(f), on_f(f)),
        on_exec_fail=on_fail,
    )
    assert st_b == "FAILED"
    assert len(fills_b) == 1 and fills_b[0].filled_qty == pytest.approx(0.6)
    assert rolled_back["called"] is False
    assert "ETH/USDT" in pro.pro_legs


def test_p0_3_sync_failed_dispatch_invokes_on_exec_fail_rollback() -> None:
    class _ZeroPrecisionEx:
        def amount_to_precision(self, sym: str, amt: float) -> str:
            return "0"

    rolled_back = {"called": False}
    st = LiveStrategyEngine._dispatch_testnet_order(
        _ZeroPrecisionEx(),  # type: ignore[arg-type]
        True,
        "BTC/USDT",
        "BUY",
        0.0001,
        sync_exec=True,
        on_exec_fail=lambda: rolled_back.__setitem__("called", True),
    )
    assert st == "FAILED"
    assert rolled_back["called"] is True


# --------------------------------------------------------------------------- P0 #4


def test_p0_4_funding_carry_sequenced_legs_and_rotation() -> None:
    # 1. Spot BUY fails -> Perp SELL is never placed and strategy rolls back to flat
    class _SpotFailEx:
        def __init__(self) -> None:
            self.orders: list[tuple[str, str]] = []

        def set_leverage(self, lev: int, sym: str) -> None:
            pass

        def create_order(self, sym, order_type, side, amount, price=None, params=None):  # type: ignore[no-untyped-def]
            self.orders.append((sym, side))
            if ":" not in sym:  # spot
                raise RuntimeError("spot insufficient balance")
            return {"id": "p1", "status": "closed", "filled": amount, "average": 100.0}

    engine = LiveStrategyEngine(SYMS)
    carry = next(s for s in engine.strategies if s.id == "funding-btc")
    carry.status = "running"
    carry.allocated_capital = 1000.0
    ex_sf = _SpotFailEx()
    prices = {s: 100.0 for s in SYMS}
    rates = {s: 0.005 for s in SYMS}
    rates["SOL/USDT"] = 0.040
    engine.on_market_tick(
        prices,
        {s: 0.0 for s in SYMS},
        funding_rates_pct=rates,
        exchange=ex_sf,  # type: ignore[arg-type]
        is_sandbox=True,
        funding_bucket=10,
    )
    assert _wait_until(lambda: not engine._carry_inflight)
    assert carry.pos_side == 0 and carry.pos_symbol is None
    assert all(":" not in sym for sym, _ in ex_sf.orders), "perp leg must not open if spot failed"

    # 2. Spot BUY fills, Perp SELL fails -> rolls back to flat & queues pending_spot_closes
    class _PerpFailEx:
        def set_leverage(self, lev: int, sym: str) -> None:
            pass

        def create_order(self, sym, order_type, side, amount, price=None, params=None):  # type: ignore[no-untyped-def]
            if ":" in sym:  # perp
                raise RuntimeError("perp margin rejected")
            return {"id": "sp1", "status": "closed", "filled": amount, "average": 100.0}

    engine2 = LiveStrategyEngine(SYMS)
    carry2 = next(s for s in engine2.strategies if s.id == "funding-btc")
    carry2.status = "running"
    carry2.allocated_capital = 1000.0
    engine2.on_market_tick(
        prices,
        {s: 0.0 for s in SYMS},
        funding_rates_pct=rates,
        exchange=_PerpFailEx(),  # type: ignore[arg-type]
        is_sandbox=True,
        funding_bucket=10,
    )
    assert _wait_until(lambda: not engine2._carry_inflight)
    assert carry2.pos_side == 0
    assert "SOL/USDT" in carry2.pending_spot_closes

    # 3. Naked perp (carry_spot_leg=False) computes real unrealized_pnl
    carry2.pos_symbol = "SOL/USDT"
    carry2.pos_side = -1
    carry2.pos_qty = 5.0
    carry2.entry_price = 100.0
    carry2.carry_spot_leg = False
    engine2._sync_position_summary(carry2, {"SOL/USDT": 110.0})
    assert carry2.unrealized_pnl == pytest.approx(-50.0)


# --------------------------------------------------------------------------- P0 #5


def test_p0_5_ema_confirmed_flip_waits_for_close_before_opening_opposite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from quant.web import live_engine as le

    class _FlipInd:
        bull = True

        def __call__(self, pts):  # type: ignore[no-untyped-def]
            cur = pts[-1] if pts else 100.0
            sign = 1.0 if self.bull else -1.0
            return TechIndicators(
                ema_fast=cur * (1.0 + sign * 0.005),
                ema_slow=cur,
                macd_hist=sign,
                rsi=55.0,
                signal_label="X",
                signal_tone="bull" if self.bull else "bear",
                detail="",
            )

    ind = _FlipInd()
    monkeypatch.setattr(le, "compute_tech_indicators", ind)

    gate = threading.Event()
    calls: list[tuple[str, dict | None]] = []

    class _SlowCloseEx:
        def set_leverage(self, lev: int, sym: str) -> None:
            pass

        def create_order(self, sym, order_type, side, amount, price=None, params=None):  # type: ignore[no-untyped-def]
            if (params or {}).get("reduceOnly"):
                gate.wait(timeout=1.0)
            calls.append((side, dict(params or {})))
            return {"id": f"e{len(calls)}", "status": "closed", "average": 100.0, "filled": amount}

    engine = LiveStrategyEngine(SYMS)
    ema = next(s for s in engine.strategies if s.id == "ema-cross-btc")
    ema.status = "running"
    ema.allocated_capital = 1000.0
    ema.pos_symbol = "BTC/USDT"
    ema.pos_side = 1
    ema.pos_qty = 10.0
    ema.entry_price = 100.0
    ema.last_trade_mono = 0.0
    engine._ticks["BTC/USDT"].extend([100.0] * 20)

    # Trigger confirmed bear flip with debounced ema_since_mono
    ind.bull = False
    ema.ema_state = -1
    ema.ema_since_mono = time.monotonic() - 120.0
    ema.ema_fired = False
    ex = _SlowCloseEx()
    engine._eval_ema_cross(ema, "BTC/USDT", {"BTC/USDT": 100.0}, ex, True)  # type: ignore[arg-type]
    # Close is in flight; no concurrent open thread was launched
    assert "ema-cross-btc" in engine._close_inflight
    assert len(calls) == 0

    gate.set()
    assert _wait_until(lambda: "ema-cross-btc" not in engine._close_inflight)
    assert len(calls) == 1
    assert calls[0][1].get("reduceOnly") is True

    # Next tick opens the short cleanly
    ema.last_trade_mono = 0.0
    engine._eval_ema_cross(ema, "BTC/USDT", {"BTC/USDT": 100.0}, ex, True)  # type: ignore[arg-type]
    assert _wait_until(lambda: len(calls) >= 2)
    assert calls[1][0] == "sell" and not calls[1][1].get("reduceOnly")


# --------------------------------------------------------------------------- P0 #6


def test_p0_6_flatten_is_sync_cancels_resting_limits_and_preserves_missing_price_leg() -> None:
    events: list[str] = []

    class _RestCancelEx:
        def __init__(self) -> None:
            self.open_orders = [
                {"id": "lim-open", "symbol": "BTC/USDT:USDT", "type": "limit"},
                {"id": "sl-open", "symbol": "BTC/USDT:USDT", "type": "STOP_MARKET"},
            ]

        def fetch_open_orders(self, sym=None, since=None, limit=None, params=None):  # type: ignore[no-untyped-def]
            if params and params.get("stop"):
                return [o for o in self.open_orders if "STOP" in str(o["type"])]
            return list(self.open_orders)

        def cancel_order(self, oid: str, sym: str, params=None):  # type: ignore[no-untyped-def]
            events.append(f"cancel:{oid}")
            self.open_orders = [o for o in self.open_orders if o["id"] != oid]
            return {"id": oid}

        def create_order(self, sym, order_type, side, amount, price=None, params=None):  # type: ignore[no-untyped-def]
            events.append(f"create:{order_type}:{side}")
            return {"id": "mkt-c", "status": "closed", "average": 100.0, "filled": amount}

    engine = LiveStrategyEngine(SYMS)
    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    pro.status = "running"
    pro.pro_legs = {"BTC/USDT": (1.0, 100.0)}
    ex = _RestCancelEx()

    closed = engine.flatten_all_positions({"BTC/USDT": 100.0}, exchange=ex, is_sandbox=True)  # type: ignore[arg-type]
    assert closed == 1
    # Synchronous execution: orders already completed before flatten_all_positions returned!
    assert "create:market:sell" in events
    assert events.index("cancel:lim-open") < events.index("create:market:sell")
    assert "cancel:sl-open" in events
    assert events.index("create:market:sell") < events.index("cancel:sl-open")

    # _close_all_pro_legs_locked must NOT wipe a leg whose cur_p <= 0 was skipped
    pro.pro_legs = {"BTC/USDT": (1.0, 0.0), "ETH/USDT": (2.0, 100.0)}
    engine._close_all_pro_legs_locked(pro, {"ETH/USDT": 100.0}, None, False)
    assert "ETH/USDT" not in pro.pro_legs
    assert "BTC/USDT" in pro.pro_legs


# --------------------------------------------------------------------------- P0 #7 & P2 #47


def test_p0_7_4045_preserves_sibling_strategy_stops_and_p2_47_precision_rejects() -> None:
    class _Sibling4045Ex:
        def __init__(self) -> None:
            self.canceled: list[str] = []
            self.open_orders = [
                {"id": "own-1", "type": "STOP_MARKET", "clientOrderId": "qfl-futures-pro-v4-1"},
                {"id": "sib-1", "type": "STOP_MARKET", "clientOrderId": "qfl-fusion-pro-2"},
                {"id": "leg-1", "type": "STOP_MARKET", "clientOrderId": "qfl-legacy-9"},
            ]

        def price_to_precision(self, sym: str, p: float) -> str:
            return f"{p:.2f}"

        def fetch_open_orders(self, sym=None, since=None, limit=None, params=None):  # type: ignore[no-untyped-def]
            return list(self.open_orders)

        def cancel_order(self, oid: str, sym: str, params=None):  # type: ignore[no-untyped-def]
            self.canceled.append(oid)
            self.open_orders = [o for o in self.open_orders if o["id"] != oid]
            return {"id": oid}

        def create_order(self, sym, order_type, side, amount, price=None, params=None):  # type: ignore[no-untyped-def]
            raise RuntimeError('binance {"code":-4045,"msg":"Reach max stop order limit."}')

    ex = _Sibling4045Ex()
    res = LiveStrategyEngine._place_hard_stop_order(
        ex,  # type: ignore[arg-type]
        "BTC/USDT:USDT",
        "buy",
        1.0,
        100.0,
        0.10,
        stop_order_tag="qfl-futures-pro-v4",
    )
    assert res == "failed:4045"
    assert "own-1" in ex.canceled
    assert "leg-1" in ex.canceled
    assert "sib-1" not in ex.canceled

    # P2 #47: precision errors outside old keyword whitelist return 0.0 / failed:other
    class _WeirdAmtErrEx:
        def amount_to_precision(self, sym: str, amt: float) -> str:
            raise RuntimeError("LOT_SIZE filter violation")

    class _WeirdPriceErrEx:
        def amount_to_precision(self, sym: str, amt: float) -> str:
            return f"{amt:.4f}"

        def price_to_precision(self, sym: str, p: float) -> str:
            raise RuntimeError("PRICE_FILTER tick error")

    assert LiveStrategyEngine._format_order_qty(_WeirdAmtErrEx(), "BTC/USDT:USDT", 1.23456) == 0.0
    errs: list[str] = []
    res_p = LiveStrategyEngine._place_hard_stop_order(
        _WeirdPriceErrEx(),  # type: ignore[arg-type]
        "BTC/USDT:USDT",
        "buy",
        1.0,
        100.0,
        0.1,
        on_error=errs.append,
    )
    assert res_p == "failed:other"
    assert errs and "止损价精度转换失败" in errs[0]


# --------------------------------------------------------------------------- P0 #10


def test_p0_10_apply_fill_by_order_id_closed_qty_grid_weighted_and_carry_fee_split() -> None:
    engine = LiveStrategyEngine(SYMS)
    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    fus = next(s for s in engine.strategies if s.id == "fusion-pro")
    # Two strategies place same-symbol BUY with distinct order_ids
    pro.pro_legs["BTC/USDT"] = (1.0, 100.0)
    fus.pro_legs["BTC/USDT"] = (1.0, 100.0)
    rec_pro = LiveLogRecord(
        timestamp="00:00:00",
        strategy_id="futures-pro-v4",
        strategy_name="FP",
        symbol="BTC/USDT",
        side="BUY",
        price=100.0,
        signal_price=100.0,
        qty=1.0,
        notional_usdt=100.0,
        fee=0.05,
        fee_rate_pct=0.05,
        slippage_usdt=0.0,
        slippage_bps=0.0,
        realized_pnl=None,
        order_type="LIMIT (Post-Only)",
        status="FILLED",
        order_id="oid-pro",
    )
    rec_fus = LiveLogRecord(
        timestamp="00:00:01",
        strategy_id="fusion-pro",
        strategy_name="FUS",
        symbol="BTC/USDT",
        side="BUY",
        price=100.0,
        signal_price=100.0,
        qty=1.0,
        notional_usdt=100.0,
        fee=0.05,
        fee_rate_pct=0.05,
        slippage_usdt=0.0,
        slippage_bps=0.0,
        realized_pnl=None,
        order_type="LIMIT (Post-Only)",
        status="FILLED",
        order_id="oid-fus",
    )
    engine._logs.appendleft(rec_pro)
    engine._logs.appendleft(rec_fus)

    # Partial then final fill for oid-pro must target rec_pro, not rec_fus, and not double-count
    assert engine.apply_exchange_fill(
        ExchangeFill(
            symbol="BTC/USDT", side="BUY", avg_price=98.0, filled_qty=0.4,
            fee_usdt=0.008, is_maker=True, order_id="oid-pro", is_partial=True,
        )
    )
    assert rec_pro.fill_confirmed is False
    assert engine.maker_fills_count == 0
    assert engine.apply_exchange_fill(
        ExchangeFill(
            symbol="BTC/USDT", side="BUY", avg_price=99.0, filled_qty=1.0,
            fee_usdt=0.02, is_maker=True, order_id="oid-pro", is_partial=False,
        )
    )
    assert rec_pro.fill_confirmed is True
    assert rec_fus.fill_confirmed is False
    assert engine.maker_fills_count == 1
    assert pro.pro_legs["BTC/USDT"][1] == pytest.approx(99.0)
    assert fus.pro_legs["BTC/USDT"][1] == pytest.approx(100.0)

    # Flip closed_qty scaling: flip +10 -> -10 (qty=20, closed_qty=10)
    pro.realized_pnl = 0.0
    flip_rec = LiveLogRecord(
        timestamp="00:00:02",
        strategy_id="futures-pro-v4",
        strategy_name="FP",
        symbol="ETH/USDT",
        side="SELL",
        price=100.0,
        signal_price=100.0,
        qty=20.0,
        notional_usdt=2000.0,
        fee=1.0,
        fee_rate_pct=0.05,
        slippage_usdt=0.0,
        slippage_bps=0.0,
        realized_pnl=0.0,
        order_type="MARKET",
        status="FILLED",
        order_id="oid-flip",
        closed_qty=10.0,
    )
    engine._logs.appendleft(flip_rec)
    pro.pro_legs["ETH/USDT"] = (-10.0, 100.0)
    assert engine.apply_exchange_fill(
        ExchangeFill(
            symbol="ETH/USDT", side="SELL", avg_price=102.0, filled_qty=20.0,
            fee_usdt=1.0, is_maker=False, order_id="oid-flip",
        )
    )
    # pnl_adj = (102 - 100) * closed_qty(10) = +20.0 (not 40.0!)
    assert pro.realized_pnl == pytest.approx(20.0)

    # Grid-ETH weighted average entry on add-on slice (not overwritten)
    grid = next(s for s in engine.strategies if s.id == "grid-eth")
    grid.pos_symbol = "ETH/USDT"
    grid.pos_side = 1
    grid.pos_qty = 0.6  # 0.5 @ 2000 + 0.1 @ 1990 = 1998.3333
    grid.entry_price = (0.5 * 2000.0 + 0.1 * 1990.0) / 0.6
    grid_rec = LiveLogRecord(
        timestamp="00:00:03",
        strategy_id="grid-eth",
        strategy_name=grid.name,
        symbol="ETH/USDT",
        side="BUY",
        price=1990.0,
        signal_price=1990.0,
        qty=0.1,
        notional_usdt=199.0,
        fee=0.04,
        fee_rate_pct=0.02,
        slippage_usdt=0.0,
        slippage_bps=0.0,
        realized_pnl=None,
        order_type="LIMIT (Maker)",
        status="FILLED",
        order_id="oid-grid",
    )
    engine._logs.appendleft(grid_rec)
    assert engine.apply_exchange_fill(
        ExchangeFill(
            symbol="ETH/USDT", side="BUY", avg_price=1984.0, filled_qty=0.1,
            fee_usdt=0.04, is_maker=True, order_id="oid-grid",
        )
    )
    expected_avg = (0.5 * 2000.0 + 0.1 * 1984.0) / 0.6
    assert grid.entry_price == pytest.approx(expected_avg, abs=1e-4)

    # Funding-BTC 2-leg fee split preserves spot fee when perp fill backfills
    carry = next(s for s in engine.strategies if s.id == "funding-btc")
    carry.status = "running"
    carry.allocated_capital = 1000.0
    engine._open_funding_carry_locked(carry, "SOL/USDT", 100.0, 50, None, False)
    spot_log = next(r for r in engine.logs if r.order_type == "LIMIT (Maker-Carry-Spot)")
    perp_log = next(r for r in engine.logs if r.order_type == "LIMIT (Maker-Carry)")
    assert spot_log.fee == pytest.approx(900.0 * 0.0010, abs=1e-3)
    assert perp_log.fee == pytest.approx(900.0 * 0.0002, abs=1e-3)
    perp_log.status = "FILLED"
    perp_log.order_id = "oid-carry-perp"
    assert engine.apply_exchange_fill(
        ExchangeFill(
            symbol="SOL/USDT", side="SELL", avg_price=100.0, filled_qty=perp_log.qty,
            fee_usdt=0.18, is_maker=True, order_id="oid-carry-perp",
        )
    )
    # Spot fee (~0.90) must still be accounted in carry.fees_paid!
    assert carry.fees_paid >= 1.0


# --------------------------------------------------------------------------- P1 #24 & #25


def test_p1_24_reconciler_unknown_price_sign_flip_gross_and_funding_pnl() -> None:
    class _Strat:
        def __init__(self, sid: str, legs: dict[str, tuple[float, float]]) -> None:
            self.id = sid
            self.pos_symbol = None
            self.pos_side = 0
            self.pos_qty = 0.0
            self.pro_legs = legs

    class _Pos:
        def __init__(self, sym: str, side: str, contracts: float) -> None:
            self.symbol = sym
            self.side = side
            self.contracts = contracts

    rec = PositionReconciler()
    # 1. Missing price (0.0) must NEVER classify 0.1 BTC as DUST
    r_nopx = rec.reconcile([_Strat("futures-pro-v4", {})], [_Pos("BTC/USDT", "LONG", 0.1)], {})
    assert r_nopx.dust_symbols == []
    assert [d.drift_type for d in r_nopx.drifts] == ["ORPHAN_EXCHANGE"]

    # 2. Sign flip with diff_usd < $15 MUST still flag QTY_OR_SIDE_DRIFT
    r_flip = rec.reconcile(
        [_Strat("futures-pro-v4", {"SOL/USDT": (0.05, 100.0)})],
        [_Pos("SOL/USDT", "SHORT", 0.05)],
        {"SOL/USDT": 100.0},
    )
    assert [d.drift_type for d in r_flip.drifts] == ["QTY_OR_SIDE_DRIFT"]

    # 3. Opposing strategies netting to 0 report gross_mismatches without ORPHAN/MISSING wipeout
    r_gross = rec.reconcile(
        [
            _Strat("futures-pro-v4", {"ETH/USDT": (1.0, 2000.0)}),
            _Strat("fusion-pro", {"ETH/USDT": (-1.0, 2000.0)}),
        ],
        [_Pos("ETH/USDT", "LONG", 1.0)],
        {"ETH/USDT": 2000.0},
    )
    assert r_gross.gross_mismatches == 1
    assert [d.drift_type for d in r_gross.drifts] == ["QTY_OR_SIDE_DRIFT"]
    assert r_gross.confirmed_missing_symbols == []

    # 4. sync_missing settles real funding-btc perp PnL (not hardcoded 0.0)
    engine = LiveStrategyEngine(SYMS)
    carry = next(s for s in engine.strategies if s.id == "funding-btc")
    carry.pos_symbol = "BTC/USDT"
    carry.pos_side = -1
    carry.pos_qty = 1.0
    carry.entry_price = 100.0
    carry.carry_spot_leg = False
    carry.last_trade_mono = 0.0
    engine.sync_missing_exchange_positions(["BTC/USDT"], {"BTC/USDT": 120.0})
    assert carry.realized_pnl < -19.0


def test_p1_25_stop_reconcile_runs_rest_calls_outside_engine_lock() -> None:
    lock_held_during_rest: list[bool] = []
    engine = LiveStrategyEngine(SYMS)
    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    pro.status = "running"
    pro.allocated_capital = 5000.0
    pro.pro_legs["BTC/USDT"] = (1.0, 100.0)
    engine._last_stop_reconcile_ts = 0.0  # force stop reconcile on this tick

    class _LockProbeEx:
        def fetch_open_orders(self, sym=None, since=None, limit=None, params=None):  # type: ignore[no-untyped-def]
            # Try acquiring engine._lock from a separate thread to prove it is NOT held!
            acquired = {"ok": False}

            def _probe() -> None:
                got = engine._lock.acquire(blocking=False)
                acquired["ok"] = got
                if got:
                    engine._lock.release()

            t = threading.Thread(target=_probe)
            t.start()
            t.join(timeout=1.0)
            lock_held_during_rest.append(not acquired["ok"])
            return [
                {
                    "id": "sl-1",
                    "type": "STOP_MARKET",
                    "clientOrderId": f"{engine._stop_tag_for('futures-pro-v4')}-1",
                }
            ]

    engine.on_market_tick(
        {s: 100.0 for s in SYMS},
        {s: 0.0 for s in SYMS},
        exchange=_LockProbeEx(),  # type: ignore[arg-type]
        is_sandbox=True,
    )
    assert lock_held_during_rest and all(held is False for held in lock_held_during_rest)
    assert HARD_STOP_PCT > 0


# --------------------------------------------------------------------------- P1 #26 & P2 #49


def test_p1_26_fusion_startup_seeding_intraday_exit_and_nan_safety() -> None:
    # Window starts at 10:00 UTC and ends at 22:00 UTC (never crosses 00:00 UTC!)
    idx = pd.date_range("2026-01-01 10:00", periods=100, freq="1h", tz="UTC")
    close_btc = 100.0 * np.exp(np.cumsum(np.full(100, 0.005)))
    close_eth = 100.0 * np.exp(np.cumsum(np.full(100, -0.005)))
    # Inject a NaN mid-series to verify no permanent NaN lock-in
    close_eth_s = pd.Series(close_eth, index=idx)
    close_eth_s.iloc[80] = np.nan
    universe = {
        "BTC": pd.DataFrame(
            {
                "open": close_btc,
                "high": close_btc * 1.005,
                "low": close_btc * 0.995,
                "close": close_btc,
                "volume": 1000.0,
            },
            index=idx,
        ),
        "ETH": pd.DataFrame(
            {
                "open": close_eth_s,
                "high": close_eth_s * 1.005,
                "low": close_eth_s * 0.995,
                "close": close_eth_s,
                "volume": 1000.0,
            },
            index=idx,
        ),
    }
    cfg = FusionConfig(
        trend_source="ema_momentum",
        mom_span=24,
        slow_span=12,
        fast_span=4,
        rev_window=12,
        vol_span=12,
        whale_breakout_span=12,
        rebalance_every=24,
    )
    w = generate_fusion_weights(universe, cfg)
    assert w.notna().all().all()
    assert float(w.iloc[24:].abs().sum().sum()) > 0.0, "must seed at warmup without 00:00 UTC"


def test_p2_49_supertrend_mixed_tz_and_intrabucket_gap() -> None:
    idx_utc = pd.date_range("2026-01-01 00:00", periods=300, freq="1h", tz="UTC")
    c_btc = 100.0 * np.exp(np.cumsum(np.full(300, 0.003)))
    c_eth = 100.0 * np.exp(np.cumsum(np.full(300, -0.003)))
    # Drop one 1h bar inside a 6h bucket on ETH and give ETH a +08:00 timezone
    df_btc = pd.DataFrame(
        {"open": c_btc, "high": c_btc * 1.01, "low": c_btc * 0.99, "close": c_btc},
        index=idx_utc,
    )
    df_eth = pd.DataFrame(
        {"open": c_eth, "high": c_eth * 1.01, "low": c_eth * 0.99, "close": c_eth},
        index=idx_utc,
    ).drop(idx_utc[152])  # inside [150..155], keeps 155 (last_offset == 5)
    df_eth.index = df_eth.index.tz_convert("Asia/Shanghai")

    cfg = FuturesProConfig(st_atr_window=6)
    dir_df = _supertrend_direction({"BTC": df_btc, "ETH": df_eth}, cfg, hours=6, mult=3.0)
    assert (dir_df["BTC"].iloc[-10:] > 0).all()
    assert (dir_df["ETH"].iloc[-10:] < 0).all()


# --------------------------------------------------------------------------- P2 #45, #46, #48


def test_p2_45_46_48_grid_pending_spot_and_pairs_missing_price() -> None:
    engine = LiveStrategyEngine(SYMS)
    grid = next(s for s in engine.strategies if s.id == "grid-eth")
    assert grid.allocated_capital == pytest.approx(0.0)

    # Blocked BUY (risk_halted) must NOT advance grid_last_slot
    grid.allocated_capital = 300.0
    grid.status = "running"
    grid.grid_anchor = 2000.0
    grid.grid_last_slot = 8
    engine.risk_halted = True
    engine._eval_trailing_grid(grid, "ETH/USDT", {"ETH/USDT": 1980.0}, None, False)
    assert grid.grid_last_slot == 8

    # P2 #46: pending_spot_closes is NOT dropped after 3 consecutive failures
    class _AlwaysFailSpotEx:
        def create_order(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            raise RuntimeError("502 bad gateway")

    carry = next(s for s in engine.strategies if s.id == "funding-btc")
    carry.pending_spot_closes["BTC/USDT"] = 0.5
    for _ in range(4):
        engine._pending_spot_close_next_mono["BTC/USDT"] = 0.0
        engine._flush_pending_spot_closes_locked(
            carry, {"BTC/USDT": 50000.0}, _AlwaysFailSpotEx(), True  # type: ignore[arg-type]
        )
    assert carry.pending_spot_closes.get("BTC/USDT") == pytest.approx(0.5)
    assert engine._pending_spot_close_fails.get("BTC/USDT") == 4

    # P2 #48: _eval_pairs with missing ETH/USDT price must not raise KeyError
    pairs = next(s for s in engine.strategies if s.id == "pairs-eth-btc")
    pairs.allocated_capital = 200.0
    pairs.status = "running"
    pairs.last_trade_mono = 0.0
    engine._ticks["ETH/USDT"].extend([2000.0] * 20)
    engine._ticks["BTC/USDT"].extend([60000.0] * 20)
    engine._eval_pairs(pairs, {"BTC/USDT": 60000.0}, None, False)
    assert pairs.pos_side == 0


def test_integration_ws_partial_cancel_then_market_fallback_oid_alias() -> None:
    """WS CANCELED partial Maker fill is superseded when Market fallback binds a new oid."""
    from quant.web.ws_feed import BinanceUserDataStream

    engine = LiveStrategyEngine(SYMS)
    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    pro.status = "running"
    pro.pro_legs["BTC/USDT"] = (1.0, 100.0)
    pro.fees_paid = 0.05

    rec = LiveLogRecord(
        timestamp="00:00:00",
        strategy_id="futures-pro-v4",
        strategy_name=pro.name,
        symbol="BTC/USDT",
        side="BUY",
        price=100.0,
        signal_price=100.0,
        qty=1.0,
        notional_usdt=100.0,
        fee=0.05,
        fee_rate_pct=0.05,
        slippage_usdt=0.0,
        slippage_bps=0.0,
        realized_pnl=None,
        order_type="LIMIT (Post-Only)",
        status="FILLED",
        order_id="",
    )
    engine._logs.appendleft(rec)

    log_box: list[LiveLogRecord] = [rec]
    oid_box: list[str] = []
    on_oid = engine._make_oid_tracker(log_box, oid_box)

    def _on_ws_fill(ev: dict[str, object]) -> None:
        side_raw = str(ev.get("side") or "BUY").upper()
        engine.apply_exchange_fill(
            ExchangeFill(
                symbol=str(ev.get("symbol") or ""),
                side="SELL" if side_raw == "SELL" else "BUY",
                avg_price=float(ev.get("avg_price") or 0.0),
                filled_qty=float(ev.get("filled_qty") or 0.0),
                fee_usdt=float(ev.get("fee_usdt") or 0.0),
                is_maker=bool(ev.get("is_maker", False)),
                order_id=str(ev.get("order_id") or ""),
                realized_pnl=(
                    float(ev["realized_pnl"]) if ev.get("realized_pnl") is not None else None
                ),
            )
        )

    uds = BinanceUserDataStream(object(), on_order_fill=_on_ws_fill)

    # 1) Maker order placed -> binds maker-1
    on_oid("maker-1")
    # 2) Maker fills 0.4 @ 99.0 then is CANCELED by timeout -> WS delivers partial maker fill
    uds.ingest_event(
        {
            "e": "ORDER_TRADE_UPDATE",
            "o": {
                "s": "BTCUSDT",
                "S": "BUY",
                "i": "maker-1",
                "x": "TRADE",
                "X": "PARTIALLY_FILLED",
                "ap": "99.0",
                "z": "0.4",
                "l": "0.4",
                "L": "99.0",
                "n": "0.008",
                "N": "USDT",
                "m": True,
                "rp": "0",
            },
        }
    )
    uds.ingest_event(
        {
            "e": "ORDER_TRADE_UPDATE",
            "o": {
                "s": "BTCUSDT",
                "S": "BUY",
                "i": "maker-1",
                "x": "CANCELED",
                "X": "CANCELED",
                "ap": "99.0",
                "z": "0.4",
            },
        }
    )
    assert rec.fill_confirmed is True
    assert engine.maker_fills_count == 1
    assert engine.taker_fills_count == 0

    # 3) Market fallback order mkt-2 fills remaining 0.6 @ 101.0 -> blended avg 100.2, fee 0.038
    on_oid("mkt-2")
    assert rec.order_id == "mkt-2"
    applied = engine.apply_exchange_fill(
        ExchangeFill(
            symbol="BTC/USDT",
            side="BUY",
            avg_price=100.2,
            filled_qty=1.0,
            fee_usdt=0.038,
            is_maker=False,
            order_id="mkt-2",
        )
    )
    assert applied is True
    assert engine.maker_fills_count == 0
    assert engine.taker_fills_count == 1
    assert rec.order_type == "MARKET (Taker-Fill)"
    assert rec.price == pytest.approx(100.2)
    assert rec.fee == pytest.approx(0.0379, abs=1e-4)
    assert pro.pro_legs["BTC/USDT"][1] == pytest.approx(100.2)

    # 4) Late WS FILLED event for mkt-2 (0.6 <= 1.0) must be deduplicated
    uds.ingest_event(
        {
            "e": "ORDER_TRADE_UPDATE",
            "o": {
                "s": "BTCUSDT",
                "S": "BUY",
                "i": "mkt-2",
                "x": "TRADE",
                "X": "FILLED",
                "ap": "101.0",
                "z": "0.6",
                "l": "0.6",
                "L": "101.0",
                "n": "0.03",
                "N": "USDT",
                "m": False,
                "rp": "0",
            },
        }
    )
    assert engine.taker_fills_count == 1
    assert rec.price == pytest.approx(100.2)
