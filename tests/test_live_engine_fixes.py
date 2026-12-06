"""Regression tests for the live-execution bugfix batch (live_engine / ws_feed / reconciler)."""

from __future__ import annotations

import time

import ccxt
import pytest

from quant.web.live_engine import (
    DUST_NOTIONAL_USD,
    ExchangeFill,
    LiveLogRecord,
    LiveStrategyEngine,
)
from quant.web.reconciler import PositionReconciler
from quant.web.ws_feed import BinanceUserDataStream, BinanceWebSocketFeed

SYMS = ["BTC/USDT", "ETH/USDT", "BNB/USDT", "SOL/USDT", "XRP/USDT"]


# ----------------------------------------------------------------------------- helpers


class _BoomExchange:
    """create_order always raises -> dispatch must fail and roll back."""

    def __init__(self) -> None:
        self.created: list[tuple[str, str, object]] = []

    def set_leverage(self, lev: int, sym: str) -> None:
        pass

    def create_order(self, sym, order_type, side, amount, price=None, params=None):  # type: ignore[no-untyped-def]
        self.created.append((sym, order_type, params))
        raise RuntimeError("insufficient margin")


def _wait_until(pred, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


# ----------------------------------------------------------------------------- fix 1


def test_async_dispatch_failure_rolls_back_internal_leg() -> None:
    """Ghost position: async FILLED + thread failure must undo the pro_leg booking."""
    engine = LiveStrategyEngine(SYMS)
    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    pro.status = "running"
    pro.allocated_capital = 10_000.0
    ex = _BoomExchange()
    prices = {sym: 100.0 for sym in SYMS}
    chgs = {sym: 0.0 for sym in SYMS}
    engine.on_market_tick(
        prices,
        chgs,
        futures_pro_targets={"BTC/USDT": 0.40},
        exchange=ex,  # type: ignore[arg-type]
        is_sandbox=True,
    )
    # Booked optimistically + async thread spawned
    assert "BTC/USDT" in pro.pro_legs
    assert _wait_until(lambda: len(ex.created) >= 1)
    assert _wait_until(lambda: "BTC/USDT" not in pro.pro_legs), (
        "async failure must roll back the ghost leg"
    )
    assert pro.trades_count == 0
    assert pro.fees_paid == pytest.approx(0.0)
    assert engine.logs[0].status == "FAILED"


# ----------------------------------------------------------------------------- fix 2


def test_close_failure_keeps_stop_order_alive() -> None:
    """Close flow must NOT cancel the protective stop before the close order succeeds."""

    class _CloseFailExchange:
        def __init__(self) -> None:
            self.canceled: list[str] = []
            self.open_orders = [{"id": "sl-1", "type": "STOP_MARKET"}]

        def set_leverage(self, lev: int, sym: str) -> None:
            pass

        def fetch_open_orders(self, sym=None):  # type: ignore[no-untyped-def]
            return list(self.open_orders)

        def cancel_order(self, oid, sym):  # type: ignore[no-untyped-def]
            self.canceled.append(oid)
            return {"id": oid}

        def create_order(self, sym, order_type, side, amount, price=None, params=None):  # type: ignore[no-untyped-def]
            if order_type == "market":
                raise RuntimeError("418 teapot")
            return {"id": "stop-1", "status": "open"}

    ex = _CloseFailExchange()
    errs: list[str] = []
    st = LiveStrategyEngine._dispatch_testnet_order(
        ex,  # type: ignore[arg-type]
        True,
        "BTC/USDT",
        "SELL",
        1.0,
        market_type="future",
        order_style="market",
        cancel_stop_orders=True,
        reduce_only=True,
        sync_exec=True,
        on_order_error=lambda _s, _d, m: errs.append(m),
    )
    assert st == "FAILED"
    assert errs, "close failure must be reported"
    assert ex.canceled == [], "stop must stay live when the close order failed"


# ----------------------------------------------------------------------------- fix 3


def test_hard_stop_only_touches_own_tagged_orders() -> None:
    class _MultiStopExchange:
        def __init__(self) -> None:
            self.canceled: list[str] = []
            self.placed: list[dict] = []
            self.open_orders = [
                {"id": "sl-a", "type": "STOP_MARKET", "clientOrderId": "qfl-a-1"},
                {"id": "sl-b", "type": "STOP_MARKET", "clientOrderId": "qfl-b-1"},
            ]

        def price_to_precision(self, sym, price):  # type: ignore[no-untyped-def]
            return f"{price:.2f}"

        def fetch_open_orders(self, sym=None):  # type: ignore[no-untyped-def]
            return list(self.open_orders)

        def cancel_order(self, oid, sym):  # type: ignore[no-untyped-def]
            self.canceled.append(oid)
            self.open_orders = [o for o in self.open_orders if o["id"] != oid]
            return {"id": oid}

        def create_order(self, sym, order_type, side, amount, price=None, params=None):  # type: ignore[no-untyped-def]
            self.placed.append(dict(params or {}))
            return {"id": "new-1", "status": "open"}

    ex = _MultiStopExchange()
    errors: list[str] = []
    LiveStrategyEngine._place_hard_stop_order(
        ex,  # type: ignore[arg-type]
        "BTC/USDT:USDT",
        "buy",
        1.0,
        60000.0,
        0.05,
        stop_order_tag="qfl-a",
        on_error=errors.append,
    )
    assert ex.canceled == ["sl-a"], "must not cancel another strategy's stop"
    assert ex.placed and str(ex.placed[0].get("newClientOrderId", "")).startswith("qfl-a")
    assert errors == []

    # cancel failure -> retried once, then alerted (never silent)
    class _CancelFailExchange(_MultiStopExchange):
        def cancel_order(self, oid, sym):  # type: ignore[no-untyped-def]
            raise RuntimeError("500")

    ex2 = _CancelFailExchange()
    errs2: list[str] = []
    LiveStrategyEngine._cancel_symbol_stop_orders(
        ex2, "BTC/USDT:USDT", client_id_prefix="qfl-a", on_error=errs2.append  # type: ignore[arg-type]
    )
    assert len(errs2) == 1 and "撤销失败" in errs2[0]


# ----------------------------------------------------------------------------- fix 4


def test_maker_timeout_fetch_failure_abands_unconfirmed_fallback() -> None:
    class _AmbiguousExchange:
        def __init__(self) -> None:
            self.market_calls = 0

        def fetch_order_book(self, sym, limit=5):  # type: ignore[no-untyped-def]
            return {"bids": [[100.0, 2.0]], "asks": [[101.0, 2.0]]}

        def create_order(self, sym, order_type, side, amount, price=None, params=None):  # type: ignore[no-untyped-def]
            if order_type == "market":
                self.market_calls += 1
            return {"id": "lim-1", "status": "open", "remaining": amount}

        def fetch_order(self, oid, sym):  # type: ignore[no-untyped-def]
            raise RuntimeError("fetch_order down")

        def cancel_order(self, oid, sym):  # type: ignore[no-untyped-def]
            raise RuntimeError("-2011 Unknown order sent")  # ambiguous response

    ex = _AmbiguousExchange()
    errs: list[str] = []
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
        on_order_error=lambda _s, _d, m: errs.append(m),
    )
    assert st == "FAILED"
    assert ex.market_calls == 0, "must not market-fallback from stale data"
    assert errs and "UNCONFIRMED" in errs[0]


# ----------------------------------------------------------------------------- fix 5


def test_funding_carry_perp_reconcile_queues_spot_close_and_flushes() -> None:
    engine = LiveStrategyEngine(SYMS)
    carry = next(s for s in engine.strategies if s.id == "funding-btc")
    prices = {sym: 100.0 for sym in SYMS}
    chgs = {sym: 0.0 for sym in SYMS}

    # Open the delta-neutral carry (simulated: no exchange, orders not sent)
    carry.status = "running"
    carry.allocated_capital = 1000.0
    engine.on_market_tick(prices, chgs, funding_bucket=10)
    # force state if the default eval did not open it
    if carry.pos_side == 0:
        engine._open_funding_carry_locked(carry, "BTC/USDT", 100.0, 10, None, False)
    assert carry.pos_side == 0 or carry.pos_symbol == "BTC/USDT"
    # deterministic setup for the reconcile path:
    carry.status = "running"
    carry.pos_symbol = "BTC/USDT"
    carry.pos_side = -1
    carry.pos_qty = 0.5
    carry.entry_price = 100.0
    carry.carry_spot_leg = True
    carry.last_trade_mono = 0.0

    actions = engine.sync_missing_exchange_positions(["BTC/USDT"], prices)
    assert carry.pending_spot_closes.get("BTC/USDT") == pytest.approx(0.5)
    assert any("现货对冲腿" in a for a in actions)

    # Next live tick with a send-capable exchange flushes the queued spot sell
    class _SpotCloseExchange:
        def __init__(self) -> None:
            self.orders: list[tuple[str, str]] = []

        def create_order(self, sym, order_type, side, amount, price=None, params=None):  # type: ignore[no-untyped-def]
            self.orders.append((sym, side))
            return {"id": "x", "status": "closed", "filled": amount, "average": 100.0}

    ex = _SpotCloseExchange()
    engine.on_market_tick(prices, chgs, exchange=ex, is_sandbox=True)  # type: ignore[arg-type]
    assert carry.pending_spot_closes == {}
    assert ("BTC/USDT", "sell") in ex.orders


# ----------------------------------------------------------------------------- fix 6


def test_state_persistence_covers_cooldowns_and_fill_confirmed() -> None:
    engine = LiveStrategyEngine(SYMS)
    whale = next(s for s in engine.strategies if s.id == "whale-flow-pro")
    whale.last_trade_mono = time.monotonic()  # fresh trade -> 900s cooldown active
    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    pro.pro_stop_cooldowns["BTC/USDT"] = (1, time.monotonic() + 6 * 3600.0)
    grid = next(s for s in engine.strategies if s.grid_anchor is not None)
    grid.grid_anchor = 123.4
    grid.grid_last_slot = 4
    engine._logs.appendleft(
        LiveLogRecord(
            timestamp="00:00:00",
            strategy_id="x",
            strategy_name="x",
            symbol="BTC/USDT",
            side="BUY",
            price=1.0,
            signal_price=1.0,
            qty=1.0,
            notional_usdt=1.0,
            fee=0.0,
            fee_rate_pct=0.0,
            slippage_usdt=0.0,
            slippage_bps=0.0,
            realized_pnl=None,
            order_type="MARKET",
            status="FILLED",
            fill_confirmed=True,
        )
    )
    payload = engine.export_state()

    restored = LiveStrategyEngine(SYMS)
    restored.import_state(payload)
    r_whale = next(s for s in restored.strategies if s.id == "whale-flow-pro")
    r_pro = next(s for s in restored.strategies if s.id == "futures-pro-v4")
    r_grid = next(s for s in restored.strategies if s.id == grid.id)
    assert r_whale.last_trade_mono > 0.0
    # whale 900s cooldown survives the restart
    now = time.monotonic()
    assert (now - r_whale.last_trade_mono) < 900.0
    assert "BTC/USDT" in r_pro.pro_stop_cooldowns
    cd_dir, cd_expiry = r_pro.pro_stop_cooldowns["BTC/USDT"]
    assert cd_dir == 1 and cd_expiry > now, "12h stop cooldown must survive restart"
    assert r_grid.grid_anchor == pytest.approx(123.4)
    assert r_grid.grid_last_slot == 4
    # old FILLED log restored as confirmed -> late fills cannot pollute it
    rec = restored.logs[0]
    assert rec.fill_confirmed is True
    applied = restored.apply_exchange_fill(
        ExchangeFill(
            symbol="BTC/USDT", side="BUY", avg_price=999.0, filled_qty=1.0,
            fee_usdt=0.0, is_maker=False,
        )
    )
    assert applied is False
    assert rec.price == pytest.approx(1.0)


def test_exported_cooldown_epoch_semantics() -> None:
    engine = LiveStrategyEngine(SYMS)
    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    pro.last_trade_mono = time.monotonic()
    payload = engine.export_state()
    item = next(x for x in payload["strategies"] if x["id"] == pro.id)  # type: ignore[index]
    assert int(item["last_trade_ms"]) > 1_700_000_000_000  # type: ignore[index]


# ----------------------------------------------------------------------------- fix 7


def test_user_ws_base_follows_exchange_environment() -> None:
    ex_sandbox = ccxt.binance({"options": {"defaultType": "future"}})
    ex_sandbox.set_sandbox_mode(True)
    assert (
        BinanceUserDataStream.resolve_ws_base(ex_sandbox, sandbox=True)
        == "wss://stream.binancefuture.com/private/ws/"
    )

    ex_demo = ccxt.binance({"options": {"defaultType": "future"}})
    ex_demo.enable_demo_trading(True)
    # demo REST + legacy sandbox=True must NOT connect to the testnet stream
    assert BinanceUserDataStream.resolve_ws_base(ex_demo, sandbox=True) == (
        "wss://fstream.binancefuture.com/private/ws/"
    )

    ex_main = ccxt.binance({"options": {"defaultType": "future"}})
    assert (
        BinanceUserDataStream.resolve_ws_base(ex_main, sandbox=True)
        == "wss://fstream.binance.com/private/ws/"
    )
    # non-ccxt object -> legacy fallback
    assert (
        BinanceUserDataStream.resolve_ws_base(object(), sandbox=True)
        == "wss://stream.binancefuture.com/private/ws/"
    )

    events: list[str] = []
    uds = BinanceUserDataStream(
        ex_main,
        sandbox=False,
        on_account_event=lambda: events.append("acct"),
    )
    assert uds.ingest_event({"e": "ACCOUNT_UPDATE"}) == "ACCOUNT_UPDATE"
    assert uds.ingest_event({"data": {"e": "ACCOUNT_UPDATE"}}) == "ACCOUNT_UPDATE"
    assert len(events) == 2


# ----------------------------------------------------------------------------- fix 8


def test_ws_feed_per_symbol_freshness() -> None:
    feed = BinanceWebSocketFeed(SYMS)
    with feed._lock:
        feed._connected = True
    for sym in SYMS[:4]:
        feed.ingest_message(
            {
                "data": {
                    "e": "24hrTicker",
                    "s": sym.replace("/", ""),
                    "c": "100.0",
                    "P": "1.0",
                    "h": "101.0",
                    "l": "99.0",
                    "q": "1000000",
                }
            }
        )
    assert feed.is_fresh(symbol="BTC/USDT") is True
    assert feed.is_fresh(symbol="XRP/USDT") is False  # never updated

    # Force BTC stale: only global last-msg stamp fresh, BTC per-symbol old.
    with feed._lock:
        feed._symbol_updated_mono["BTC/USDT"] = time.monotonic() - 60.0
        feed._last_msg_mono = time.monotonic()
    assert feed.is_fresh(symbol="BTC/USDT") is False
    stale = feed.get_latest_tickers()
    assert "BTC/USDT" not in stale, "stale ticker must not leak into decisions"
    assert "ETH/USDT" in stale
    assert feed.get_latest_tickers(max_age_sec=None)["BTC/USDT"].price == 100.0


# ----------------------------------------------------------------------------- fix 9


def test_dust_threshold_shared_and_annotated() -> None:
    from quant.web import reconciler as rec_mod

    assert rec_mod.DUST_NOTIONAL_USD is DUST_NOTIONAL_USD

    class _S:
        id = "futures-pro-v4"
        pos_symbol = None
        pos_side = 0
        pos_qty = 0.0
        pro_legs: dict[str, tuple[float, float]] = {}

    class _P:
        def __init__(self, symbol: str, side: str, contracts: float) -> None:
            self.symbol = symbol
            self.side = side
            self.contracts = contracts

    strategies = [_S()]
    actual = [_P("SOL/USDT", "LONG", 0.05)]  # $5 residue with no expectation
    rep = PositionReconciler().reconcile(strategies, actual, {"SOL/USDT": 100.0})
    assert rep.mismatches == 0
    assert [d.drift_type for d in rep.drifts] == []
    assert rep.dust_symbols and rep.dust_symbols[0].startswith("DUST SOL/USDT")
    assert "DUST" in rep.summary
    # Above threshold still becomes a real ORPHAN drift
    actual2 = [_P("SOL/USDT", "LONG", 1.0)]  # $100
    rep2 = PositionReconciler().reconcile(strategies, actual2, {"SOL/USDT": 100.0})
    assert [d.drift_type for d in rep2.drifts] == ["ORPHAN_EXCHANGE"]


# ---------------------------------------------------------------- leverage-change flattening


class _FlatExchange:
    """Records dispatched orders; set_leverage can be told to fail like Binance's
    'position already open' rejection."""

    def __init__(self, lev_fail: bool = False) -> None:
        self.lev_fail = lev_fail
        self.orders: list[tuple[str, str, object, dict | None]] = []
        self.leverage_calls: list[tuple[int, str]] = []

    def set_leverage(self, lev: int, sym: str) -> None:
        self.leverage_calls.append((lev, sym))
        if self.lev_fail:
            raise RuntimeError("-4028: No need to change leverage")

    def create_order(self, sym, order_type, side, amount, price=None, params=None):  # type: ignore[no-untyped-def]
        self.orders.append((sym, side, amount, params))
        return {
            "id": f"o{len(self.orders)}",
            "status": "closed",
            "average": 100.0,
            "price": 100.0,
            "filled": amount,
            "remaining": 0.0,
            "fee": {"cost": 0.05},
        }


def test_flatten_all_positions_closes_ledger_without_pausing() -> None:
    engine = LiveStrategyEngine(SYMS)
    engine.market_type = "future"
    engine.testnet_order_enabled = True
    single = next(s for s in engine.strategies if s.id == "ema-cross-btc")
    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    single.status = "running"
    single.pos_side = 1
    single.pos_symbol = "BTC/USDT"
    single.pos_qty = 0.01
    single.entry_price = 95.0
    pro.status = "running"
    pro.pro_legs = {"ETH/USDT": (0.5, 100.0), "SOL/USDT": (-2.0, 100.0)}

    prices = {sym: 100.0 for sym in SYMS}
    ex = _FlatExchange()
    closed = engine.flatten_all_positions(prices, exchange=ex, is_sandbox=True)

    assert closed == 2
    assert single.pos_side == 0 and single.pos_qty == 0.0
    assert pro.pro_legs == {}
    # Positions flattened but strategies stay running (unlike 一键全平 stop-all).
    assert single.status == "running" and pro.status == "running"
    assert _wait_until(lambda: len(ex.orders) >= 3)
    assert all((p or {}).get("reduceOnly") is True for _, _, _, p in ex.orders)


def test_flatten_all_positions_demo_mode_leaves_exchange_untouched() -> None:
    engine = LiveStrategyEngine(SYMS)
    s = next(x for x in engine.strategies if x.id == "breakout-btc")
    s.pos_side = -1
    s.pos_symbol = "BTC/USDT"
    s.pos_qty = 0.02
    s.entry_price = 105.0
    closed = engine.flatten_all_positions({sym: 100.0 for sym in SYMS}, exchange=None)
    assert closed == 1
    assert s.pos_side == 0


def test_set_leverage_failure_surfaces_notice_and_still_fills() -> None:
    notices: list[str] = []
    ex = _FlatExchange(lev_fail=True)
    status = LiveStrategyEngine._dispatch_testnet_order(
        ex,
        True,
        "BTC/USDT",
        "BUY",
        0.01,
        market_type="future",
        leverage=3,
        ref_price=100.0,
        sync_exec=True,
        on_notice=notices.append,
    )
    assert status == "FILLED"
    assert len(ex.orders) == 1
    assert any("杠杆" in n and "-4028" in n for n in notices)


def test_software_hard_stop_closes_leg_without_exchange_stop_order() -> None:
    """Software-side 18% stop closes the leg even when exchange STOP_MARKET is capped."""
    created: list[tuple[str, str, object]] = []

    class _NoStopExchange:
        def set_leverage(self, lev: int, sym: str) -> None:
            pass

        def amount_to_precision(self, sym: str, amt: float) -> str:
            return f"{amt:.4f}"

        def price_to_precision(self, sym: str, p: float) -> str:
            return f"{p:.2f}"

        def fetch_open_orders(self, sym=None):  # type: ignore[no-untyped-def]
            return []

        def cancel_order(self, oid: str, sym: str) -> dict[str, str]:
            return {"id": oid}

        def create_order(
            self, sym, order_type, side, amount, price=None, params=None
        ):  # type: ignore[no-untyped-def]
            created.append((order_type, side, amount))
            return {"id": "o1", "status": "closed", "average": 11900.0, "filled": amount}

    engine = LiveStrategyEngine(SYMS)
    engine.use_maker_orders = False
    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    pro.status = "running"
    pro.allocated_capital = 10_000.0
    pro.pro_legs["BTC/USDT"] = (-1.0, 10000.0)  # short, 18% stop at 11800
    pro.last_trade_mono = 0.0

    prices = {s: 100.0 for s in SYMS}
    prices["BTC/USDT"] = 11900.0  # crossed the 11800 stop
    engine.on_market_tick(
        prices,
        {s: 0.0 for s in SYMS},
        futures_pro_targets={"BTC/USDT": -0.3},  # still wants short, but stop overrides
        exchange=_NoStopExchange(),  # type: ignore[arg-type]
        is_sandbox=True,
    )
    time.sleep(0.05)
    assert "BTC/USDT" not in pro.pro_legs, "software stop must close the short leg"
    assert pro.pro_stop_cooldowns.get("BTC/USDT", (0, 0))[0] == -1
    assert any(c[1] == "buy" for c in created), "should have bought to cover the short"


def test_reconcile_4045_keeps_leg_under_software_hard_stop() -> None:
    """On -4045 (max stop orders) with active software HARD_STOP_PCT, keep leg alive & alert."""
    calls: list[tuple[str, str]] = []

    class _CapExchange:
        def set_leverage(self, lev: int, sym: str) -> None:
            pass

        def amount_to_precision(self, sym: str, amt: float) -> str:
            return f"{amt:.4f}"

        def price_to_precision(self, sym: str, p: float) -> str:
            return f"{p:.2f}"

        def fetch_open_orders(self, sym=None):  # type: ignore[no-untyped-def]
            return []

        def cancel_order(self, oid: str, sym: str) -> dict[str, str]:
            return {"id": oid}

        def create_order(
            self, sym, order_type, side, amount, price=None, params=None
        ):  # type: ignore[no-untyped-def]
            calls.append((order_type, side))
            if order_type == "STOP_MARKET":
                raise RuntimeError('binance {"code":-4045,"msg":"Reach max stop order limit."}')
            return {"id": "o1", "status": "closed", "average": 9900.0, "filled": amount}

    engine = LiveStrategyEngine(SYMS)
    engine.use_maker_orders = False
    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    pro.status = "running"
    pro.allocated_capital = 10_000.0
    pro.pro_legs["BTC/USDT"] = (-1.0, 10000.0)

    prices = {s: 100.0 for s in SYMS}
    prices["BTC/USDT"] = 9900.0  # below the 18% stop, so software stop stays quiet
    engine._reconcile_stop_orders_locked(_CapExchange(), True, prices)  # type: ignore[arg-type]
    time.sleep(0.05)

    assert "BTC/USDT" in pro.pro_legs, "healthy leg stays open under software HARD_STOP_PCT"
    assert not any(c[0] == "market" for c in calls), "must not churn-close on -4045"
    assert engine.last_order_error and "-4045" in engine.last_order_error
    assert "BTC/USDT" not in pro.pro_stop_cooldowns
