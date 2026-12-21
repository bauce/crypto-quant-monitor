"""Tests for the local FastAPI quant monitoring dashboard and live strategy engine."""

from __future__ import annotations

import base64
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from quant.web.database import Database
from quant.web.live_engine import (
    ExchangeFill,
    LiveLogRecord,
    LiveStrategyEngine,
    WhaleSignal,
    compute_tech_indicators,
)
from quant.web.reconciler import PositionReconciler
from quant.web.risk_notify import AccountRiskGuard, RiskConfig, WebhookNotifier
from quant.web.server import create_app
from quant.web.state import DEFAULT_SYMBOLS, ConnectRequest, DashboardState, PositionItem
from quant.web.storage import HistoryStore
from quant.web.ws_feed import BinanceUserDataStream, BinanceWebSocketFeed


def _demo_state() -> DashboardState:
    return DashboardState(
        seed=1,
        enable_public_market_fetch=False,
        database_url="sqlite://",
        auto_load_saved=False,
        enable_background_worker=False,
    )


def test_index_serves_html() -> None:
    client = TestClient(create_app(_demo_state()))
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Quant Local Monitor" in resp.text
    assert 'id="settings-panel" class="card settings-card hidden"' in resp.text
    assert 'id="radar-guard-section"' in resp.text


def test_snapshot_returns_demo_pnl_markets_and_strategies() -> None:
    client = TestClient(create_app(_demo_state()))
    resp = client.get("/api/snapshot")
    assert resp.status_code == 200
    data = resp.json()

    assert data["connection"]["mode"] == "demo"
    assert data["pnl"]["total_equity"] > 0
    assert "strategy_pnl" in data["pnl"]
    assert len(data["equity_curve"]) >= 40
    assert len(data["markets"]) == len(DEFAULT_SYMBOLS)
    assert len(data["strategies"]) == 14
    assert isinstance(data["logs"], list)


def test_connect_without_keys_stays_in_demo_with_error() -> None:
    client = TestClient(create_app(_demo_state()))
    resp = client.post(
        "/api/connect",
        json={"exchange_id": "binance", "api_key": "", "api_secret": "", "sandbox": True},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "demo"
    assert body["connected"] is False
    assert body["last_error"] is not None


def test_toggle_and_bulk_aggressive_controls() -> None:
    client = TestClient(create_app(_demo_state()))
    # grid-eth starts paused under noise-filtered defaults -> toggle to running, then back to paused
    r1 = client.post("/api/strategies/grid-eth/toggle")
    assert r1.status_code == 200
    assert r1.json()["status"] == "running"

    r2 = client.post("/api/strategies/grid-eth/toggle")
    assert r2.status_code == 200
    assert r2.json()["status"] == "paused"

    r_stop = client.post("/api/strategies/aggressive/stop")
    assert r_stop.status_code == 200
    agg_stopped = [s for s in r_stop.json() if s["tier"] == "aggressive"]
    assert all(s["status"] == "paused" for s in agg_stopped)

    r_start = client.post("/api/strategies/aggressive/start")
    assert r_start.status_code == 200
    agg_started = [s for s in r_start.json() if s["tier"] == "aggressive"]
    assert all(s["status"] == "running" for s in agg_started if s["allocation_pct"] > 0)
    assert all(s["status"] == "paused" for s in agg_started if s["allocation_pct"] <= 0)

    r_all_start = client.post("/api/strategies/all/start")
    assert r_all_start.status_code == 200
    assert all(s["status"] == "running" for s in r_all_start.json() if s["allocation_pct"] > 0)
    assert all(s["status"] == "paused" for s in r_all_start.json() if s["allocation_pct"] <= 0)

    r_all_stop = client.post("/api/strategies/all/stop")
    assert r_all_stop.status_code == 200
    assert all(s["status"] == "paused" for s in r_all_stop.json())

    r_order = client.post("/api/execution/testnet-order/toggle")
    assert r_order.status_code == 200
    assert r_order.json()["testnet_auto_order"] is False

    r_missing = client.post("/api/strategies/nonexistent/toggle")
    assert r_missing.status_code == 404


def test_strategy_notify_toggle_and_persistence() -> None:
    state = _demo_state()
    client = TestClient(create_app(state))

    snap = client.get("/api/snapshot").json()
    by_id = {s["id"]: s for s in snap["strategies"]}
    assert by_id["grid-eth"]["notify_enabled"] is True

    r = client.post("/api/strategies/grid-eth/notify")
    assert r.status_code == 200
    assert r.json()["notify_enabled"] is False

    # Persisted across a state round-trip (snapshot reflects the toggle)
    snap2 = client.get("/api/snapshot").json()
    assert {s["id"]: s for s in snap2["strategies"]}["grid-eth"]["notify_enabled"] is False

    r2 = client.post("/api/strategies/grid-eth/notify")
    assert r2.json()["notify_enabled"] is True


def test_live_engine_tracks_market_surge_and_opens_positions() -> None:
    state = _demo_state()
    base = {sym: 100.0 for sym in DEFAULT_SYMBOLS}
    chgs = {sym: 1.0 for sym in DEFAULT_SYMBOLS}
    # Allocate capital and enable breakout-sol explicitly (defaults to 0% monitor-only)
    state._engine.set_allocation(
        "breakout-sol", state.current_available_capital(), allocation_pct=10.0
    )
    state._engine.toggle_strategy("breakout-sol", base)
    for _ in range(8):
        state._engine.on_market_tick(base, chgs)

    # Simulate an aggressive +2.5% surge in SOL/USDT
    surged = dict(base)
    surged["SOL/USDT"] = 102.5
    chgs["SOL/USDT"] = 6.5
    state._engine.on_market_tick(surged, chgs)

    # Move SOL higher to +4.0% so open long positions register positive MTM PnL
    surged["SOL/USDT"] = 104.0
    state._engine.on_market_tick(surged, chgs)

    assert len(state._engine.logs) >= 1
    assert state._engine.total_strategy_pnl > 0.0


def test_disconnect_clears_credentials() -> None:
    client = TestClient(create_app(_demo_state()))
    resp = client.post("/api/disconnect")
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "demo"
    assert body["masked_api_key"] == ""


def test_live_mode_starts_pnl_from_zero_and_does_not_leak_demo_history() -> None:
    class _FakeExchange:
        def fetch_tickers(self, symbols: list[str]) -> dict[str, dict[str, float]]:
            return {
                sym: {"last": 100.0, "percentage": 0.0, "high": 105.0, "low": 95.0}
                for sym in symbols
            }

        def fetch_balance(self) -> dict[str, dict[str, float]]:
            return {
                "total": {"USDT": 10000.0, "BTC": 1.0, "LTC": 2.0},
                "free": {"USDT": 10000.0, "BTC": 1.0, "LTC": 2.0},
                "used": {"USDT": 0.0, "BTC": 0.0, "LTC": 0.0},
            }

        def fetch_my_trades(self, symbol: str, limit: int = 8) -> list[dict[str, object]]:
            return []

    state = _demo_state()
    state._mode = "live"
    state._sandbox = False
    state._exchange = _FakeExchange()  # type: ignore[assignment]
    state._live_equity_history.clear()
    state._live_account_fees = 0.0
    state._live_account_logs.clear()
    state._engine.reset(clear_ticks=True)
    state._engine.set_all_aggressive(False, {})

    snap = state.get_snapshot()
    # USDT (10000) + BTC (1 * 100) + LTC (2 * 100) = 10300
    assert snap.pnl.total_equity == 10300.0
    assert snap.pnl.daily_pnl == 0.0
    assert snap.pnl.daily_pnl_pct == 0.0
    assert snap.pnl.strategy_pnl == 0.0


def test_save_and_delete_credentials_in_database(tmp_path: Path) -> None:
    db_file = tmp_path / "state.db"
    state = DashboardState(
        seed=1,
        enable_public_market_fetch=False,
        database_url=f"sqlite:///{db_file}",
        auto_load_saved=False,
        enable_background_worker=False,
    )
    req = ConnectRequest(
        exchange_id="binance",
        api_key="test_key_12345678",
        api_secret="test_secret_abcdef",
        sandbox=True,
        remember=True,
    )
    state._save_credentials(req)
    assert state._saved_locally is True
    assert state._db.get_setting("api_credentials")["api_key"] == "test_key_12345678"

    status = state.disconnect()
    assert status.saved_locally is False
    assert state._db.get_setting("api_credentials") is None


def test_settings_database_endpoint_and_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QUANT_STATE_DIR", str(tmp_path))
    state = _demo_state()
    client = TestClient(create_app(state))

    d = client.get("/api/settings/database").json()
    assert d["dialect"] == "sqlite"
    assert d["url"] == "sqlite://"

    # Save a SQLite file DB: tests connection and writes db_config.json to the state dir.
    target = tmp_path / "app.db"
    r = client.post("/api/settings/database", json={"dialect": "sqlite", "database": str(target)})
    assert r.json()["ok"] is True
    assert (tmp_path / "db_config.json").exists()

    # A refused connection returns ok=False instead of crashing.
    r2 = client.post(
        "/api/settings/database",
        json={"dialect": "postgresql", "host": "127.0.0.1", "port": 1, "database": "x"},
    )
    assert r2.json()["ok"] is False


def test_cross_database_migration_copies_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QUANT_STATE_DIR", str(tmp_path))
    src = tmp_path / "src.db"
    state = DashboardState(
        seed=1,
        enable_public_market_fetch=False,
        database_url=f"sqlite:///{src}",
        auto_load_saved=False,
        enable_background_worker=False,
    )
    # Populate the source database.
    state._db.set_setting(
        "api_credentials", {"exchange_id": "binance", "api_key": "K", "api_secret": "S"}
    )
    state._db.save_runtime_state({"strategies": [{"id": "x"}], "risk_guard": {"tripped": False}})
    now = int(time.time())
    state._db.record_equity("demo", 100.0, 0.0, 0.0, ts=now, min_interval_sec=0)
    state._db.record_trade(
        strategy_id="s1",
        strategy_name="S",
        symbol="BTC/USDT",
        side="BUY",
        price=1.0,
        signal_price=1.0,
        qty=1.0,
        notional_usdt=1.0,
        fee=0.1,
        slippage_bps=1.0,
        realized_pnl=None,
        order_type="MARKET",
        ts=now,
    )

    client = TestClient(create_app(state))
    dst = tmp_path / "dst.db"
    r = client.post(
        "/api/settings/database",
        json={"dialect": "sqlite", "database": str(dst), "migrate": True},
    )
    body = r.json()
    assert body["ok"] is True
    assert body["migrated_rows"] == 4  # 1 setting + 1 runtime + 1 equity + 1 trade
    assert body["requires_restart"] is False  # live switch, no restart needed

    target = Database(f"sqlite:///{dst}")
    try:
        assert target.get_setting("api_credentials")["api_key"] == "K"
        # runtime_state is refreshed to the current in-memory engine state after switch
        rt = target.load_runtime_state()
        assert isinstance(rt, dict) and "strategies" in rt
        assert len(target.get_equity_history("demo", "7d")) == 1
        assert target.get_strategy_analytics(30)[0].trades_count == 1
    finally:
        target.close()


def test_futures_mode_fetches_positions_and_reports_leverage() -> None:
    class _FakeFuturesExchange:
        def fetch_tickers(self, symbols: list[str]) -> dict[str, dict[str, float]]:
            return {
                sym: {"last": 60000.0, "percentage": 2.0, "high": 61000.0, "low": 59000.0}
                for sym in symbols
            }

        def fetch_balance(self) -> dict[str, dict[str, float]]:
            return {
                "total": {"USDT": 15000.0},
                "free": {"USDT": 12000.0},
                "used": {"USDT": 3000.0},
            }

        def fetch_positions(self) -> list[dict[str, object]]:
            return [
                {
                    "symbol": "BTC/USDT:USDT",
                    "side": "short",
                    "contracts": 0.15,
                    "entryPrice": 60500.0,
                    "markPrice": 60000.0,
                    "liquidationPrice": 78000.0,
                    "leverage": 5,
                    "unrealizedPnl": 75.0,
                    "initialMargin": 1815.0,
                }
            ]

        def fetch_my_trades(self, symbol: str, limit: int = 8) -> list[dict[str, object]]:
            return []

    state = _demo_state()
    state._mode = "live"
    state._market_type = "future"
    state._leverage = 5
    state._sandbox = False
    state._exchange = _FakeFuturesExchange()  # type: ignore[assignment]
    state._engine.market_type = "future"
    state._engine.leverage = 5
    state._engine.set_all_strategies(False, {})

    snap = state.get_snapshot()
    assert snap.connection.market_type == "future"
    assert snap.connection.leverage == 5
    assert len(snap.positions) == 1
    pos = snap.positions[0]
    assert pos.symbol == "BTC/USDT"
    assert pos.side == "SHORT"
    assert pos.unrealized_pnl == 75.0
    assert pos.leverage == 5


def test_default_initialization_starts_all_strategies_paused() -> None:
    state = _demo_state()
    assert len(state._engine.strategies) == 14
    assert all(s.status == "paused" for s in state._engine.strategies)
    assert state._engine.total_strategy_pnl == 0.0
    assert state._engine.logs == []


def test_strategy_allocation_slider_and_amount() -> None:
    state = _demo_state()
    client = TestClient(create_app(state))
    avail = state.current_available_capital()

    # Explicitly start futures-pro-v4 (50%) and whale-flow-pro (25%) for this lock/rebalance test
    assert client.post("/api/strategies/futures-pro-v4/toggle").json()["status"] == "running"
    assert client.post("/api/strategies/whale-flow-pro/toggle").json()["status"] == "running"

    # Running strategy MUST require confirm_running=True (HTTP 409 without confirmation)
    r_need_confirm = client.post(
        "/api/strategies/whale-flow-pro/allocation", json={"allocation_pct": 30.0}
    )
    assert r_need_confirm.status_code == 409

    # With confirm_running=True, running whale-flow-pro adjusts live within remaining 50%
    r_live = client.post(
        "/api/strategies/whale-flow-pro/allocation",
        json={"allocation_pct": 30.0, "confirm_running": True},
    )
    assert r_live.status_code == 200
    assert r_live.json()["allocation_pct"] == 30.0

    # Pushing running whale-flow-pro past 100% - other_running(50%) clamps cleanly to 50.0%
    r_live_clamp = client.post(
        "/api/strategies/whale-flow-pro/allocation",
        json={"allocation_pct": 80.0, "confirm_running": True},
    )
    assert r_live_clamp.status_code == 200
    assert r_live_clamp.json()["allocation_pct"] == 50.0
    r_restore = client.post(
        "/api/strategies/whale-flow-pro/allocation",
        json={"allocation_pct": 25.0, "confirm_running": True},
    )
    assert r_restore.status_code == 200

    # Pause whale-flow-pro (futures-pro-v4 stays running at 50%; other paused sum to 20%)
    assert client.post("/api/strategies/whale-flow-pro/toggle").status_code == 200
    r_rebal = client.post(
        "/api/strategies/whale-flow-pro/allocation", json={"allocation_pct": 50.0}
    )
    assert r_rebal.status_code == 200
    body_r = r_rebal.json()
    assert body_r["allocation_pct"] == 50.0
    assert abs(body_r["allocated_capital"] - round(avail * 0.50, 2)) < 0.02

    # Verify other paused strategies auto-reclaimed to 0% while running futures-pro-v4 stayed 50%
    snap = client.get("/api/snapshot").json()
    by_id = {s["id"]: s for s in snap["strategies"]}
    assert by_id["futures-pro-v4"]["allocation_pct"] == 50.0
    other_paused_sum = sum(
        s["allocation_pct"]
        for s in snap["strategies"]
        if s["id"] != "whale-flow-pro" and s["status"] == "paused"
    )
    assert other_paused_sum == 0.0
    assert sum(s["allocation_pct"] for s in snap["strategies"]) <= 100.0

    # Pushing past 100% - running(50%) clamps cleanly to 50.0%
    r_clamp = client.post(
        "/api/strategies/whale-flow-pro/allocation", json={"allocation_pct": 80.0}
    )
    assert r_clamp.status_code == 200
    assert r_clamp.json()["allocation_pct"] == 50.0

    # Reduce whale-flow-pro to 10%, then allocate explicit USDT amount to paused breakout-sol
    client.post("/api/strategies/whale-flow-pro/allocation", json={"allocation_pct": 10.0})
    r2 = client.post("/api/strategies/breakout-sol/allocation", json={"allocated_capital": 1000.0})
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["allocated_capital"] == 1000.0
    assert body2["allocation_pct"] > 0.0


def test_compute_tech_indicators_detects_bull_and_bear_states() -> None:
    uptrend = [100.0 + i * 1.2 for i in range(40)]
    ind_up = compute_tech_indicators(uptrend)
    assert ind_up.signal_tone == "bull"
    assert ind_up.ema_fast > ind_up.ema_slow

    downtrend = [200.0 - i * 1.2 for i in range(40)]
    ind_dn = compute_tech_indicators(downtrend)
    assert ind_dn.signal_tone == "bear"
    assert ind_dn.ema_fast < ind_dn.ema_slow


def test_futures_pro_live_engine_rebalances_and_closes_multi_coin_legs() -> None:
    state = _demo_state()
    prices = {sym: 100.0 for sym in DEFAULT_SYMBOLS}
    chgs = {sym: 0.5 for sym in DEFAULT_SYMBOLS}

    # Enable only futures-pro-v4 for this multi-coin test
    for s in state._engine.strategies:
        s.status = "running" if s.id == "futures-pro-v4" else "paused"

    targets = {"BTC/USDT": -0.40, "ARB/USDT": 0.35}
    state._engine.on_market_tick(prices, chgs, futures_pro_targets=targets)

    pro = next(s for s in state._engine.strategies if s.id == "futures-pro-v4")
    assert set(pro.pro_legs.keys()) == {"BTC/USDT", "ARB/USDT"}
    assert pro.trades_count == 2
    assert len(state._engine.logs) == 2

    # Move BTC down -5% (profitable short) and ARB up +10% (profitable long)
    moved = dict(prices)
    moved["BTC/USDT"] = 95.0
    moved["ARB/USDT"] = 110.0
    state._engine.on_market_tick(moved, chgs, futures_pro_targets=targets)
    assert pro.unrealized_pnl > 0.0

    # Verify overlay into balances table
    overlaid = state._overlay_strategy_positions([], moved)
    coins = {b.asset: b for b in overlaid}
    assert coins["BTC"].strategy_pos < 0.0
    assert coins["ARB"].strategy_pos > 0.0
    assert coins["BTC"].unrealized_pnl > 0.0
    assert coins["ARB"].unrealized_pnl > 0.0

    # Toggling futures-pro-v4 off cleanly closes all legs
    updated = state._engine.toggle_strategy("futures-pro-v4", moved)
    assert updated is not None
    assert updated.status == "paused"
    assert len(updated.pro_legs) == 0
    assert updated.realized_pnl > 0.0


def test_fusion_pro_live_engine_executes_target_weights() -> None:
    state = _demo_state()
    prices = {sym: 100.0 for sym in DEFAULT_SYMBOLS}
    chgs = {sym: 0.0 for sym in DEFAULT_SYMBOLS}
    for s in state._engine.strategies:
        if s.id == "fusion-pro":
            s.status = "running"
            s.allocated_capital = 5000.0
        else:
            s.status = "paused"

    state._engine.on_market_tick(
        prices, chgs, fusion_targets={"BTC/USDT": 0.4, "ARB/USDT": -0.3}
    )
    fusion = next(s for s in state._engine.strategies if s.id == "fusion-pro")
    assert set(fusion.pro_legs.keys()) == {"BTC/USDT", "ARB/USDT"}
    assert fusion.trades_count == 2


def test_runtime_state_persists_and_recovers_across_restart(tmp_path: Path) -> None:
    db_file = tmp_path / "state.db"
    db_url = f"sqlite:///{db_file}"
    s1 = DashboardState(
        seed=1,
        enable_public_market_fetch=False,
        database_url=db_url,
        auto_load_saved=False,
        enable_background_worker=False,
    )
    client1 = TestClient(create_app(s1))
    # Enable grid-eth & futures-pro-v4, and update leader-rotation allocation
    assert client1.post("/api/strategies/grid-eth/toggle").status_code == 200
    assert client1.post("/api/strategies/futures-pro-v4/toggle").status_code == 200
    assert client1.post(
        "/api/strategies/leader-rotation/allocation", json={"allocation_pct": 15.0}
    ).status_code == 200

    prices = {sym: 100.0 for sym in DEFAULT_SYMBOLS}
    chgs = {sym: 0.5 for sym in DEFAULT_SYMBOLS}
    s1._engine.on_market_tick(prices, chgs, futures_pro_targets={"BTC/USDT": 0.4})
    s1._save_runtime_state()
    assert db_file.exists()

    # Simulate backend restart with a brand-new DashboardState loading from the same DB
    s2 = DashboardState(
        seed=1,
        enable_public_market_fetch=False,
        database_url=db_url,
        auto_load_saved=True,
        enable_background_worker=False,
    )
    assert s2._runtime_restored is True
    by_id = {st.id: st for st in s2._engine.strategies}
    assert by_id["grid-eth"].status == "running"
    assert by_id["leader-rotation"].allocation_pct == 15.0
    assert "BTC/USDT" in by_id["futures-pro-v4"].pro_legs
    assert len(s2._engine.logs) >= 1


def test_live_mode_recovers_open_orders_and_supports_cancel() -> None:
    class _FakeOrderExchange:
        def __init__(self) -> None:
            self.orders = [
                {
                    "id": "ord-101",
                    "symbol": "BTC/USDT:USDT",
                    "side": "buy",
                    "type": "limit",
                    "price": 58000.0,
                    "amount": 0.05,
                    "filled": 0.0,
                    "remaining": 0.05,
                    "status": "open",
                    "timestamp": 1_700_000_000_000,
                }
            ]

        def fetch_tickers(self, symbols: list[str]) -> dict[str, dict[str, float]]:
            return {
                sym: {"last": 60000.0, "percentage": 1.0, "high": 61000.0, "low": 59000.0}
                for sym in symbols
            }

        def fetch_balance(self) -> dict[str, dict[str, float]]:
            return {"total": {"USDT": 10000.0}, "free": {"USDT": 9000.0}, "used": {"USDT": 1000.0}}

        def fetch_positions(self) -> list[dict[str, object]]:
            return []

        def fetch_my_trades(self, symbol: str, limit: int = 25) -> list[dict[str, object]]:
            return []

        def fetch_open_orders(self, symbol: str | None = None) -> list[dict[str, object]]:
            return list(self.orders)

        def cancel_order(self, order_id: str, symbol: str) -> dict[str, object]:
            self.orders = [o for o in self.orders if o["id"] != order_id]
            return {"id": order_id, "status": "canceled"}

    state = _demo_state()
    state._mode = "live"
    state._exchange_id = "okx"
    state._market_type = "future"
    state._sandbox = True
    state._exchange = _FakeOrderExchange()  # type: ignore[assignment]
    state._engine.set_all_strategies(False, {})

    snap = state.get_snapshot()
    assert len(snap.open_orders) == 1
    assert snap.open_orders[0].order_id == "ord-101"
    assert snap.open_orders[0].symbol == "BTC/USDT"

    client = TestClient(create_app(state))
    r_cancel = client.post("/api/orders/ord-101/cancel?symbol=BTC/USDT")
    assert r_cancel.status_code == 200
    assert len(state._live_open_orders) == 0

    # 实盘（非沙箱）也允许手动撤单
    state._exchange = _FakeOrderExchange()  # type: ignore[assignment]
    state._sandbox = False
    state.get_snapshot()
    r_live_cancel = client.post("/api/orders/ord-101/cancel?symbol=BTC/USDT")
    assert r_live_cancel.status_code == 200
    assert len(state._exchange.orders) == 0  # type: ignore[attr-defined]


def test_whale_flow_strategy_follows_smart_money_and_filters_noise() -> None:
    state = _demo_state()
    state._engine.market_type = "future"
    state._engine.leverage = 3
    prices = {sym: 100.0 for sym in DEFAULT_SYMBOLS}
    chgs = {sym: 1.0 for sym in DEFAULT_SYMBOLS}
    # Enable only whale-flow-pro with explicit allocation (defaults to 0% monitor-only)
    state._engine.set_allocation(
        "whale-flow-pro", state.current_available_capital(), allocation_pct=25.0
    )
    state._engine.toggle_strategy("whale-flow-pro", prices)

    # Seed an uptrend on SOL/USDT so EMA7 > EMA25 trend filter is aligned bullishly
    for i in range(15):
        p_tick = dict(prices)
        p_tick["SOL/USDT"] = 100.0 + i * 0.2
        state._engine.on_market_tick(p_tick, chgs)
    prices["SOL/USDT"] = 103.0

    # 1. Low-confidence signal (65/100, weak OI & volume) -> stays flat ("不准就不行动")
    low_conf = {
        "SOL/USDT": WhaleSignal(
            symbol="SOL/USDT",
            obi=0.15,
            taker_buy_ratio=0.54,
            whale_net_usd=180_000.0,
            label="🐟 观望(65分)",
            tone="bull",
            detail="low confidence",
            streak=2,
            confidence=65,
            oi_chg_pct=0.02,
            vol_ratio=1.1,
            ret_15m_pct=0.05,
        )
    }
    state._engine.on_market_tick(prices, chgs, whale_signals=low_conf)
    whale_strat = next(s for s in state._engine.strategies if s.id == "whale-flow-pro")
    assert whale_strat.pos_side == 0

    # 2. Single-scan high-confidence spike (streak=1 < 2) -> waits for confirmation
    single_spike = {
        "SOL/USDT": WhaleSignal(
            symbol="SOL/USDT",
            obi=0.32,
            taker_buy_ratio=0.64,
            whale_net_usd=650_000.0,
            label="👀 疑似主力(90分·观望)",
            tone="bull",
            detail="single scan",
            streak=1,
            confidence=90,
            oi_chg_pct=0.25,
            vol_ratio=2.2,
            ret_15m_pct=0.45,
        )
    }
    state._engine.on_market_tick(prices, chgs, whale_signals=single_spike)
    assert whale_strat.pos_side == 0

    # 3. Confirmed 5-pillar institutional accumulation -> enters LONG at 1x with 2.5bp slippage
    accum = {
        "SOL/USDT": WhaleSignal(
            symbol="SOL/USDT",
            obi=0.35,
            taker_buy_ratio=0.66,
            whale_net_usd=650_000.0,
            label="🐳 主力确认吸筹(92分)",
            tone="bull",
            detail="confirmed 5-pillar bull",
            streak=2,
            confidence=92,
            oi_chg_pct=0.25,
            vol_ratio=2.2,
            ret_15m_pct=0.45,
            top_ls_delta=0.02,
        )
    }
    state._engine.on_market_tick(prices, chgs, whale_signals=accum)
    assert whale_strat.pos_side == 1
    assert whale_strat.pos_symbol == "SOL/USDT"
    last_log = state._engine.logs[0]
    assert last_log.slippage_bps >= 2.5
    assert abs(last_log.notional_usdt - whale_strat.allocated_capital * 0.95) < 5.0

    # 4. Immediate reverse signal right after entry -> blocked by 900s minimum hold time
    flip = {
        "SOL/USDT": WhaleSignal(
            symbol="SOL/USDT",
            obi=-0.30,
            taker_buy_ratio=0.35,
            whale_net_usd=-600_000.0,
            label="🩸 主力确认砸盘(90分)",
            tone="bear",
            detail="flip",
            streak=2,
            confidence=90,
            oi_chg_pct=0.20,
            vol_ratio=2.0,
            ret_15m_pct=-0.40,
        )
    }
    state._engine.on_market_tick(prices, chgs, whale_signals=flip)
    assert whale_strat.pos_side == 1

    # 5. Hard stop-loss (-1.2%) still exits immediately to protect capital
    stop_prices = dict(prices)
    stop_prices["SOL/USDT"] = whale_strat.entry_price * 0.987
    state._engine.on_market_tick(stop_prices, chgs, whale_signals=flip)
    assert whale_strat.pos_side == 0


def test_futures_pro_allows_small_initial_entry_weights_with_rebalance_hysteresis() -> None:
    state = _demo_state()
    prices = {sym: 100.0 for sym in DEFAULT_SYMBOLS}
    chgs = {sym: 0.0 for sym in DEFAULT_SYMBOLS}
    for s in state._engine.strategies:
        s.status = "running" if s.id == "futures-pro-v4" else "paused"

    # Initial -0.07x weight (>= 0.05 threshold, < 0.06 hysteresis) must still enter with Maker log
    state._engine.on_market_tick(prices, chgs, futures_pro_targets={"BTC/USDT": -0.07})
    pro = next(s for s in state._engine.strategies if s.id == "futures-pro-v4")
    assert "BTC/USDT" in pro.pro_legs
    assert pro.trades_count == 1
    first_log = state._engine.logs[0]
    assert first_log.order_type == "LIMIT (Post-Only)"
    assert first_log.fee_rate_pct == 0.028
    assert 1.2 <= first_log.slippage_bps <= 2.4

    # Minor delta (-0.07x -> -0.10x = 3% < 6% hysteresis) stays suppressed
    pro.last_trade_mono = 0.0
    state._engine.on_market_tick(prices, chgs, futures_pro_targets={"BTC/USDT": -0.10})
    assert pro.trades_count == 1


def test_sync_capital_pool_resyncs_flat_running_but_freezes_active_positions() -> None:
    state = _demo_state()
    prices = {sym: 100.0 for sym in DEFAULT_SYMBOLS}
    chgs = {sym: 0.0 for sym in DEFAULT_SYMBOLS}
    # Start futures-pro-v4 running with no position first (others remain paused)
    state._engine.toggle_strategy("futures-pro-v4", prices)
    state._engine.sync_capital_pool(4000.0)

    pro = next(s for s in state._engine.strategies if s.id == "futures-pro-v4")
    expected_cap = round(4000.0 * (pro.allocation_pct / 100.0), 2)
    assert pro.allocated_capital == expected_cap

    # Open a leg on futures-pro-v4 -> capital is now frozen against available balance changes
    state._engine.on_market_tick(prices, chgs, futures_pro_targets={"BTC/USDT": 0.40})
    assert bool(pro.pro_legs)
    state._engine.sync_capital_pool(2000.0)
    assert pro.allocated_capital == expected_cap


def test_close_all_and_reset_closes_sandbox_positions_and_zeros_metrics() -> None:
    class _FakeResetExchange:
        def __init__(self) -> None:
            self.closed_calls: list[tuple[str, str, str, float, dict[str, object] | None]] = []
            self.positions_open = True

        def fetch_tickers(self, symbols: list[str]) -> dict[str, dict[str, float]]:
            return {
                sym: {"last": 60000.0, "percentage": 0.0, "high": 61000.0, "low": 59000.0}
                for sym in symbols
            }

        def fetch_balance(self) -> dict[str, dict[str, float]]:
            return {"total": {"USDT": 10000.0}, "free": {"USDT": 9500.0}, "used": {"USDT": 500.0}}

        def fetch_open_orders(self, symbol: str | None = None) -> list[dict[str, object]]:
            return []

        def fetch_positions(self) -> list[dict[str, object]]:
            if not self.positions_open:
                return []
            return [
                {
                    "symbol": "BTC/USDT:USDT",
                    "side": "short",
                    "contracts": 0.25,
                    "entryPrice": 60000.0,
                    "markPrice": 60100.0,
                    "liquidationPrice": 80000.0,
                    "leverage": 3,
                    "unrealizedPnl": -25.0,
                    "initialMargin": 500.0,
                }
            ]

        def create_order(
            self,
            symbol: str,
            order_type: str,
            side: str,
            amount: float,
            price: float | None = None,
            params: dict[str, object] | None = None,
        ) -> dict[str, object]:
            self.closed_calls.append((symbol, order_type, side, amount, params))
            self.positions_open = False
            return {"id": "close-1", "status": "closed"}

        def fetch_my_trades(self, symbol: str, limit: int = 25) -> list[dict[str, object]]:
            if symbol != "BTC/USDT":
                return []
            return [
                {
                    "timestamp": 1_700_000_000_000,
                    "side": "sell",
                    "price": 60000.0,
                    "amount": 0.25,
                    "cost": 15000.0,
                    "fee": {"cost": 7.5},
                    "type": "market",
                }
            ]

    state = _demo_state()
    ex = _FakeResetExchange()
    state._mode = "live"
    state._market_type = "future"
    state._sandbox = True
    state._exchange = ex  # type: ignore[assignment]

    # Seed non-zero pre-reset losses and fees
    pro = next(s for s in state._engine.strategies if s.id == "futures-pro-v4")
    pro.realized_pnl = -42.0
    pro.fees_paid = 15.0
    pro.trades_count = 6

    client = TestClient(create_app(state))
    resp = client.post("/api/reset")
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert body["closed_positions"] == ["BTC/USDT"]
    assert len(ex.closed_calls) == 1
    assert ex.closed_calls[0][2] == "buy"
    assert ex.closed_calls[0][4] == {"reduceOnly": True}

    # Verify metrics & logs are zeroed and pre-reset exchange trades are filtered out
    state._last_trades_fetch_ts = 0.0
    snap = client.get("/api/snapshot").json()
    assert snap["pnl"]["strategy_pnl"] == 0.0
    assert snap["pnl"]["total_fees"] == 0.0
    assert snap["logs"] == []
    assert snap["positions"] == []


def test_health_and_optional_dashboard_basic_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    client = TestClient(create_app(_demo_state()))
    assert client.get("/health").json() == {"status": "ok"}

    monkeypatch.setenv("DASHBOARD_USER", "admin")
    monkeypatch.setenv("DASHBOARD_PASSWORD", "secret123")

    # /health stays exempt; the dashboard VIEW (GET) is public, mutations are gated.
    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200
    assert client.get("/api/snapshot").status_code == 200

    # A state-changing POST (settings/mutation) requires the password.
    assert client.post("/api/strategies/all/stop").status_code == 401
    bad_tok = base64.b64encode(b"admin:wrong").decode("ascii")
    assert (
        client.post(
            "/api/strategies/all/stop", headers={"Authorization": f"Basic {bad_tok}"}
        ).status_code
        == 401
    )

    good_tok = base64.b64encode(b"admin:secret123").decode("ascii")
    assert (
        client.post(
            "/api/strategies/all/stop", headers={"Authorization": f"Basic {good_tok}"}
        ).status_code
        == 200
    )
    # Sensitive settings GET (database config) is also password-gated.
    assert client.get("/api/settings/database").status_code == 401
    assert (
        client.get(
            "/api/settings/database", headers={"Authorization": f"Basic {good_tok}"}
        ).status_code
        == 200
    )


def test_background_worker_runs_7x24_via_lifespan_without_snapshot_polls() -> None:
    state = DashboardState(
        seed=1,
        enable_public_market_fetch=False,
        database_url="sqlite://",
        auto_load_saved=False,
        enable_background_worker=True,
        worker_interval_sec=0.05,
    )
    with TestClient(create_app(state)) as client:
        time.sleep(0.25)
        assert state.is_background_worker_running() is True
        assert state._worker_ticks >= 2
        assert len(state._engine._ticks["BTC/USDT"]) >= 2

        snap = client.get("/api/snapshot").json()
        assert snap["connection"]["worker_running"] is True
        assert snap["connection"]["worker_ticks"] >= 2

    assert state.is_background_worker_running() is False


def test_stop_background_loop_survives_ws_teardown_error() -> None:
    state = DashboardState(
        seed=1,
        enable_public_market_fetch=False,
        database_url="sqlite://",
        auto_load_saved=False,
        enable_background_worker=True,
        worker_interval_sec=0.05,
    )
    state.start_background_loop()
    assert state.is_background_worker_running() is True

    class _BoomFeed:
        def stop(self) -> None:
            raise RuntimeError("ws teardown failed")

    state._ws_feed = _BoomFeed()  # type: ignore[assignment]
    # Graceful shutdown must not raise and must still stop the worker + flush state.
    state.stop_background_loop()
    assert state.is_background_worker_running() is False


def test_maker_post_only_order_fills_and_falls_back_to_market_on_timeout() -> None:
    class _MakerExchange:
        def __init__(self, *, reject_gtx: bool = False, keep_open: bool = False) -> None:
            self.reject_gtx = reject_gtx
            self.keep_open = keep_open
            self.calls: list[tuple[str, str, str, float, float | None, object]] = []
            self.canceled: list[tuple[str, str]] = []
            self.leverage_calls: list[tuple[int, str]] = []

        def set_leverage(self, lev: int, sym: str) -> None:
            self.leverage_calls.append((lev, sym))

        def fetch_order_book(self, sym: str, limit: int = 5) -> dict[str, list[list[float]]]:
            return {"bids": [[59995.0, 2.0]], "asks": [[60005.0, 2.0]]}

        def price_to_precision(self, sym: str, price: float) -> str:
            return f"{price:.2f}"

        def create_order(
            self,
            sym: str,
            order_type: str,
            side: str,
            amount: float,
            price: float | None = None,
            params: dict[str, object] | None = None,
        ) -> dict[str, object]:
            self.calls.append((sym, order_type, side, amount, price, params))
            if order_type == "limit" and self.reject_gtx:
                raise RuntimeError("Post Only order rejected")
            if order_type == "limit":
                return {
                    "id": "lim-1",
                    "status": "open" if self.keep_open else "closed",
                    "remaining": amount if self.keep_open else 0.0,
                }
            return {"id": "mkt-1", "status": "closed", "remaining": 0.0}

        def fetch_order(self, order_id: str, sym: str) -> dict[str, object]:
            if self.keep_open:
                return {"id": order_id, "status": "open", "remaining": 0.1}
            return {"id": order_id, "status": "closed", "remaining": 0.0}

        def cancel_order(self, order_id: str, sym: str) -> dict[str, object]:
            self.canceled.append((order_id, sym))
            return {"id": order_id, "status": "canceled"}

    # 1. Maker Post-Only fills cleanly at best bid without fallback
    ex_fill = _MakerExchange(reject_gtx=False, keep_open=False)
    st1 = LiveStrategyEngine._dispatch_testnet_order(
        ex_fill,  # type: ignore[arg-type]
        True,
        "BTC/USDT",
        "BUY",
        1.0,
        market_type="future",
        leverage=3,
        order_style="maker_post_only",
        ref_price=60000.0,
        maker_timeout_sec=0.01,
        maker_poll_sec=0.005,
        sync_exec=True,
    )
    assert st1 == "FILLED"
    assert len(ex_fill.calls) == 1
    assert ex_fill.calls[0][1] == "limit"
    assert ex_fill.calls[0][4] == 59995.0
    assert ex_fill.calls[0][5] == {"timeInForce": "GTX"}
    assert ex_fill.canceled == []

    # 2. Maker Post-Only times out -> cancels limit order and falls back to market
    ex_timeout = _MakerExchange(reject_gtx=False, keep_open=True)
    LiveStrategyEngine._dispatch_testnet_order(
        ex_timeout,  # type: ignore[arg-type]
        True,
        "BTC/USDT",
        "SELL",
        1.0,
        market_type="future",
        leverage=3,
        order_style="maker_post_only",
        ref_price=60000.0,
        maker_timeout_sec=0.015,
        maker_poll_sec=0.005,
        sync_exec=True,
    )
    assert len(ex_timeout.calls) == 2
    assert ex_timeout.calls[0][1] == "limit"
    assert ex_timeout.calls[0][4] == 60005.0
    assert ex_timeout.canceled == [("lim-1", "BTC/USDT:USDT")]
    assert ex_timeout.calls[1][1] == "market"

    # 3. Post-Only immediately rejected -> falls back straight to market order
    ex_rej = _MakerExchange(reject_gtx=True)
    LiveStrategyEngine._dispatch_testnet_order(
        ex_rej,  # type: ignore[arg-type]
        True,
        "BTC/USDT",
        "BUY",
        1.0,
        market_type="future",
        leverage=3,
        order_style="maker_post_only",
        ref_price=60000.0,
        maker_timeout_sec=0.01,
        maker_poll_sec=0.005,
        sync_exec=True,
    )
    assert len(ex_rej.calls) == 2
    assert ex_rej.calls[0][1] == "limit"
    assert ex_rej.calls[1][1] == "market"


def test_ws_feed_ingests_binance_ticker_and_drives_public_markets() -> None:
    feed = BinanceWebSocketFeed(DEFAULT_SYMBOLS[:6])
    with feed._lock:
        feed._connected = True
    for i, sym in enumerate(DEFAULT_SYMBOLS[:5]):
        ok = feed.ingest_message(
            {
                "stream": f"{sym.replace('/', '').lower()}@ticker",
                "data": {
                    "s": sym.replace("/", ""),
                    "c": str(100.0 + i * 10.0),
                    "P": str(2.5 + i * 0.2),
                    "h": "160.0",
                    "l": "90.0",
                    "q": "150000000",
                },
            }
        )
        assert ok is True
    assert feed.is_fresh() is True

    state = _demo_state()
    state._enable_public_market_fetch = True
    state._ws_feed = feed
    # Prevent actual background REST calls if loop triggers refreshers
    state._history_seeded = True
    state._funding_fetching = True
    state._futures_pro_fetching = True
    state._whale_fetching = True

    markets = state._fetch_public_markets()
    assert markets is not None
    assert len(markets) == 5
    assert state._market_source == "BINANCE WebSocket 实时推送"
    assert state._prices["BTC/USDT"] == 100.0


def test_exchange_hard_stop_placed_on_entry_and_canceled_on_close() -> None:
    class _HardStopExchange:
        def __init__(self) -> None:
            self.created: list[tuple[str, str, str, float, float | None, object]] = []
            self.canceled: list[tuple[str, str]] = []
            self.open_orders: list[dict[str, object]] = []

        def set_leverage(self, lev: int, sym: str) -> None:
            pass

        def fetch_order_book(self, sym: str, limit: int = 5) -> dict[str, list[list[float]]]:
            return {"bids": [[60000.0, 2.0]], "asks": [[60005.0, 2.0]]}

        def price_to_precision(self, sym: str, price: float) -> str:
            return f"{price:.2f}"

        def fetch_open_orders(self, sym: str | None = None) -> list[dict[str, object]]:
            return list(self.open_orders)

        def cancel_order(self, order_id: str, sym: str) -> dict[str, object]:
            self.canceled.append((order_id, sym))
            self.open_orders = [o for o in self.open_orders if o.get("id") != order_id]
            return {"id": order_id, "status": "canceled"}

        def create_order(
            self,
            sym: str,
            order_type: str,
            side: str,
            amount: float,
            price: float | None = None,
            params: dict[str, object] | None = None,
        ) -> dict[str, object]:
            self.created.append((sym, order_type, side, amount, price, params))
            if order_type == "STOP_MARKET":
                self.open_orders.append({"id": "sl-99", "type": "STOP_MARKET", "symbol": sym})
                return {"id": "sl-99", "status": "open"}
            return {"id": "ent-1", "status": "closed", "remaining": 0.0}

    ex = _HardStopExchange()
    LiveStrategyEngine._dispatch_testnet_order(
        ex,  # type: ignore[arg-type]
        True,
        "BTC/USDT",
        "BUY",
        1.0,
        market_type="future",
        leverage=3,
        order_style="maker_post_only",
        ref_price=60000.0,
        stop_loss_pct=0.05,
        maker_timeout_sec=0.01,
        maker_poll_sec=0.005,
        sync_exec=True,
    )
    assert len(ex.created) == 2
    assert ex.created[1][1] == "STOP_MARKET"
    assert ex.created[1][2] == "sell"
    sl_params = ex.created[1][5]
    assert isinstance(sl_params, dict)
    assert sl_params["reduceOnly"] is True
    assert sl_params["stopPrice"] == 57000.0

    LiveStrategyEngine._dispatch_testnet_order(
        ex,  # type: ignore[arg-type]
        True,
        "BTC/USDT",
        "SELL",
        1.0,
        market_type="future",
        leverage=3,
        order_style="market",
        cancel_stop_orders=True,
        sync_exec=True,
    )
    assert ex.canceled == [("sl-99", "BTC/USDT:USDT")]


def test_position_reconciler_detects_drift_and_auto_heals_missing_legs() -> None:
    prices = {sym: 100.0 for sym in DEFAULT_SYMBOLS}
    engine = LiveStrategyEngine(DEFAULT_SYMBOLS)
    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    pro.status = "running"
    pro.pro_legs["BTC/USDT"] = (5.0, 100.0)   # scaled 0.1 -> expected 0.5
    pro.pro_legs["SOL/USDT"] = (10.0, 100.0)  # scaled 0.1 -> expected 1.0
    pro.last_trade_mono = 0.0  # > 45s old so confirmed missing triggers sync

    rec = PositionReconciler()
    actual = [
        PositionItem(
            symbol="BTC/USDT",
            side="LONG",
            contracts=0.1,
            entry_price=100.0,
            mark_price=100.0,
            liquidation_price=0.0,
            leverage=3,
            unrealized_pnl=0.0,
            margin_usdt=3.0,
        ),
        PositionItem(
            symbol="ETH/USDT",
            side="SHORT",
            contracts=0.5,
            entry_price=100.0,
            mark_price=100.0,
            liquidation_price=0.0,
            leverage=3,
            unrealized_pnl=0.0,
            margin_usdt=16.0,
        ),
    ]
    # Cycle 1: detects all 3 drift classes; 0 confirmed missing until cycle 2
    r1 = rec.reconcile(engine.strategies, actual, prices, order_scale=0.1)
    drift_types = {d.symbol: d.drift_type for d in r1.drifts}
    assert drift_types["BTC/USDT"] == "QTY_OR_SIDE_DRIFT"
    assert drift_types["ETH/USDT"] == "ORPHAN_EXCHANGE"
    assert drift_types["SOL/USDT"] == "MISSING_ON_EXCHANGE"
    assert r1.confirmed_missing_symbols == []

    # Cycle 2: SOL still missing -> confirmed for safe auto-sync
    r2 = rec.reconcile(engine.strategies, actual, prices, order_scale=0.1)
    assert r2.confirmed_missing_symbols == ["SOL/USDT"]
    actions = engine.sync_missing_exchange_positions(r2.confirmed_missing_symbols, prices)
    assert len(actions) == 1
    assert "SOL/USDT" not in pro.pro_legs

    # Test API POST /api/reconcile?repair=true: repairs on Sandbox, strictly read-only on Mainnet
    class _ReconcileExchange:
        def __init__(self) -> None:
            self.repaired_orders: list[tuple[str, str, str, float]] = []

        def fetch_positions(self) -> list[dict[str, object]]:
            return [
                {
                    "symbol": "BTC/USDT:USDT",
                    "side": "long",
                    "contracts": 0.1,
                    "entryPrice": 100.0,
                    "markPrice": 100.0,
                    "liquidationPrice": 0.0,
                    "leverage": 3,
                    "unrealizedPnl": 0.0,
                    "initialMargin": 3.0,
                }
            ]

        def fetch_open_orders(self, sym: str | None = None) -> list[dict[str, object]]:
            return []

        def create_order(
            self,
            sym: str,
            order_type: str,
            side: str,
            amount: float,
            price: float | None = None,
            params: dict[str, object] | None = None,
        ) -> dict[str, object]:
            self.repaired_orders.append((sym, order_type, side, amount))
            return {"id": "rep-1", "status": "closed"}

    state = _demo_state()
    ex = _ReconcileExchange()
    state._mode = "live"
    state._market_type = "future"
    state._exchange = ex  # type: ignore[assignment]
    state._prices = dict(prices)
    pro_st = next(s for s in state._engine.strategies if s.id == "futures-pro-v4")
    pro_st.status = "running"
    pro_st.pro_legs["BTC/USDT"] = (5.0, 100.0)
    pro_st.last_trade_mono = 0.0

    # Disabled API auto-order flag stays read-only even with repair=True
    state._sandbox = False
    state._engine.testnet_order_enabled = False
    client = TestClient(create_app(state))
    rep_off = client.post("/api/reconcile?repair=true").json()
    assert rep_off["status"] == "DRIFT"
    assert ex.repaired_orders == []

    # Real live account (sandbox=False) repairs drift when API auto-order is enabled
    state._engine.testnet_order_enabled = True
    rep_main = client.post("/api/reconcile?repair=true").json()
    assert rep_main["status"] == "REPAIRED"
    assert ex.repaired_orders == [("BTC/USDT:USDT", "market", "buy", 4.9)]

    # Sandbox (sandbox=True) also repairs drift cleanly
    ex.repaired_orders.clear()
    state._sandbox = True
    rep_sbx = client.post("/api/reconcile?repair=true").json()
    assert rep_sbx["status"] == "REPAIRED"
    assert ex.repaired_orders == [("BTC/USDT:USDT", "market", "buy", 4.9)]


def test_cross_coin_funding_carry_enters_settles_rotates_and_exits() -> None:
    prices = {sym: 100.0 for sym in DEFAULT_SYMBOLS}
    chgs = {sym: 0.0 for sym in DEFAULT_SYMBOLS}
    engine = LiveStrategyEngine(DEFAULT_SYMBOLS)
    carry = next(s for s in engine.strategies if s.id == "funding-btc")
    engine.toggle_strategy("funding-btc", prices)
    assert carry.status == "running"

    # 1. Enter highest positive-funding coin (SUI at +0.035%/8h)
    rates = {sym: 0.005 for sym in DEFAULT_SYMBOLS}
    rates["SUI/USDT"] = 0.035
    engine.on_market_tick(prices, chgs, funding_rates_pct=rates, funding_bucket=100)
    assert carry.pos_symbol == "SUI/USDT"
    assert carry.pos_side == -1
    assert engine.logs[0].order_type == "LIMIT (Maker-Carry)"

    # Spot+Perp hedge keeps unrealized_pnl == 0.0 even on +/-10% spot swings
    swung = dict(prices)
    swung["SUI/USDT"] = 112.0
    engine.on_market_tick(swung, chgs, funding_rates_pct=rates, funding_bucket=100)
    assert carry.unrealized_pnl == 0.0

    # 2. Advance 8h settlement bucket -> collects funding income
    engine.on_market_tick(prices, chgs, funding_rates_pct=rates, funding_bucket=101)
    assert carry.funding_income_total > 0.0
    expected_carry = (carry.pos_qty * 100.0) * (0.035 / 100.0)
    assert abs(carry.funding_income_total - expected_carry) < 1e-6

    # 3. Spread >= +0.015%/8h on DOGE (+0.060%) -> clean rotation after settlement bucket
    rates["DOGE/USDT"] = 0.060
    engine.on_market_tick(prices, chgs, funding_rates_pct=rates, funding_bucket=102)
    assert carry.pos_symbol == "DOGE/USDT"

    # 4. Funding turns negative -> exits carry cleanly to flat
    rates["DOGE/USDT"] = -0.002
    rates["SUI/USDT"] = 0.001
    engine.on_market_tick(prices, chgs, funding_rates_pct=rates, funding_bucket=103)
    assert carry.pos_side == 0
    assert carry.pos_symbol is None


def test_funding_carry_opens_both_spot_and_perp_legs_delta_neutral() -> None:
    prices = {sym: 100.0 for sym in DEFAULT_SYMBOLS}
    chgs = {sym: 0.0 for sym in DEFAULT_SYMBOLS}
    engine = LiveStrategyEngine(DEFAULT_SYMBOLS)
    carry = next(s for s in engine.strategies if s.id == "funding-btc")
    engine.toggle_strategy("funding-btc", prices)

    rates = {sym: 0.005 for sym in DEFAULT_SYMBOLS}
    rates["SUI/USDT"] = 0.035
    engine.on_market_tick(prices, chgs, funding_rates_pct=rates, funding_bucket=100)

    assert carry.pos_symbol == "SUI/USDT"
    assert carry.pos_side == -1
    assert carry.carry_spot_leg is True

    # Entry places a spot BUY hedge and a perp SELL (perp recorded last -> logs[0]).
    assert {r.side for r in engine.logs} >= {"BUY", "SELL"}
    assert engine.logs[0].order_type == "LIMIT (Maker-Carry)"
    assert any(r.order_type == "LIMIT (Maker-Carry-Spot)" for r in engine.logs)

    # Toggling off closes both legs and clears the spot-hedge flag.
    engine.toggle_strategy("funding-btc", prices)
    assert carry.pos_side == 0
    assert carry.carry_spot_leg is False


def test_grid_inventory_cap_and_stop_loss_protect_capital() -> None:
    engine = LiveStrategyEngine(DEFAULT_SYMBOLS)
    g = next(s for s in engine.strategies if s.id == "grid-eth")

    # Inventory cap: a BUY that would push cost basis past 3x allocated capital is blocked.
    g.allocated_capital = 1000.0
    g.entry_price = 100.0
    g.pos_qty = 29.5  # cost basis 2950; one more 100-usd slice -> 3050 > 3000 cap
    g.pos_side = 1
    g.pos_symbol = "ETH/USDT"
    before = g.pos_qty
    engine._grid_step_trade_locked(g, "ETH/USDT", "BUY", 100.0, None, False)
    assert g.pos_qty == before  # unchanged (inventory cap hit)

    # Stop-loss: a collapse below anchor - 5% closes the whole grid.
    g.grid_anchor = 100.0
    g.status = "running"
    engine._eval_trailing_grid(g, "ETH/USDT", {"ETH/USDT": 94.0}, None, False)
    assert g.pos_side == 0
    assert g.pos_qty == 0.0
    assert g.pos_symbol is None


def test_ws_mark_price_updates_funding_rates_and_user_data_stream_parses_events() -> None:
    feed = BinanceWebSocketFeed(DEFAULT_SYMBOLS[:6])
    with feed._lock:
        feed._connected = True
    for sym in DEFAULT_SYMBOLS[:5]:
        assert feed.ingest_message(
            {
                "stream": f"{sym.replace('/', '').lower()}@ticker",
                "data": {"s": sym.replace("/", ""), "c": "100.0", "P": "1.2", "q": "1e8"},
            }
        )
    assert feed.ingest_message(
        {
            "stream": "suiusdt@markPrice@1s",
            "data": {"e": "markPriceUpdate", "s": "BTCUSDT", "p": "61000.0", "r": "0.00035"},
        }
    )
    assert feed.get_latest_funding_rates()["BTC/USDT"] == 0.035

    state = _demo_state()
    state._enable_public_market_fetch = True
    state._ws_feed = feed
    state._history_seeded = True
    state._futures_pro_fetching = True
    state._whale_fetching = True
    markets = state._fetch_public_markets()
    assert markets is not None
    assert state._funding_rates_pct["BTC/USDT"] == 0.035
    assert markets[0].funding_rate_pct == 0.035

    acc_hits = 0
    fills: list[dict[str, object]] = []

    def _on_acc() -> None:
        nonlocal acc_hits
        acc_hits += 1

    uds = BinanceUserDataStream(
        object(),
        on_account_event=_on_acc,
        on_order_fill=lambda ev: fills.append(ev),
    )
    assert uds.ingest_event({"e": "ACCOUNT_UPDATE", "a": {}}) == "ACCOUNT_UPDATE"
    assert acc_hits == 1

    assert (
        uds.ingest_event(
            {
                "e": "ORDER_TRADE_UPDATE",
                "o": {
                    "s": "BTCUSDT",
                    "S": "BUY",
                    "i": 9988,
                    "X": "FILLED",
                    "ap": "60123.5",
                    "z": "0.25",
                    "n": "3.006",
                    "m": True,
                    "rp": "0",
                },
            }
        )
        == "ORDER_TRADE_UPDATE"
    )
    assert len(fills) == 1
    assert fills[0]["symbol"] == "BTC/USDT"
    assert fills[0]["is_maker"] is True
    assert fills[0]["avg_price"] == 60123.5


def test_frontend_websocket_snapshot_stream_and_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    client = TestClient(create_app(_demo_state()))
    with client.websocket_connect("/ws/snapshot") as ws:
        snap = ws.receive_json()
        assert snap["connection"]["mode"] == "demo"
        assert "pnl" in snap
        assert len(snap["markets"]) == len(DEFAULT_SYMBOLS)

    # The snapshot WS stays public even when DASHBOARD_PASSWORD is set (read-only
    # dashboard data; no token/basic-auth needed).
    monkeypatch.setenv("DASHBOARD_USER", "admin")
    monkeypatch.setenv("DASHBOARD_PASSWORD", "pw123")
    with client.websocket_connect("/ws/snapshot") as ws:
        snap2 = ws.receive_json()
        assert snap2["pnl"]["total_equity"] > 0


def test_account_risk_guard_trips_pauses_strategies_and_formats_webhooks() -> None:
    guard = AccountRiskGuard(RiskConfig(max_daily_loss_pct=3.0, max_total_dd_pct=10.0))
    st0, tripped0 = guard.evaluate(10_000.0, today_str="2026-11-29")
    assert st0.tripped is False and tripped0 is False

    st1, tripped1 = guard.evaluate(9_650.0, today_str="2026-11-29")
    assert tripped1 is True
    assert st1.tripped is True
    assert st1.daily_loss_pct >= 3.0

    # Test state integration: trips, pauses running strategy, blocks new entries, then resets
    state = _demo_state()
    client = TestClient(create_app(state))
    client.post(
        "/api/risk",
        json={"enabled": True, "max_daily_loss_pct": 3.0, "max_total_dd_pct": 10.0},
    )
    assert client.post("/api/strategies/breakout-sol/toggle").json()["status"] == "running"
    state._risk_guard.evaluate(10_000.0)
    state._evaluate_risk_and_record(9_500.0, total_fees=1.0)
    assert state._engine.risk_halted is True
    assert all(s.status == "paused" for s in state._engine.strategies)

    reset_res = client.post("/api/risk/reset").json()
    assert reset_res["tripped"] is False
    assert state._engine.risk_halted is False

    # Verify webhook payload schemas across platforms
    feishu = WebhookNotifier.build_payload(
        "t", "m", "ALERT", "https://open.feishu.cn/open-apis/bot/v2/hook/abc"
    )
    assert feishu["msg_type"] == "text"
    ding = WebhookNotifier.build_payload(
        "t", "m", "INFO", "https://oapi.dingtalk.com/robot/send?access_token=x"
    )
    assert ding["msgtype"] == "text"
    tg = WebhookNotifier.build_payload(
        "t", "m", "INFO", "https://api.telegram.org/bot123/sendMessage", chat_id="456"
    )
    assert tg["chat_id"] == "456"


def test_fill_driven_accounting_backfills_real_price_fee_and_maker_rate() -> None:
    prices = {sym: 100.0 for sym in DEFAULT_SYMBOLS}
    chgs = {sym: 0.0 for sym in DEFAULT_SYMBOLS}
    engine = LiveStrategyEngine(DEFAULT_SYMBOLS)
    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    pro.status = "running"

    class _FillExchange:
        def set_leverage(self, lev: int, sym: str) -> None:
            pass

        def fetch_order_book(self, sym: str, limit: int = 5) -> dict[str, list[list[float]]]:
            return {"bids": [[99.8, 10.0]], "asks": [[100.2, 10.0]]}

        def create_order(
            self,
            sym: str,
            order_type: str,
            side: str,
            amount: float,
            price: float | None = None,
            params: dict[str, object] | None = None,
        ) -> dict[str, object]:
            return {
                "id": "ord-99",
                "status": "closed",
                "average": 99.8,
                "filled": amount,
                "fee": {"cost": amount * 99.8 * 0.0002},
            }

    engine.on_market_tick(
        prices,
        chgs,
        futures_pro_targets={"BTC/USDT": 0.4},
        exchange=None,
        is_sandbox=False,
    )
    # Mark latest log as FILLED and apply exact exchange fill directly
    engine._logs[0].status = "FILLED"
    rec = engine._logs[0]
    ok = engine.apply_exchange_fill(
        ExchangeFill(
            symbol="BTC/USDT",
            side="BUY",
            avg_price=99.8,
            filled_qty=rec.qty * 0.1,
            fee_usdt=(rec.qty * 0.1 * 99.8) * 0.0002,
            is_maker=True,
            order_id="ord-99",
        )
    )
    assert ok is True
    assert engine.logs[0].price == 99.8
    assert engine.logs[0].order_type == "LIMIT (Maker-Fill)"
    assert engine.maker_fill_rate_pct == 100.0
    assert pro.pro_legs["BTC/USDT"][1] == 99.8


def test_sqlite_history_store_persists_equity_and_strategy_attribution(tmp_path: Path) -> None:
    db_file = tmp_path / "hist.db"
    state = DashboardState(
        seed=1,
        enable_public_market_fetch=False,
        database_url=f"sqlite:///{db_file}",
        auto_load_saved=False,
        enable_background_worker=False,
    )
    assert state._db is not None
    now_s = int(time.time())
    state._db.record_equity(
        "demo", 20_000.0, 0.0, 0.0, ts=now_s - 7200, min_interval_sec=0
    )
    state._db.record_equity(
        "demo", 20_450.0, 450.0, 2.5, ts=now_s - 60, min_interval_sec=0
    )
    state._db.record_trade(
        strategy_id="futures-pro-v4",
        strategy_name="FuturesPro V5",
        symbol="BTC/USDT",
        side="BUY",
        price=60000.0,
        signal_price=60000.0,
        qty=0.1,
        notional_usdt=6000.0,
        fee=1.2,
        slippage_bps=0.5,
        realized_pnl=120.0,
        order_type="LIMIT (Maker-Fill)",
        ts=now_s - 100,
    )
    state._db.record_trade(
        strategy_id="futures-pro-v4",
        strategy_name="FuturesPro V5",
        symbol="ETH/USDT",
        side="SELL",
        price=2000.0,
        signal_price=2000.0,
        qty=1.0,
        notional_usdt=2000.0,
        fee=1.0,
        slippage_bps=2.5,
        realized_pnl=-40.0,
        order_type="MARKET (Taker-Fill)",
        ts=now_s - 50,
    )

    client = TestClient(create_app(state))
    eq_hist = client.get("/api/history/equity?range=7d").json()
    assert len(eq_hist) == 2
    assert eq_hist[-1]["equity"] == 20_450.0

    attr = client.get("/api/analytics/strategies?days=30").json()
    assert len(attr) == 1
    assert attr[0]["trades_count"] == 2
    assert attr[0]["win_rate_pct"] == 50.0
    assert attr[0]["profit_factor"] == 3.0
    assert attr[0]["maker_ratio_pct"] == 50.0
    assert attr[0]["total_realized_pnl"] == 80.0

    # Reset clears the relational ledger cleanly
    assert client.post("/api/reset").status_code == 200
    assert client.get("/api/analytics/strategies?days=30").json() == []
    assert isinstance(HistoryStore(db_file), HistoryStore)


def test_telegram_webhook_normalization_and_body_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import urllib.request

    # 1. URL normalization for bare token, /getUpdates, and missing method
    u1, k1 = WebhookNotifier.normalize_url("123456:ABCdefGHIjklMNOpqrstUVWxyz12345")
    assert u1 == "https://api.telegram.org/bot123456:ABCdefGHIjklMNOpqrstUVWxyz12345/sendMessage"
    assert k1 == "telegram"

    u2, k2 = WebhookNotifier.normalize_url("https://api.telegram.org/bot12345:XYZ/getUpdates")
    assert u2 == "https://api.telegram.org/bot12345:XYZ/sendMessage"
    assert k2 == "telegram"

    u3, k3 = WebhookNotifier.normalize_url("https://api.telegram.org/bot12345:XYZ")
    assert u3 == "https://api.telegram.org/bot12345:XYZ/sendMessage"
    assert k3 == "telegram"

    # 2. Missing chat_id is caught cleanly before making any request
    state = _demo_state()
    state.update_risk_config(
        RiskConfig(
            webhook_url="123456:ABCdefGHIjklMNOpqrstUVWxyz12345",
            telegram_chat_id="",
        )
    )
    ok_no_chat, msg_no_chat = state.send_test_notification()
    assert ok_no_chat is False
    assert "Chat ID" in msg_no_chat

    # 3. Response body validation against false HTTP 200 success pages
    class _FakeResp:
        def __init__(self, status: int, body: str) -> None:
            self.status = status
            self._body = body.encode("utf-8")

        def read(self, _n: int = -1) -> bytes:
            return self._body

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_args: object) -> None:
            pass

    class _FakeOpener:
        def __init__(self, status: int, body: str) -> None:
            self._resp = _FakeResp(status, body)

        def open(self, _req: object, timeout: float = 5.0) -> _FakeResp:
            return self._resp

    notifier = WebhookNotifier()
    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *_a: _FakeOpener(200, "<!DOCTYPE html><html><body>Telegram</body></html>"),
    )
    ok_html, msg_html = notifier.send_sync(u1, {"text": "hi", "chat_id": "1"}, kind="telegram")
    assert ok_html is False
    assert "网页" in msg_html

    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *_a: _FakeOpener(200, '{"ok": false, "description": "Bad Request: chat not found"}'),
    )
    ok_err, msg_err = notifier.send_sync(u1, {"text": "hi", "chat_id": "1"}, kind="telegram")
    assert ok_err is False
    assert "chat not found" in msg_err

    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *_a: _FakeOpener(200, '{"ok": true, "result": []}'),
    )
    ok_list, msg_list = notifier.send_sync(u1, {"text": "hi", "chat_id": "1"}, kind="telegram")
    assert ok_list is False
    assert "未发出消息" in msg_list

    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *_a: _FakeOpener(200, '{"ok": true, "result": {"message_id": 42}}'),
    )
    ok_real, msg_real = notifier.send_sync(u1, {"text": "hi", "chat_id": "1"}, kind="telegram")
    assert ok_real is True
    assert "message_id=42" in msg_real


def test_execution_logs_sort_by_epoch_ms_and_format_in_beijing_tz(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import UTC, datetime

    from quant.web.live_engine import LiveLogRecord
    from quant.web.state import ExecutionLog
    from quant.web.timeutil import format_md_hms

    monkeypatch.setenv("QUANT_TIMEZONE", "Asia/Shanghai")
    utc_10am_ms = int(datetime(2026, 11, 29, 10, 0, 0, tzinfo=UTC).timestamp() * 1000)
    assert format_md_hms(utc_10am_ms) == "11-29 18:00:00"

    # Simulate cross-midnight logs where older trade has "23:55:00" and newer has "08:15:00"
    state = _demo_state()
    state._mode = "live"
    old_ms = int(datetime(2026, 11, 28, 15, 55, 0, tzinfo=UTC).timestamp() * 1000)
    new_ms = int(datetime(2026, 11, 29, 0, 15, 0, tzinfo=UTC).timestamp() * 1000)

    state._live_account_logs.append(
        ExecutionLog(
            timestamp="23:55:00",
            timestamp_ms=old_ms,
            strategy_id="exchange-account",
            strategy_name="BINANCE 账户成交",
            symbol="BTC/USDT",
            side="BUY",
            price=60000.0,
            qty=0.1,
            fee=1.0,
            status="FILLED",
        )
    )
    state._engine._logs.appendleft(
        LiveLogRecord(
            timestamp="08:15:00",
            timestamp_ms=new_ms,
            strategy_id="futures-pro-v4",
            strategy_name="FuturesPro V5",
            symbol="ETH/USDT",
            side="SELL",
            price=2000.0,
            signal_price=2000.0,
            qty=1.0,
            notional_usdt=2000.0,
            fee=0.4,
            fee_rate_pct=0.02,
            slippage_usdt=0.1,
            slippage_bps=0.5,
            realized_pnl=10.0,
            order_type="LIMIT (Maker-Fill)",
            status="FILLED",
        )
    )

    merged = state._merged_logs()
    assert len(merged) == 2
    assert merged[0].symbol == "ETH/USDT"
    assert merged[0].timestamp_ms == new_ms
    assert merged[1].symbol == "BTC/USDT"
    assert merged[1].timestamp_ms == old_ms

    # Verify timestamp_ms persists through export/import
    exported = state._engine.export_state()
    restored = LiveStrategyEngine(DEFAULT_SYMBOLS)
    restored.import_state(exported)
    assert restored.logs[0].timestamp_ms == new_ms


def test_leader_rotation_disabled_and_zero_default_allocation() -> None:
    state = _demo_state()
    by_id = {s.id: s for s in state._engine.strategies}
    assert by_id["leader-rotation"].allocation_pct == 0.0
    assert by_id["leader-rotation"].allocated_capital == 0.0
    assert by_id["whale-flow-pro"].allocation_pct == 0.0
    assert by_id["whale-flow-pro"].allocated_capital == 0.0

    # Even if allocated capital and toggled running, leader-rotation must never open new trades
    prices = {sym: 100.0 for sym in DEFAULT_SYMBOLS}
    chgs = {sym: 0.5 for sym in DEFAULT_SYMBOLS}
    state._engine.set_allocation(
        "leader-rotation", state.current_available_capital(), allocation_pct=10.0
    )
    state._engine.toggle_strategy("leader-rotation", prices)
    for i in range(15):
        p = dict(prices)
        p["SOL/USDT"] = 100.0 * (1.01**i)
        state._engine.on_market_tick(p, chgs)

    rot = next(s for s in state._engine.strategies if s.id == "leader-rotation")
    assert rot.pos_side == 0
    assert rot.trades_count == 0
    assert "已停用" in rot.signal_summary


def test_whale_streak_requires_new_closed_bar() -> None:
    from quant.web.state import compute_whale_streak

    bar1 = 1_700_000_300_000
    bar2 = 1_700_000_600_000
    assert compute_whale_streak(None, "bull", 90, bar1) == 1

    prev = WhaleSignal(
        symbol="BTC/USDT",
        obi=0.2,
        taker_buy_ratio=0.6,
        whale_net_usd=2_500_000.0,
        label="👀 疑似主力(90分·观望)",
        tone="bull",
        detail="bar1",
        streak=1,
        confidence=90,
        bar_close_ts=bar1,
    )
    # Same 5m bar polled again within 45s -> MUST NOT increment streak
    assert compute_whale_streak(prev, "bull", 90, bar1) == 1
    # Next closed 5m bar -> increments streak to 2
    assert compute_whale_streak(prev, "bull", 90, bar2) == 2
    # Confidence drop resets streak
    assert compute_whale_streak(prev, "bull", 75, bar2) == 0


def test_futures_pro_stop_cooldown_blocks_instant_reentry() -> None:
    prices = {sym: 100.0 for sym in DEFAULT_SYMBOLS}
    chgs = {sym: 0.0 for sym in DEFAULT_SYMBOLS}
    engine = LiveStrategyEngine(DEFAULT_SYMBOLS)
    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    pro.status = "running"

    targets = {"BTC/USDT": 0.40}
    engine.on_market_tick(prices, chgs, futures_pro_targets=targets)
    assert "BTC/USDT" in pro.pro_legs
    assert pro.trades_count == 1

    # Simulate reconciler clearing stopped-out BTC leg on exchange
    pro.last_trade_mono = 0.0
    actions = engine.sync_missing_exchange_positions(["BTC/USDT"], prices)
    assert len(actions) == 1
    assert "BTC/USDT" not in pro.pro_legs
    assert "BTC/USDT" in pro.pro_stop_cooldowns

    # Same-direction re-entry is blocked during cooldown
    engine.on_market_tick(prices, chgs, futures_pro_targets={"BTC/USDT": 0.40})
    assert "BTC/USDT" not in pro.pro_legs

    # Opposite direction clears cooldown and is allowed
    engine.on_market_tick(prices, chgs, futures_pro_targets={"BTC/USDT": -0.40})
    assert "BTC/USDT" in pro.pro_legs
    assert pro.pro_legs["BTC/USDT"][0] < 0.0


def test_tick_scalpers_default_zero_monitor_only() -> None:
    state = _demo_state()
    by_id = {s.id: s for s in state._engine.strategies}
    zero_ids = (
        "ema-cross-btc",
        "breakout-sol",
        "breakout-btc",
        "grid-eth",
        "mr-sol",
        "pairs-eth-btc",
    )
    for sid in zero_ids:
        assert by_id[sid].allocation_pct == 0.0
        assert by_id[sid].allocated_capital == 0.0

    prices = {sym: 100.0 for sym in DEFAULT_SYMBOLS}
    chgs = {sym: 2.0 for sym in DEFAULT_SYMBOLS}
    # Bulk start must skip all 0% monitor-only strategies
    state._engine.set_all_strategies(True, prices)
    for sid in zero_ids:
        assert by_id[sid].status == "paused"
        state._engine.toggle_strategy(sid, prices)

    # Even if manually toggled running with 0 capital, they must never open trades
    for i in range(25):
        p = dict(prices)
        p["BTC/USDT"] = 100.0 * (1.005**i)
        p["SOL/USDT"] = 100.0 * (1.006**i)
        p["ETH/USDT"] = 100.0 * (0.996**i)
        state._engine.on_market_tick(p, chgs)

    for sid in zero_ids:
        assert by_id[sid].pos_side == 0
        assert by_id[sid].trades_count == 0
        assert "仅观察" in by_id[sid].signal_summary


def test_futures_pro_settles_8h_funding_in_live_engine() -> None:
    prices = {sym: 100.0 for sym in DEFAULT_SYMBOLS}
    chgs = {sym: 0.0 for sym in DEFAULT_SYMBOLS}
    engine = LiveStrategyEngine(DEFAULT_SYMBOLS)
    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    pro.status = "running"

    # Bucket 100: open long BTC (+0.40) and short ETH (-0.40)
    rates = {sym: 0.02 for sym in DEFAULT_SYMBOLS}
    rates["ETH/USDT"] = -0.02
    engine.on_market_tick(
        prices,
        chgs,
        funding_rates_pct=rates,
        futures_pro_targets={"BTC/USDT": 0.40, "ETH/USDT": -0.40},
        funding_bucket=100,
    )
    assert pro.last_funding_bucket == 100
    rpnl_before = pro.realized_pnl

    # Bucket 101: long BTC pays +0.02%, short ETH pays -0.02% -> both reduce realized_pnl
    engine.on_market_tick(
        prices,
        chgs,
        funding_rates_pct=rates,
        futures_pro_targets={"BTC/USDT": 0.40, "ETH/USDT": -0.40},
        funding_bucket=101,
    )
    assert pro.last_funding_bucket == 101
    assert pro.realized_pnl < rpnl_before
    assert pro.funding_income_total < 0.0


def test_apply_exchange_fill_reconciles_closing_slippage_into_realized_pnl() -> None:
    prices = {sym: 100.0 for sym in DEFAULT_SYMBOLS}
    chgs = {sym: 0.0 for sym in DEFAULT_SYMBOLS}
    engine = LiveStrategyEngine(DEFAULT_SYMBOLS)
    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    pro.status = "running"

    engine.on_market_tick(prices, chgs, futures_pro_targets={"BTC/USDT": 0.40})
    # Mark open log confirmed so apply_exchange_fill targets the subsequent close log
    engine._logs[0].fill_confirmed = True
    pro.last_trade_mono = 0.0
    engine.on_market_tick(prices, chgs, futures_pro_targets={"BTC/USDT": 0.0})
    close_rec = engine._logs[0]
    close_rec.status = "FILLED"
    close_rec.fill_confirmed = False
    rpnl_before = pro.realized_pnl
    old_rec_rpnl = float(close_rec.realized_pnl or 0.0)

    # Real exchange filled worse at 99.0 instead of ~99.988
    ok = engine.apply_exchange_fill(
        ExchangeFill(
            symbol="BTC/USDT",
            side="SELL",
            avg_price=99.0,
            filled_qty=close_rec.qty * 0.1,
            fee_usdt=0.0,
            is_maker=False,
        )
    )
    assert ok is True
    assert pro.realized_pnl < rpnl_before - 10.0
    assert float(close_rec.realized_pnl or 0.0) < old_rec_rpnl - 10.0


def test_reconcile_missing_leg_charges_taker_fee_and_stop_slippage() -> None:
    prices = {sym: 100.0 for sym in DEFAULT_SYMBOLS}
    engine = LiveStrategyEngine(DEFAULT_SYMBOLS)
    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    pro.status = "running"
    pro.pro_legs["BTC/USDT"] = (10.0, 100.0)
    pro.last_trade_mono = 0.0

    actions = engine.sync_missing_exchange_positions(["BTC/USDT"], prices)
    assert len(actions) == 1
    assert pro.fees_paid > 0.0
    assert pro.realized_pnl < 0.0
    rec = engine._logs[0]
    assert rec.order_type == "RECONCILE"
    assert rec.fee > 0.0
    assert rec.slippage_bps >= 8.0


def test_volatility_scaled_slippage_increases_on_altcoins_and_spikes() -> None:
    engine = LiveStrategyEngine(DEFAULT_SYMBOLS)
    assert engine._estimate_slip_bps("ARB/USDT") > engine._estimate_slip_bps("BTC/USDT")
    calm_btc = engine._estimate_slip_bps("BTC/USDT")
    for p in (100.0, 100.5, 101.2, 102.0, 103.0):
        engine._ticks["BTC/USDT"].append(p)
    spiky_btc = engine._estimate_slip_bps("BTC/USDT")
    assert spiky_btc > calm_btc


def test_default_market_type_is_futures_only() -> None:
    req = ConnectRequest()
    assert req.market_type == "future"
    state = _demo_state()
    assert state._market_type == "future"
    assert state._engine.market_type == "future"
    client = TestClient(create_app(state))
    snap = client.get("/api/snapshot").json()
    assert snap["connection"]["market_type"] == "future"
    html = client.get("/").text
    assert '<option value="spot">' not in html
    assert '<option value="future" selected>' in html


def test_pause_stop_all_and_circuit_breaker_send_real_close_orders_on_sandbox() -> None:
    class _CloseExchange:
        def __init__(self) -> None:
            self.orders: list[tuple[str, str, str, float, object]] = []
            self.canceled: list[tuple[str, str]] = []

        def set_leverage(self, lev: int, sym: str) -> None:
            pass

        def fetch_open_orders(self, sym: str | None = None) -> list[dict[str, object]]:
            return [{"id": "sl-1", "type": "STOP_MARKET", "symbol": sym or "BTC/USDT:USDT"}]

        def cancel_order(self, order_id: str, sym: str) -> dict[str, object]:
            self.canceled.append((order_id, sym))
            return {"id": order_id, "status": "canceled"}

        def create_order(
            self,
            sym: str,
            order_type: str,
            side: str,
            amount: float,
            price: float | None = None,
            params: dict[str, object] | None = None,
        ) -> dict[str, object]:
            self.orders.append((sym, order_type, side, amount, params))
            return {"id": "cls-1", "status": "closed", "average": 100.0, "filled": amount}

    # When auto-order toggle is OFF, pausing never dispatches exchange orders
    ex_off = _CloseExchange()
    st_off = _demo_state()
    st_off._mode = "live"
    st_off._sandbox = False
    st_off._engine.testnet_order_enabled = False
    st_off._exchange = ex_off  # type: ignore[assignment]
    pro_off = next(s for s in st_off._engine.strategies if s.id == "futures-pro-v4")
    pro_off.status = "running"
    pro_off.pro_legs["BTC/USDT"] = (5.0, 100.0)
    st_off.toggle_strategy("futures-pro-v4")
    assert ex_off.orders == []

    # Live mainnet (sandbox=False) with auto-order ON dispatches reduceOnly close & cancels stops
    ex_main = _CloseExchange()
    st_main = _demo_state()
    st_main._mode = "live"
    st_main._sandbox = False
    st_main._exchange = ex_main  # type: ignore[assignment]
    pro_m = next(s for s in st_main._engine.strategies if s.id == "futures-pro-v4")
    pro_m.status = "running"
    pro_m.pro_legs["BTC/USDT"] = (5.0, 100.0)
    st_main._engine._exchange_io_lock = None
    st_main.toggle_strategy("futures-pro-v4")
    time.sleep(0.08)
    assert any(o[2] == "sell" and o[4] == {"reduceOnly": True} for o in ex_main.orders)
    assert ("sl-1", "BTC/USDT:USDT") in ex_main.canceled

    # Sandbox must dispatch reduceOnly market close & cancel stop orders
    ex_sb = _CloseExchange()
    st_sb = _demo_state()
    st_sb._mode = "live"
    st_sb._sandbox = True
    st_sb._exchange = ex_sb  # type: ignore[assignment]
    pro_sb = next(s for s in st_sb._engine.strategies if s.id == "futures-pro-v4")
    pro_sb.status = "running"
    pro_sb.pro_legs["BTC/USDT"] = (5.0, 100.0)
    st_sb._engine._exchange_io_lock = None
    st_sb.toggle_strategy("futures-pro-v4")
    time.sleep(0.08)
    assert any(o[2] == "sell" and o[4] == {"reduceOnly": True} for o in ex_sb.orders)
    assert ("sl-1", "BTC/USDT:USDT") in ex_sb.canceled

    # Risk circuit breaker trip also sends close order on sandbox
    ex_cb = _CloseExchange()
    st_cb = _demo_state()
    st_cb._mode = "live"
    st_cb._sandbox = True
    st_cb._exchange = ex_cb  # type: ignore[assignment]
    st_cb._risk_guard.evaluate(10_000.0)
    btc_st = next(s for s in st_cb._engine.strategies if s.id == "breakout-btc")
    btc_st.status = "running"
    btc_st.pos_symbol = "BTC/USDT"
    btc_st.pos_side = 1
    btc_st.pos_qty = 2.0
    btc_st.entry_price = 100.0
    st_cb._evaluate_risk_and_record(8_500.0, 0.0)
    time.sleep(0.08)
    assert btc_st.status == "paused"
    assert any(o[2] == "sell" and o[4] == {"reduceOnly": True} for o in ex_cb.orders)


def test_partial_reduction_keeps_hard_stop_for_remaining_net_position() -> None:
    ex_calls: list[tuple[str, str, str, float, object]] = []

    class _PartialStopExchange:
        def set_leverage(self, lev: int, sym: str) -> None:
            pass

        def amount_to_precision(self, sym: str, amt: float) -> str:
            return f"{amt:.2f}"

        def price_to_precision(self, sym: str, price: float) -> str:
            return f"{price:.2f}"

        def fetch_order_book(self, sym: str, limit: int = 5) -> dict[str, list[list[float]]]:
            return {"bids": [[100.0, 10.0]], "asks": [[100.0, 10.0]]}

        def fetch_open_orders(self, sym: str | None = None) -> list[dict[str, object]]:
            return []

        def create_order(
            self,
            sym: str,
            order_type: str,
            side: str,
            amount: float,
            price: float | None = None,
            params: dict[str, object] | None = None,
        ) -> dict[str, object]:
            ex_calls.append((sym, order_type, side, amount, params))
            return {"id": "ord-1", "status": "closed", "average": 100.0, "filled": amount}

    prices = {sym: 100.0 for sym in DEFAULT_SYMBOLS}
    chgs = {sym: 0.0 for sym in DEFAULT_SYMBOLS}
    engine = LiveStrategyEngine(DEFAULT_SYMBOLS)
    engine.use_maker_orders = False
    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    pro.status = "running"
    pro.allocated_capital = 5000.0
    # Existing LONG 20 BTC @ $100 ($2000 notional -> weight 0.40x)
    pro.pro_legs["BTC/USDT"] = (20.0, 100.0)

    # Target drops to 0.20x ($1000 -> 10 BTC) => sell 10 BTC, remaining +10 BTC LONG
    engine.on_market_tick(
        prices,
        chgs,
        futures_pro_targets={"BTC/USDT": 0.20},
        exchange=_PartialStopExchange(),  # type: ignore[arg-type]
        is_sandbox=True,
    )
    time.sleep(0.08)
    mkt = next(c for c in ex_calls if c[1] == "market")
    sl = next(c for c in ex_calls if c[1] == "STOP_MARKET")
    assert mkt[2] == "sell"
    assert mkt[4] == {"reduceOnly": True}
    # Remaining position is LONG +10 * 1.0 = 10.0 BTC -> protective stop must still be SELL!
    assert sl[2] == "sell"
    assert sl[3] == 10.0


def test_min_notional_dust_skipped_precision_applied_and_errors_surfaced() -> None:
    prices = {sym: 100.0 for sym in DEFAULT_SYMBOLS}
    prices["APT/USDT"] = 0.5
    chgs = {sym: 0.0 for sym in DEFAULT_SYMBOLS}
    engine = LiveStrategyEngine(DEFAULT_SYMBOLS)
    engine.order_qty_scale = 0.1

    class _ErrorExchange:
        def __init__(self) -> None:
            self.called = False

        def amount_to_precision(self, sym: str, amt: float) -> str:
            return f"{int(amt)}" if amt >= 1 else "0"

        def create_order(self, *args: object, **kwargs: object) -> dict[str, object]:
            self.called = True
            raise RuntimeError("MIN_NOTIONAL rejected")

    ex = _ErrorExchange()
    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    pro.status = "running"
    pro.allocated_capital = 500.0  # 0.08 * 500 = $40 -> scaled $4.0 < $5.5 -> must skip!
    engine.on_market_tick(
        prices,
        chgs,
        futures_pro_targets={"APT/USDT": -0.08},
        exchange=ex,  # type: ignore[arg-type]
        is_sandbox=True,
    )
    assert ex.called is False
    assert engine.logs == []

    # Now test order error propagation & FAILED status via sync dispatch + _handle_order_error
    captured_err: list[str] = []
    engine.set_order_error_callback(captured_err.append)
    engine._logs.appendleft(
        LiveLogRecord(
            timestamp="22:00:00",
            strategy_id="futures-pro-v4",
            strategy_name="FuturesPro V5",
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
            order_type="MARKET",
            status="FILLED",
        )
    )
    st = LiveStrategyEngine._dispatch_testnet_order(
        ex,  # type: ignore[arg-type]
        True,
        "BTC/USDT",
        "BUY",
        20.0,
        market_type="future",
        order_style="market",
        ref_price=100.0,
        sync_exec=True,
        on_order_error=engine._handle_order_error,
    )
    assert st == "FAILED"
    assert engine._logs[0].status == "FAILED"
    assert captured_err and "MIN_NOTIONAL" in captured_err[0]


def test_maker_timeout_aborts_fallback_when_cancel_fails_and_order_still_open() -> None:
    class _BrokenCancelExchange:
        def __init__(self) -> None:
            self.market_calls = 0

        def fetch_order_book(self, sym: str, limit: int = 5) -> dict[str, list[list[float]]]:
            return {"bids": [[100.0, 2.0]], "asks": [[101.0, 2.0]]}

        def create_order(
            self,
            sym: str,
            order_type: str,
            side: str,
            amount: float,
            price: float | None = None,
            params: dict[str, object] | None = None,
        ) -> dict[str, object]:
            if order_type == "market":
                self.market_calls += 1
            return {"id": "lim-stuck", "status": "open", "remaining": amount}

        def fetch_order(self, order_id: str, sym: str) -> dict[str, object]:
            return {"id": order_id, "status": "open", "remaining": 0.5}

        def cancel_order(self, order_id: str, sym: str) -> dict[str, object]:
            raise RuntimeError("502 Bad Gateway during cancel")

    ex = _BrokenCancelExchange()
    errors: list[str] = []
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
        on_order_error=lambda _sym, _side, msg: errors.append(msg),
    )
    assert st == "FAILED"
    assert ex.market_calls == 0
    assert errors and "双倍开仓" in errors[0]


def test_apply_exchange_fill_weighted_avg_and_no_double_count() -> None:
    engine = LiveStrategyEngine(DEFAULT_SYMBOLS)
    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    # Existing leg 10 @ 100.0, then we add 10 @ 120.0 -> total 20, est avg = 110.0
    pro.pro_legs["BTC/USDT"] = (20.0, 110.0)
    engine._logs.appendleft(
        LiveLogRecord(
            timestamp="22:00:00",
            strategy_id="futures-pro-v4",
            strategy_name="FuturesPro V5",
            symbol="BTC/USDT",
            side="BUY",
            price=120.0,
            signal_price=120.0,
            qty=10.0,
            notional_usdt=1200.0,
            fee=0.3,
            fee_rate_pct=0.025,
            slippage_usdt=0.0,
            slippage_bps=0.0,
            realized_pnl=None,
            order_type="LIMIT (Post-Only)",
            status="FILLED",
        )
    )
    # Real fill on the 10-unit add-on was 118.0 -> avg should be 109.0 (not overwritten to 118.0!)
    ok1 = engine.apply_exchange_fill(
        ExchangeFill(
            symbol="BTC/USDT",
            side="BUY",
            avg_price=118.0,
            filled_qty=1.0,
            fee_usdt=0.02,
            is_maker=True,
        )
    )
    ok2 = engine.apply_exchange_fill(
        ExchangeFill(
            symbol="BTC/USDT",
            side="BUY",
            avg_price=118.0,
            filled_qty=1.0,
            fee_usdt=0.02,
            is_maker=True,
        )
    )
    assert ok1 is True
    assert ok2 is False
    assert engine.maker_fills_count == 1
    assert abs(pro.pro_legs["BTC/USDT"][1] - 109.0) < 1e-6


def test_futures_equity_includes_unrealized_pnl_and_trips_circuit_breaker() -> None:
    class _UnrealizedLossExchange:
        def fetch_tickers(self, symbols: list[str]) -> dict[str, dict[str, float]]:
            return {sym: {"last": 100.0, "percentage": 0.0} for sym in symbols}

        def fetch_balance(self) -> dict[str, object]:
            return {
                "total": {"USDT": 10000.0},
                "free": {"USDT": 7000.0},
                "used": {"USDT": 3000.0},
                "info": {"totalMarginBalance": "8500.0"},
            }

        def fetch_positions(self) -> list[dict[str, object]]:
            return [
                {
                    "symbol": "BTC/USDT:USDT",
                    "side": "long",
                    "contracts": 1.0,
                    "entryPrice": 100.0,
                    "markPrice": 85.0,
                    "liquidationPrice": 50.0,
                    "leverage": 3,
                    "unrealizedPnl": -1500.0,
                    "initialMargin": 3000.0,
                }
            ]

        def fetch_my_trades(self, symbol: str, limit: int = 8) -> list[dict[str, object]]:
            return []

    state = _demo_state()
    state._mode = "live"
    state._market_type = "future"
    state._exchange = _UnrealizedLossExchange()  # type: ignore[assignment]
    state._risk_guard.evaluate(10_000.0)
    snap = state.get_snapshot()
    assert snap.pnl.total_equity == 8500.0
    assert state._risk_guard.status().tripped is True


def test_kline_gap_splicing_limit_and_trades_fetch_all_18_coins() -> None:
    import pandas as pd

    from quant.web.state import DashboardState

    fetched_limits: list[int] = []
    traded_symbols: list[str] = []

    class _HistAndTradeExchange:
        def fetch_ohlcv(self, sym: str, timeframe: str = "1h", limit: int = 24) -> list[object]:
            fetched_limits.append(limit)
            return []

        def fetch_my_trades(self, symbol: str, limit: int = 25) -> list[dict[str, object]]:
            traded_symbols.append(symbol)
            return []

    state = _demo_state()
    state._enable_public_market_fetch = True
    state._market_type = "future"
    ex = _HistAndTradeExchange()
    state._futures_public_exchange = ex  # type: ignore[assignment]
    # Simulate a 72-hour old cached df for BTC -> must request > 24 bars (never 24!)
    old_idx = pd.date_range(
        end=pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=72), periods=10, freq="1h"
    )
    state._ohlcv_1h_cache["BTC"] = pd.DataFrame(
        {"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}, index=old_idx
    )
    state._refresh_futures_pro_targets_async()
    deadline = time.monotonic() + 2.0
    while state._futures_pro_fetching and time.monotonic() < deadline:
        time.sleep(0.02)
    assert fetched_limits
    assert fetched_limits[0] >= 72
    assert all(lim <= 1500 for lim in fetched_limits)

    DashboardState._refresh_live_trades(state, ex)  # type: ignore[arg-type]
    assert "APT/USDT:USDT" in traded_symbols
    assert len(traded_symbols) == len(DEFAULT_SYMBOLS)


def test_format_order_qty_rejects_below_min_precision_and_skips_dust_entries() -> None:
    class _PrecisionExchange:
        markets = {
            "BNB/USDT:USDT": {"limits": {"amount": {"min": 0.01}, "cost": {"min": 5.0}}},
            "AVAX/USDT:USDT": {"limits": {"amount": {"min": 1.0}, "cost": {"min": 5.0}}},
        }

        def __init__(self) -> None:
            self.orders = 0

        def amount_to_precision(self, sym: str, amt: float) -> str:
            if sym == "BNB/USDT:USDT" and amt < 0.01:
                raise ValueError(
                    "binance amount of BNB/USDT:USDT must be greater than "
                    "minimum amount precision of 0.01"
                )
            if sym == "AVAX/USDT:USDT" and amt < 1.0:
                raise ValueError(
                    "binance amount of AVAX/USDT:USDT must be greater than "
                    "minimum amount precision of 1"
                )
            return f"{amt:.2f}"

        def create_order(self, *args: object, **kwargs: object) -> dict[str, object]:
            self.orders += 1
            return {}

    ex = _PrecisionExchange()
    assert LiveStrategyEngine._format_order_qty(ex, "BNB/USDT:USDT", 0.008) == 0.0
    assert LiveStrategyEngine._format_order_qty(ex, "AVAX/USDT:USDT", 0.75) == 0.0
    assert LiveStrategyEngine._format_order_qty(ex, "BNB/USDT:USDT", 0.05) == 0.05

    prices = {sym: 100.0 for sym in DEFAULT_SYMBOLS}
    prices["BNB/USDT"] = 700.0
    prices["AVAX/USDT"] = 40.0
    chgs = {sym: 0.0 for sym in DEFAULT_SYMBOLS}
    engine = LiveStrategyEngine(DEFAULT_SYMBOLS)
    engine.order_qty_scale = 0.1
    errs: list[str] = []
    engine.set_order_error_callback(errs.append)

    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    pro.status = "running"
    pro.allocated_capital = 500.0
    # Scaled qty: BNB 0.08 * 500 * 0.1 / 700 = 0.0057 (<0.01),
    # AVAX 0.50 * 500 * 0.1 / 40 = 0.625 (<1.0)
    engine.on_market_tick(
        prices,
        chgs,
        futures_pro_targets={"BNB/USDT": 0.08, "AVAX/USDT": 0.50},
        exchange=ex,  # type: ignore[arg-type]
        is_sandbox=True,
    )
    assert ex.orders == 0
    assert errs == []
    assert engine.logs == []


def test_reduce_only_2022_when_already_flat_reconciles_without_alert() -> None:
    class _FlatReduceOnlyExchange:
        def __init__(self) -> None:
            self.canceled: list[tuple[str, str]] = []
            self.open_orders = [{"id": "sl-btc", "type": "STOP_MARKET", "symbol": "BTC/USDT:USDT"}]

        def set_leverage(self, lev: int, sym: str) -> None:
            pass

        def fetch_open_orders(self, sym: str | None = None) -> list[dict[str, object]]:
            return list(self.open_orders)

        def cancel_order(self, oid: str, sym: str) -> dict[str, object]:
            self.canceled.append((oid, sym))
            self.open_orders = []
            return {"id": oid, "status": "canceled"}

        def fetch_positions(self, syms: list[str] | None = None) -> list[dict[str, object]]:
            return []  # Exchange already flat!

        def create_order(
            self,
            sym: str,
            order_type: str,
            side: str,
            amount: float,
            price: float | None = None,
            params: dict[str, object] | None = None,
        ) -> dict[str, object]:
            raise RuntimeError('binance {"code":-2022,"msg":"ReduceOnly Order is rejected."}')

    ex = _FlatReduceOnlyExchange()
    errs: list[str] = []
    st = LiveStrategyEngine._dispatch_testnet_order(
        ex,  # type: ignore[arg-type]
        True,
        "BTC/USDT",
        "BUY",
        2.0,
        market_type="future",
        order_style="market",
        reduce_only=True,
        cancel_stop_orders=True,
        sync_exec=True,
        on_order_error=lambda _s, _d, m: errs.append(m),
    )
    assert st == "FILLED"
    assert errs == []
    assert ex.canceled == [("sl-btc", "BTC/USDT:USDT")]


def test_reduce_only_2022_with_smaller_exchange_position_retries_exact_size() -> None:
    class _SmallerPosExchange:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str, float, object]] = []
            self.canceled: list[str] = []
            self.attempt = 0

        def fetch_open_orders(self, sym: str | None = None) -> list[dict[str, object]]:
            return [{"id": "sl-1", "type": "STOP_MARKET", "symbol": "BTC/USDT:USDT"}]

        def cancel_order(self, oid: str, sym: str) -> dict[str, object]:
            self.canceled.append(oid)
            return {"id": oid, "status": "canceled"}

        def fetch_positions(self, syms: list[str] | None = None) -> list[dict[str, object]]:
            # Actual exchange SHORT position is only 0.08 contracts (smaller than 0.2 requested)
            return [{"symbol": "BTC/USDT:USDT", "side": "short", "contracts": 0.08}]

        def create_order(
            self,
            sym: str,
            order_type: str,
            side: str,
            amount: float,
            price: float | None = None,
            params: dict[str, object] | None = None,
        ) -> dict[str, object]:
            self.calls.append((order_type, side, amount, params))
            self.attempt += 1
            if self.attempt == 1:
                raise RuntimeError('binance {"code":-2022,"msg":"ReduceOnly Order is rejected."}')
            return {"id": "cls-ok", "status": "closed", "average": 60000.0, "filled": amount}

    ex = _SmallerPosExchange()
    errs: list[str] = []
    fills: list[ExchangeFill] = []
    st = LiveStrategyEngine._dispatch_testnet_order(
        ex,  # type: ignore[arg-type]
        True,
        "BTC/USDT",
        "BUY",
        2.0,  # scaled 0.1 -> 0.2 requested, exchange only holds 0.08 SHORT
        market_type="future",
        order_style="market",
        reduce_only=True,
        cancel_stop_orders=False,
        sync_exec=True,
        on_fill=fills.append,
        on_order_error=lambda _s, _d, m: errs.append(m),
    )
    assert st == "FILLED"
    assert errs == []
    assert ex.canceled == ["sl-1"]
    assert len(ex.calls) == 2
    assert ex.calls[1] == ("market", "buy", 0.08, {"reduceOnly": True})
    assert len(fills) == 1 and fills[0].filled_qty == 0.08


def test_futures_multi_asset_margin_balance_no_false_drop_and_connect_resets_risk_baseline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ccxt

    class _BinanceMultiAssetExchange:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def enable_demo_trading(self, enabled: bool) -> None:
            pass

        def load_markets(self) -> dict[str, object]:
            return {}

        def fetch_tickers(self, symbols: list[str]) -> dict[str, dict[str, float]]:
            return {sym: {"last": 100.0, "percentage": 0.0} for sym in symbols}

        def fetch_balance(self) -> dict[str, object]:
            # CCXT Binance Futures already populates totals["USDT"] with marginBalance (4987.65)
            # while USDC holds 5588.37; info.totalMarginBalance is USDT-only!
            return {
                "total": {"USDT": 4987.65, "USDC": 5588.37},
                "free": {"USDT": 4000.0, "USDC": 5588.37},
                "used": {"USDT": 987.65, "USDC": 0.0},
                "info": {
                    "assets": [
                        {"asset": "USDT", "marginBalance": "4987.65"},
                        {"asset": "USDC", "marginBalance": "5588.37"},
                    ],
                    "totalMarginBalance": "4987.65",
                    "totalWalletBalance": "5000.00",
                },
            }

        def fetch_positions(self) -> list[dict[str, object]]:
            return [
                {
                    "symbol": "BTC/USDT:USDT",
                    "side": "long",
                    "contracts": 0.1,
                    "entryPrice": 60000.0,
                    "markPrice": 59876.5,
                    "leverage": 3,
                    "unrealizedPnl": -12.35,
                    "initialMargin": 987.65,
                }
            ]

        def fetch_my_trades(self, symbol: str, limit: int = 8) -> list[dict[str, object]]:
            return []

        def fetch_open_orders(self, sym: str | None = None) -> list[dict[str, object]]:
            return []

    monkeypatch.setattr(ccxt, "binance", _BinanceMultiAssetExchange)
    state = _demo_state()
    # Pretend Demo mode built a $20,000 peak/daily baseline before switching to live/testnet
    state._risk_guard.evaluate(20_000.0)
    assert state._risk_guard.status().peak_equity == 20_000.0

    st = state.connect(
        ConnectRequest(
            exchange_id="binance",
            market_type="future",
            leverage=3,
            api_key="k" * 16,
            api_secret="s" * 16,
            sandbox=True,
            remember=False,
        )
    )
    assert st.connected is True
    # Risk baseline reset on connect so switching $20k -> $10.5k never false-trips
    assert state._risk_guard.status().tripped is False
    snap = state.get_snapshot()
    assert snap.pnl.total_equity == 10576.02
    assert state._risk_guard.status().tripped is False


def test_order_qty_scale_is_1x_and_btc_eth_min_notional_enforced_across_all_strategies() -> None:
    engine = LiveStrategyEngine(DEFAULT_SYMBOLS)
    assert engine.order_qty_scale == 1.0
    assert LiveStrategyEngine._exchange_min_notional(None, "BTC/USDT:USDT") >= 105.0
    assert LiveStrategyEngine._exchange_min_notional(None, "ETH/USDT:USDT") >= 21.0
    assert LiveStrategyEngine._exchange_min_notional(None, "SOL/USDT:USDT") >= 5.5

    class _NoOrderExchange:
        def __init__(self) -> None:
            self.calls = 0

        def create_order(self, *args: object, **kwargs: object) -> dict[str, object]:
            self.calls += 1
            return {}

    ex = _NoOrderExchange()
    errs: list[str] = []
    engine.set_order_error_callback(errs.append)

    grid = next(s for s in engine.strategies if s.id == "grid-eth")
    grid.status = "running"
    grid.allocated_capital = 100.0  # slice = $10 < ETH $21 min notional -> must skip
    with engine._lock:
        engine._grid_step_trade_locked(
            grid, "ETH/USDT", "BUY", 3000.0, ex, True  # type: ignore[arg-type]
        )
        btc = next(s for s in engine.strategies if s.id == "breakout-btc")
        btc.status = "running"
        btc.allocated_capital = 50.0  # notional ~ $47.5 at 1x or $142.5 at 3x; use lev=1
        engine.leverage = 1
        engine._open_position_locked(
            btc, "BTC/USDT", 1, 90000.0, ex, True  # type: ignore[arg-type]
        )

    assert ex.calls == 0
    assert errs == []
    assert engine.logs == []
    assert grid.pos_side == 0
    assert btc.pos_side == 0


# ---------------------------------------------------------------------------
# Web security & risk-control hardening regression tests
# ---------------------------------------------------------------------------


def test_risk_guard_trips_on_zero_or_negative_equity() -> None:
    guard = AccountRiskGuard(RiskConfig(max_daily_loss_pct=3.0, max_total_dd_pct=10.0))
    guard.evaluate(10_000.0, today_str="2026-11-29")
    st, newly = guard.evaluate(0.0, today_str="2026-11-29")
    assert st.tripped is True
    assert newly is True
    assert "穿仓" in st.trip_reason or "归零" in st.trip_reason
    # 已熔断后再次评估不重复触发
    st2, newly2 = guard.evaluate(-50.0, today_str="2026-11-29")
    assert st2.tripped is True and newly2 is False

    # 禁用风控时不触发
    guard_off = AccountRiskGuard(
        RiskConfig(enabled=False, max_daily_loss_pct=3.0, max_total_dd_pct=10.0)
    )
    st3, newly3 = guard_off.evaluate(0.0, today_str="2026-11-29")
    assert st3.tripped is False and newly3 is False


def test_risk_api_masks_webhook_url_and_preserves_secret_on_save() -> None:
    real_token = "123456:ABCdefGHIjklMNOpqrstUVWxyz12345"
    guard = AccountRiskGuard(RiskConfig())
    guard.update_config(
        RiskConfig(webhook_url=real_token, telegram_chat_id="42", notify_alerts=True)
    )
    st = guard.status()
    assert "***" in st.config.webhook_url
    assert real_token not in st.config.webhook_url
    assert st.webhook_url_configured is True
    # 真实配置仍保留在内部（发送路径可用）
    assert guard.config.webhook_url == real_token

    # 前端回传掩码值不得覆盖真实凭证
    masked = st.config
    masked.max_daily_loss_pct = 5.0
    guard.update_config(masked)
    assert guard.config.webhook_url == real_token
    assert guard.config.max_daily_loss_pct == 5.0

    # 空串仍可主动清除
    cfg3 = masked.model_copy(update={"webhook_url": ""})
    guard.update_config(cfg3)
    assert guard.config.webhook_url == ""


def test_dashboard_api_risk_endpoint_returns_masked_url() -> None:
    client = TestClient(create_app(_demo_state()))
    real_url = "https://oapi.dingtalk.com/robot/send?access_token=SECRETVALUE123"
    client.post("/api/risk", json={"webhook_url": real_url})
    body = client.get("/api/risk").json()
    assert "SECRETVALUE123" not in body["config"]["webhook_url"]
    assert body["webhook_url_configured"] is True


def test_database_settings_never_leaks_password(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from quant.web.state import DashboardState

    monkeypatch.delenv("DATABASE_URL", raising=False)
    state = DashboardState(
        seed=1,
        enable_public_market_fetch=False,
        database_url="sqlite://",
        auto_load_saved=False,
        enable_background_worker=False,
    )
    state._database_url = "postgresql+psycopg://quant:MyS3cret@db.example.com:5432/metrics"
    client = TestClient(create_app(state))

    d = client.get("/api/settings/database").json()
    assert "MyS3cret" not in d["url"]
    assert "quant:***@db.example.com" in d["url"]
    assert d["password_configured"] is True

    # 保存失败响应也不得回传明文密码；掩码密码回传时保留真实值重新建链
    r = client.post(
        "/api/settings/database",
        json={
            "dialect": "postgresql",
            "host": "127.0.0.1",
            "port": 1,
            "database": "metrics",
            "user": "quant",
            "password": "***",
        },
    )
    body = r.json()
    assert body["ok"] is False
    assert "MyS3cret" not in body["url"]
    assert "quant:***@127.0.0.1" in body["url"]
    # 掩码哨兵不会把真实密码覆盖成 "***"：连接失败时真实凭证仍保留原 URL
    from urllib.parse import urlsplit

    assert urlsplit(state._database_url).password == "MyS3cret"


def test_build_database_url_percent_encodes_credentials() -> None:
    from quant.web.database import build_database_url

    url = build_database_url(
        dialect="postgresql",
        host="db.example.com",
        port=5432,
        database="my/db",
        user="user@corp",
        password="p@ss:w/rd#1",
    )
    assert "user%40corp" in url
    assert "p%40ss%3Aw%2Frd%231" in url
    assert url.count("@") == 1  # 仅分隔凭证与主机
    assert url.startswith("postgresql+psycopg://user%40corp:p%40ss%3Aw%2Frd%231@db.example.com")


def test_display_tz_falls_back_on_invalid_timezone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from quant.web.timeutil import display_tz

    # 不存在的区域名 -> ZoneInfoNotFoundError
    monkeypatch.setenv("QUANT_TIMEZONE", "Mars/Olympus_Mons")
    assert display_tz().utcoffset(None).total_seconds() == 8 * 3600

    # 语法非法的时区字符串 -> ValueError，也必须回落而不是抛出
    monkeypatch.setenv("QUANT_TIMEZONE", "/absolute/path/not/a/zone")
    assert display_tz().utcoffset(None).total_seconds() == 8 * 3600


def test_ws_snapshot_is_public(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DASHBOARD_USER", "admin")
    monkeypatch.setenv("DASHBOARD_PASSWORD", "pw123")
    client = TestClient(create_app(_demo_state()))

    # The snapshot WebSocket only broadcasts read-only dashboard data, so it is
    # public even when DASHBOARD_PASSWORD is set (no token needed).
    with client.websocket_connect("/ws/snapshot") as ws:
        snap = ws.receive_json()
        assert snap["connection"]["mode"] == "demo"
        assert "pnl" in snap


def test_non_ascii_dashboard_password_basic_auth_works(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DASHBOARD_USER", "admin")
    monkeypatch.setenv("DASHBOARD_PASSWORD", "密钥é123")
    client = TestClient(create_app(_demo_state()))

    good = base64.b64encode("admin:密钥é123".encode()).decode("ascii")
    good_resp = client.post(
        "/api/strategies/all/stop", headers={"Authorization": f"Basic {good}"}
    )
    assert good_resp.status_code == 200

    bad = base64.b64encode("admin:密钥é999".encode()).decode("ascii")
    assert (
        client.post(
            "/api/strategies/all/stop", headers={"Authorization": f"Basic {bad}"}
        ).status_code
        == 401
    )


def test_api_status_reports_public_bind_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("DASHBOARD_PASSWORD", "HOST", "PORT"):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("HOST", "0.0.0.0")
    client = TestClient(create_app(_demo_state()))
    body = client.get("/api/status").json()
    assert body["auth_enabled"] is False
    assert "DASHBOARD_PASSWORD" in body["warning"]

    monkeypatch.setenv("DASHBOARD_PASSWORD", "x")
    tok = base64.b64encode(b"admin:x").decode("ascii")
    body2 = client.get("/api/status", headers={"Authorization": f"Basic {tok}"}).json()
    assert body2["auth_enabled"] is True and body2["warning"] == ""

    monkeypatch.delenv("DASHBOARD_PASSWORD")
    monkeypatch.setenv("HOST", "127.0.0.1")
    assert client.get("/api/status").json()["warning"] == ""


def test_runtime_state_persist_failure_is_visible_and_dirty() -> None:
    state = _demo_state()

    def _boom(_payload: dict[str, object]) -> None:
        raise RuntimeError("disk full")

    state._db.save_runtime_state = _boom  # type: ignore[method-assign]
    state._force_save_runtime_state()
    assert state._state_dirty is True
    assert "disk full" in (state._last_error or "")

    state._db.save_runtime_state = lambda payload: None  # type: ignore[method-assign]
    state._force_save_runtime_state()
    assert state._state_dirty is False


def test_notify_async_throttles_only_after_successful_send() -> None:
    notifier = WebhookNotifier()
    cfg = RiskConfig(webhook_url="https://open.feishu.cn/bot/v2/hook/abc", webhook_type="feishu")

    # 失败不占用节流窗口：下一条同类事件仍可立即重试
    calls: list[str] = []
    notifier.send_sync = lambda url, payload, kind="generic", timeout=5.0: (  # type: ignore[method-assign]
        calls.append(url) or (False, "HTTP 500")
    )
    assert notifier.notify_async(cfg, "k1", "t", "m", min_interval_sec=60.0) is True
    import time as _t

    _t.sleep(0.15)
    assert notifier.last_error != "" and "HTTP 500" in notifier.last_error
    assert len(calls) == 1
    assert notifier.notify_async(cfg, "k1", "t", "m", min_interval_sec=60.0) is True

    # 成功后记录节流窗口且清除错误
    notifier.send_sync = lambda url, payload, kind="generic", timeout=5.0: (  # type: ignore[method-assign]
        calls.append(url) or (True, "HTTP 200")
    )
    _t.sleep(0.15)
    assert notifier.notify_async(cfg, "k2", "t", "m", min_interval_sec=60.0) is True
    _t.sleep(0.15)
    assert notifier.last_error == ""
    assert notifier.notify_async(cfg, "k2", "t", "m", min_interval_sec=60.0) is False

    # Telegram 缺 chat_id 时不再静默丢弃，而是记录可见错误
    n2 = WebhookNotifier()
    cfg_tg = RiskConfig(webhook_url="123456:ABCdefGHIjklMNOpqrstUVWxyz12345", telegram_chat_id="")
    assert n2.notify_async(cfg_tg, "k3", "t", "m") is False
    assert "Chat ID" in n2.last_error


# ------------------------------------------------------------------ 杠杆变更自动平仓 (A) + 提示


class _FakeFlatBinance:
    """Duck-typed ccxt.binance stand-in for connect() flows (no network)."""

    def __init__(self, params: dict) -> None:
        self.orders: list[tuple[str, str, object]] = []
        self.canceled: list[tuple[str, str]] = []

    def enable_demo_trading(self, flag: bool) -> None:
        pass

    def fetch_balance(self) -> dict:
        return {}

    def load_markets(self) -> dict:
        return {}

    def set_position_mode(self, dual: bool) -> None:
        pass

    def set_leverage(self, lev: int, sym: str) -> None:
        pass

    def fetch_open_orders(self, params: dict | None = None) -> list:
        return []

    def fetch_positions(self) -> list:
        # Leftover ghost position from a previous leverage change
        return [{"contracts": 0.02, "side": "long", "symbol": "SOL/USDT:USDT"}]

    def cancel_order(self, order_id: str, sym: str) -> None:
        self.canceled.append((order_id, sym))

    def create_order(self, sym, otype, side, amt, price=None, params=None):  # type: ignore[no-untyped-def]  # noqa: ANN001, ANN001
        self.orders.append((sym, side, params))
        return {
            "id": "x1",
            "status": "closed",
            "average": 100.0,
            "price": 100.0,
            "filled": amt,
            "remaining": 0.0,
            "fee": {"cost": 0.01},
        }


def _open_btc_ledger(state: DashboardState) -> None:
    s = next(x for x in state._engine.strategies if x.id == "ema-cross-btc")
    s.status = "running"
    s.pos_side = 1
    s.pos_symbol = "BTC/USDT"
    s.pos_qty = 0.01
    s.entry_price = 95.0


def test_connect_flatten_flag_closes_stale_positions(monkeypatch: pytest.MonkeyPatch) -> None:
    import ccxt

    monkeypatch.setattr(ccxt, "binance", _FakeFlatBinance)
    state = _demo_state()
    _open_btc_ledger(state)
    resp = state.connect(
        ConnectRequest(
            exchange_id="binance",
            market_type="future",
            leverage=5,
            api_key="k",
            api_secret="s",
            sandbox=True,
            remember=False,
            flatten_on_leverage_change=True,
        )
    )
    assert resp.connected
    assert "杠杆" in resp.notice and "1 个策略仓位" in resp.notice
    assert state._last_error is None
    # The ghost SOL position left on the exchange is swept too (sandbox reduceOnly).
    closed_syms = [o[0] for o in state._exchange.orders]
    assert "SOL/USDT:USDT" in closed_syms


def test_connect_without_flatten_flag_keeps_exchange_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ccxt

    monkeypatch.setattr(ccxt, "binance", _FakeFlatBinance)
    state = _demo_state()
    _open_btc_ledger(state)
    resp = state.connect(
        ConnectRequest(
            exchange_id="binance",
            market_type="future",
            leverage=5,
            api_key="k",
            api_secret="s",
            sandbox=True,
            remember=False,
        )
    )
    assert resp.notice == ""
    assert state._exchange.orders == []


def test_connect_real_account_flatten_flag_flattens_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ccxt

    monkeypatch.setattr(ccxt, "binance", _FakeFlatBinance)
    state = _demo_state()
    _open_btc_ledger(state)
    resp = state.connect(
        ConnectRequest(
            exchange_id="binance",
            market_type="future",
            leverage=5,
            api_key="k",
            api_secret="s",
            sandbox=False,
            remember=False,
            flatten_on_leverage_change=True,
        )
    )
    assert "实盘为只读" not in resp.notice
    assert "已平掉" in resp.notice
    assert any(o[0] == "BTC/USDT:USDT" and o[1] == "sell" for o in state._exchange.orders)


def test_binance_algo_stop_orders_fetched_and_canceled_with_stop_param() -> None:
    class _AlgoOnlyStopExchange:
        def __init__(self) -> None:
            self.algo_orders: list[dict[str, object]] = [
                {
                    "id": "algo-1",
                    "symbol": "BTC/USDT:USDT",
                    "side": "sell",
                    "type": "stop_market",
                    "triggerPrice": 82000.0,
                    "price": None,
                    "amount": 0.1,
                    "status": "open",
                    "clientOrderId": "qfl-other-123",
                    "info": {
                        "algoId": 1,
                        "clientAlgoId": "qfl-other-123",
                        "orderType": "STOP_MARKET",
                        "triggerPrice": "82000.0",
                    },
                },
                {
                    "id": "algo-2",
                    "symbol": "ETH/USDT:USDT",
                    "side": "buy",
                    "type": "stop_market",
                    "triggerPrice": 3200.0,
                    "price": None,
                    "amount": 1.0,
                    "status": "open",
                    "clientOrderId": "",
                    "info": {
                        "algoId": 2,
                        "orderType": "STOP_MARKET",
                        "triggerPrice": "3200.0",
                    },
                },
            ]
            self.canceled: list[tuple[str, str, object]] = []

        def fetch_open_orders(
            self,
            sym: str | None = None,
            since: int | None = None,
            limit: int | None = None,
            params: dict[str, object] | None = None,
        ) -> list[dict[str, object]]:
            if not params or not params.get("stop"):
                return []  # Regular openOrders endpoint does NOT return Binance Algo stop orders!
            if sym is None:
                return list(self.algo_orders)
            return [o for o in self.algo_orders if o["symbol"] == sym]

        def cancel_order(
            self,
            oid: str,
            sym: str,
            params: dict[str, object] | None = None,
        ) -> dict[str, object]:
            if not params or not params.get("stop"):
                raise RuntimeError('binance {"code":-2011,"msg":"Unknown order sent."}')
            self.canceled.append((oid, sym, params))
            self.algo_orders = [o for o in self.algo_orders if o["id"] != oid]
            return {"id": oid, "status": "canceled"}

    ex = _AlgoOnlyStopExchange()
    state = _demo_state()
    state._mode = "live"
    state._market_type = "future"
    state._sandbox = True
    state._exchange = ex  # type: ignore[assignment]

    # _refresh_open_orders sees algo orders & parses triggerPrice cleanly
    state._refresh_open_orders(ex)  # type: ignore[arg-type]
    assert len(state._live_open_orders) == 2
    assert {o.price for o in state._live_open_orders} == {82000.0, 3200.0}

    # scan_orphan_stop_orders sees both orphan conditional orders & cleanup cancels with stop=True
    scan = state.scan_orphan_stop_orders()
    assert scan["ok"] is True
    assert len(scan["orphans"]) == 2  # type: ignore[arg-type]
    res = state.cleanup_orphan_stop_orders([{"order_id": "algo-1", "symbol": "BTC/USDT"}])
    assert res["ok"] is True
    assert res["canceled"] == 1
    assert ("algo-1", "BTC/USDT:USDT", {"stop": True}) in ex.canceled

    # _cancel_symbol_stop_orders cancels remaining algo-2 via stop=True
    LiveStrategyEngine._cancel_symbol_stop_orders(ex, "ETH/USDT:USDT")  # type: ignore[arg-type]
    assert ("algo-2", "ETH/USDT:USDT", {"stop": True}) in ex.canceled
    assert ex.algo_orders == []


def test_place_hard_stop_sweeps_and_recovers_on_4045_limit() -> None:
    class _Limit4045Exchange:
        def __init__(self) -> None:
            self.algo_orders: list[dict[str, object]] = [
                {
                    "id": f"old-{i}",
                    "symbol": "SOL/USDT:USDT",
                    "type": "stop_market",
                    "clientOrderId": "qfl-legacy-1",
                    "info": {"algoId": i, "clientAlgoId": "qfl-legacy-1"},
                }
                for i in range(10)
            ]
            self.canceled_ids: list[str] = []
            self.created: list[tuple[str, str, float]] = []

        def price_to_precision(self, sym: str, price: float) -> str:
            return f"{price:.2f}"

        def fetch_open_orders(
            self,
            sym: str | None = None,
            since: int | None = None,
            limit: int | None = None,
            params: dict[str, object] | None = None,
        ) -> list[dict[str, object]]:
            if not params or not params.get("stop"):
                return []
            return [o for o in self.algo_orders if sym is None or o["symbol"] == sym]

        def cancel_order(
            self,
            oid: str,
            sym: str,
            params: dict[str, object] | None = None,
        ) -> dict[str, object]:
            if not params or not params.get("stop"):
                raise RuntimeError("Unknown order")
            self.canceled_ids.append(oid)
            self.algo_orders = [o for o in self.algo_orders if o["id"] != oid]
            return {"id": oid, "status": "canceled"}

        def create_order(
            self,
            sym: str,
            order_type: str,
            side: str,
            amount: float,
            price: float | None = None,
            params: dict[str, object] | None = None,
        ) -> dict[str, object]:
            if len(self.algo_orders) >= 10:
                raise RuntimeError('binance {"code":-4045,"msg":"Reach max stop order limit."}')
            self.created.append((sym, side, amount))
            return {"id": "sl-new", "status": "open"}

    ex = _Limit4045Exchange()
    errs: list[str] = []
    res = LiveStrategyEngine._place_hard_stop_order(
        ex,  # type: ignore[arg-type]
        "SOL/USDT:USDT",
        "buy",
        5.0,
        150.0,
        0.10,
        stop_order_tag="qfl-fp5",
        on_error=errs.append,
    )
    assert res == "placed"
    assert errs == []
    assert len(ex.canceled_ids) == 10
    assert ex.created == [("SOL/USDT:USDT", "sell", 5.0)]


def test_live_kpi_cards_use_db_history_running_strategies_and_exchange_upnl(
    tmp_path: Path,
) -> None:
    from datetime import datetime, timedelta

    from quant.web.timeutil import display_tz

    class _FakeKpiExchange:
        def fetch_tickers(self, symbols: list[str]) -> dict[str, dict[str, float]]:
            return {
                sym: {"last": 100.0, "percentage": 0.0, "high": 105.0, "low": 95.0}
                for sym in symbols
            }

        def fetch_balance(self) -> dict[str, object]:
            return {
                "total": {"USDT": 11000.0},
                "free": {"USDT": 10000.0},
                "used": {"USDT": 1000.0},
                "info": {
                    "totalMarginBalance": "11000.0",
                    "totalWalletBalance": "10900.0",
                    "assets": [{"asset": "USDT"}],
                },
            }

        def fetch_positions(self) -> list[dict[str, object]]:
            return [
                {
                    "symbol": "BTC/USDT:USDT",
                    "side": "long",
                    "contracts": 0.5,
                    "entryPrice": 100.0,
                    "markPrice": 120.0,
                    "liquidationPrice": 50.0,
                    "leverage": 3,
                    "unrealizedPnl": 100.0,
                    "initialMargin": 200.0,
                }
            ]

        def fetch_my_trades(self, symbol: str, limit: int = 8) -> list[dict[str, object]]:
            return []

        def fetch_open_orders(
            self, symbol: str | None = None, params: dict[str, object] | None = None
        ) -> list[dict[str, object]]:
            return []

    db_file = tmp_path / "kpi_test.db"
    state = DashboardState(
        seed=1,
        enable_public_market_fetch=False,
        database_url=f"sqlite:///{db_file}",
        auto_load_saved=False,
        enable_background_worker=False,
    )
    day_start = datetime.now(display_tz()).replace(hour=0, minute=0, second=0, microsecond=0)
    y_base = int((day_start - timedelta(hours=12)).timestamp())
    state._db.record_equity("live", 10000.0, 0.0, 0.0, ts=y_base, min_interval_sec=0)
    state._db.record_equity("live", 12000.0, 0.0, 0.0, ts=y_base + 300, min_interval_sec=0)
    state._db.record_equity("live", 9600.0, 0.0, 0.0, ts=y_base + 600, min_interval_sec=0)
    state._db.record_equity(
        "live", 10500.0, 0.0, 0.0, ts=int(day_start.timestamp()), min_interval_sec=0
    )

    state._mode = "live"
    state._market_type = "future"
    state._sandbox = True
    state._exchange = _FakeKpiExchange()  # type: ignore[assignment]
    state._live_equity_history.clear()
    state._live_account_fees = 0.0
    state._live_account_logs.clear()
    state._engine.reset(clear_ticks=True)
    state._engine.set_all_aggressive(False, {})
    state._invalidate_live_eq_stats()

    by_id = {s.id: s for s in state._engine.strategies}
    running_strat = by_id["futures-pro-v4"]
    running_strat.status = "running"
    running_strat.realized_pnl = 80.0
    running_strat.fees_paid = 5.0
    running_strat.pro_legs = {"BTC/USDT": (1.0, 80.0)}

    paused_strat = by_id["grid-eth"]
    paused_strat.status = "paused"
    paused_strat.realized_pnl = -40.0
    paused_strat.fees_paid = 2.0

    snap = state.get_snapshot()
    # Card 1: historical baseline (10000 -> 11000 = +10%) & MaxDD (12000 -> 9600 = 20%)
    assert snap.pnl.total_equity == 11000.0
    assert snap.pnl.total_return_pct == 10.0
    assert snap.pnl.max_drawdown_pct == 20.0
    # Card 2: Active PnL reflects running strategies (95), separate from all-strategy ledger (53)
    assert snap.pnl.active_strategies_count == 1
    assert snap.pnl.strategy_unrealized_pnl == 20.0
    assert snap.pnl.strategy_pnl == 95.0
    assert snap.pnl.strategy_pnl_all == 53.0
    # Card 3: today's DB baseline (10500 -> 11000 = +500 / +4.76%) & exchange positions total uPnL
    assert snap.pnl.daily_pnl == 500.0
    assert snap.pnl.daily_pnl_pct == 4.76
    assert snap.pnl.positions_unrealized_pnl == 100.0
    # Futures pool uses total_equity (11000), not post-margin free USDT (10000)
    assert snap.pnl.available_capital == snap.pnl.total_equity == 11000.0
    assert snap.pnl.allocated_capital_total + snap.pnl.remaining_capital == pytest.approx(
        snap.pnl.available_capital, abs=0.05
    )
    # Balances table shows real exchange collateral only (no overlaid virtual BTC row)
    assert [b.asset for b in snap.balances] == ["USDT"]
    assert snap.balances[0].unrealized_pnl == 100.0


def test_protective_stop_check_detects_algo_orders_and_cleans_legacy_ccxt_ids() -> None:
    class _AlgoStopMockExchange:
        def __init__(self) -> None:
            self.algo_orders: list[dict[str, object]] = [
                {
                    "id": "algo-own",
                    "symbol": "BTC/USDT:USDT",
                    "type": "stop_market",
                    "status": "open",
                    "clientOrderId": "",
                    "info": {
                        "algoId": 101,
                        "orderType": "STOP_MARKET",
                        "clientAlgoId": "qfl-futures-pro-v4-123",
                    },
                },
                {
                    "id": "algo-legacy-ccxt",
                    "symbol": "BTC/USDT:USDT",
                    "type": "stop_market",
                    "status": "open",
                    "clientOrderId": "x-xcKtGhcu999",
                    "info": {
                        "algoId": 102,
                        "orderType": "STOP_MARKET",
                        "clientAlgoId": "x-xcKtGhcu999",
                    },
                },
                {
                    "id": "algo-other-strat",
                    "symbol": "BTC/USDT:USDT",
                    "type": "stop_market",
                    "status": "open",
                    "clientOrderId": "qfl-fusion-pro-456",
                    "info": {
                        "algoId": 103,
                        "orderType": "STOP_MARKET",
                        "clientAlgoId": "qfl-fusion-pro-456",
                    },
                },
            ]
            self.canceled: list[str] = []

        def fetch_open_orders(
            self,
            sym: str | None = None,
            since: int | None = None,
            limit: int | None = None,
            params: dict[str, object] | None = None,
        ) -> list[dict[str, object]]:
            if not params or not params.get("stop"):
                return []
            return [o for o in self.algo_orders if sym is None or o["symbol"] == sym]

        def cancel_order(
            self, oid: str, sym: str, params: dict[str, object] | None = None
        ) -> dict[str, object]:
            assert params and params.get("stop")
            self.canceled.append(oid)
            self.algo_orders = [o for o in self.algo_orders if o["id"] != oid]
            return {"id": oid}

    engine = LiveStrategyEngine(DEFAULT_SYMBOLS)
    ex = _AlgoStopMockExchange()
    assert engine._has_protective_stop(
        ex, "BTC/USDT:USDT", "qfl-futures-pro-v4"  # type: ignore[arg-type]
    )
    assert not engine._has_protective_stop(
        ex, "BTC/USDT:USDT", "qfl-missing-strat"  # type: ignore[arg-type]
    )

    LiveStrategyEngine._cancel_symbol_stop_orders(
        ex,  # type: ignore[arg-type]
        "BTC/USDT:USDT",
        client_id_prefix="qfl-futures-pro-v4",
    )
    assert ex.canceled == ["algo-own", "algo-legacy-ccxt"]
    assert [o["id"] for o in ex.algo_orders] == ["algo-other-strat"]


def test_flat_and_rest_flattens_cancels_pauses_but_preserves_db_and_collection(
    tmp_path: Path,
) -> None:
    class _RestExchange:
        def __init__(self) -> None:
            self.orders: list[tuple[str, str, str, float, object]] = []
            self.canceled: list[tuple[str, str]] = []
            self.open_regular: list[dict[str, object]] = [
                {
                    "id": "lim-1",
                    "symbol": "ETH/USDT:USDT",
                    "side": "buy",
                    "type": "limit",
                    "price": 1800.0,
                    "amount": 0.2,
                    "status": "open",
                }
            ]
            self.open_algo: list[dict[str, object]] = [
                {
                    "id": "sl-1",
                    "symbol": "BTC/USDT:USDT",
                    "side": "sell",
                    "type": "stop_market",
                    "triggerPrice": 55000.0,
                    "amount": 0.05,
                    "status": "open",
                    "info": {"algoId": 1, "orderType": "STOP_MARKET"},
                }
            ]
            self.positions: list[dict[str, object]] = [
                {
                    "symbol": "BTC/USDT:USDT",
                    "contracts": 0.05,
                    "side": "long",
                    "entryPrice": 60000.0,
                    "markPrice": 60500.0,
                }
            ]

        def fetch_balance(self) -> dict[str, object]:
            return {"USDT": {"total": 1000.0, "free": 900.0, "used": 100.0}}

        def fetch_positions(self) -> list[dict[str, object]]:
            return list(self.positions)

        def fetch_open_orders(
            self,
            sym: str | None = None,
            since: int | None = None,
            limit: int | None = None,
            params: dict[str, object] | None = None,
        ) -> list[dict[str, object]]:
            src = self.open_algo if (params and params.get("stop")) else self.open_regular
            if sym is None:
                return list(src)
            return [o for o in src if o["symbol"] == sym]

        def cancel_order(
            self, oid: str, sym: str, params: dict[str, object] | None = None
        ) -> dict[str, object]:
            self.canceled.append((oid, sym))
            self.open_regular = [o for o in self.open_regular if o["id"] != oid]
            self.open_algo = [o for o in self.open_algo if o["id"] != oid]
            return {"id": oid, "status": "canceled"}

        def create_order(
            self,
            sym: str,
            order_type: str,
            side: str,
            amount: float,
            price: float | None = None,
            params: dict[str, object] | None = None,
        ) -> dict[str, object]:
            self.orders.append((sym, order_type, side, amount, params))
            self.positions = []
            return {
                "id": f"close-{len(self.orders)}",
                "status": "closed",
                "average": 60500.0,
                "filled": amount,
            }

    db_file = tmp_path / "rest.db"
    state = DashboardState(
        seed=1,
        enable_public_market_fetch=False,
        database_url=f"sqlite:///{db_file}",
        auto_load_saved=False,
    )
    ex = _RestExchange()
    state._mode = "live"
    state._sandbox = False
    state._market_type = "future"
    state._exchange = ex  # type: ignore[assignment]
    strat = next(s for s in state._engine.strategies if s.id == "breakout-btc")
    strat.status = "running"
    strat.pos_symbol = "BTC/USDT"
    strat.pos_side = 1
    strat.pos_qty = 0.05
    strat.entry_price = 60000.0
    strat.realized_pnl = 42.5

    # Seed historical micro_bars + maker_attempts so we prove DB preservation
    state._db.record_maker_attempt(
        {
            "ts": 1_700_000_000.0,
            "symbol": "BTC/USDT:USDT",
            "side": "buy",
            "price": 60000.0,
            "qty": 0.01,
            "outcome": "filled",
            "filled_qty": 0.01,
            "timeout_sec": 20.0,
        }
    )
    state._db.upsert_micro_bars(
        [
            {
                "symbol": "BTC/USDT",
                "ts_ms": 1_700_000_000_000,
                "open": 60000.0,
                "high": 60000.0,
                "low": 60000.0,
                "close": 60000.0,
            }
        ]
    )

    client = TestClient(create_app(state))
    res = client.post("/api/flat-and-rest")
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["canceled_orders"] >= 1
    assert len(ex.canceled) >= 2
    assert all(s.status == "paused" for s in state._engine.strategies)
    assert all(s.pos_side == 0 and not s.pro_legs for s in state._engine.strategies)
    assert any(o[0] == "BTC/USDT:USDT" and o[2] == "sell" for o in ex.orders)
    assert ex.open_regular == [] and ex.open_algo == []
    # Historical PnL and DB data MUST survive flat-and-rest
    assert strat.realized_pnl != 0.0
    assert len(state._engine.logs) >= 1
    assert len(state._db.get_maker_attempts()) >= 1
    assert len(state._db.get_micro_bars("BTC/USDT")) >= 1

    # Background market tick continues updating signals while keeping strategies paused
    state._engine.on_market_tick(
        state._prices,
        state._changes_24h,
        exchange=ex,  # type: ignore[arg-type]
        is_sandbox=False,
    )
    assert all(s.status == "paused" for s in state._engine.strategies)
    assert strat.signal_summary != ""


def test_live_manual_cancel_works_when_sandbox_false() -> None:
    class _CancelLiveEx:
        def __init__(self) -> None:
            self.canceled: list[tuple[str, str]] = []

        def fetch_open_orders(
            self, sym: str | None = None, **kwargs: object
        ) -> list[dict[str, object]]:
            return []

        def cancel_order(
            self, oid: str, sym: str, params: dict[str, object] | None = None
        ) -> dict[str, object]:
            self.canceled.append((oid, sym))
            return {"id": oid, "status": "canceled"}

    state = _demo_state()
    ex = _CancelLiveEx()
    state._mode = "live"
    state._sandbox = False
    state._market_type = "future"
    state._exchange = ex  # type: ignore[assignment]
    assert state.cancel_open_order("ord-live-1", "ETH/USDT") is True
    assert ("ord-live-1", "ETH/USDT:USDT") in ex.canceled


def test_tg_notifications_only_fire_on_confirmed_fills_with_cost_breakdown() -> None:
    from quant.web.live_engine import ExchangeFill, LiveLogRecord
    from quant.web.risk_notify import RiskConfig

    state = _demo_state()
    state._risk_guard.update_config(
        RiskConfig(notify_trades=True, webhook_url="tg://123456:tok/999")
    )
    sent: list[dict[str, object]] = []
    state._notifier.notify_async = lambda cfg, **kw: sent.append(kw)  # type: ignore[method-assign]

    # 1. Resting live order (status="FILLED", fill_confirmed=False) MUST NOT trigger TG alert
    strat = next(s for s in state._engine.strategies if s.id == "breakout-btc")
    strat.status = "running"
    open_rec = LiveLogRecord(
        timestamp="01-01 12:00:00",
        strategy_id=strat.id,
        strategy_name=strat.name,
        symbol="BTC/USDT",
        side="BUY",
        price=60000.0,
        signal_price=60000.0,
        qty=0.1,
        notional_usdt=6000.0,
        fee=3.0,
        fee_rate_pct=0.05,
        slippage_usdt=0.9,
        slippage_bps=1.5,
        realized_pnl=None,
        order_type="LIMIT (Post-Only)",
        status="FILLED",
        order_id="oid-open-1",
        trade_action="OPEN",
    )
    strat.leg_entry_fee["BTC/USDT"] = 3.0
    strat.leg_entry_slip["BTC/USDT"] = 0.9
    state._engine._record_log_locked(open_rec)
    assert sent == []

    # 2. Partial fill MUST NOT notify
    assert (
        state._engine.apply_exchange_fill(
            ExchangeFill(
                symbol="BTC/USDT",
                side="BUY",
                avg_price=60010.0,
                filled_qty=0.05,
                fee_usdt=0.6,
                is_maker=True,
                is_partial=True,
                order_id="oid-open-1",
            )
        )
        is True
    )
    assert sent == []

    # 3. Terminal confirmed fill notifies TG once for OPEN
    assert (
        state._engine.apply_exchange_fill(
            ExchangeFill(
                symbol="BTC/USDT",
                side="BUY",
                avg_price=60005.0,
                filled_qty=0.1,
                fee_usdt=1.2,
                is_maker=True,
                is_partial=False,
                order_id="oid-open-1",
            )
        )
        is True
    )
    assert len(sent) == 1
    assert "建仓" in str(sent[0]["title"])
    assert "手续费" in str(sent[0]["message"])

    # 4. Resting close skips notify; confirmed close fires once with PnL & cost breakdown
    close_rec = LiveLogRecord(
        timestamp="01-01 12:30:00",
        strategy_id=strat.id,
        strategy_name=strat.name,
        symbol="BTC/USDT",
        side="SELL",
        price=61000.0,
        signal_price=61000.0,
        qty=0.1,
        notional_usdt=6100.0,
        fee=3.05,
        fee_rate_pct=0.05,
        slippage_usdt=0.9,
        slippage_bps=1.5,
        realized_pnl=96.45,
        order_type="LIMIT (Post-Only)",
        status="FILLED",
        order_id="oid-close-1",
        closed_qty=0.1,
        trade_action="CLOSE",
        funding_pnl=-1.25,
        entry_fee=float(strat.leg_entry_fee.get("BTC/USDT", 1.2)),
        entry_slippage_usdt=float(strat.leg_entry_slip.get("BTC/USDT", 0.5)),
    )
    state._engine._record_log_locked(close_rec)
    assert len(sent) == 1
    assert (
        state._engine.apply_exchange_fill(
            ExchangeFill(
                symbol="BTC/USDT",
                side="SELL",
                avg_price=61005.0,
                filled_qty=0.1,
                fee_usdt=1.22,
                is_maker=True,
                is_partial=False,
                order_id="oid-close-1",
            )
        )
        is True
    )
    assert len(sent) == 2
    close_msg = str(sent[1]["message"])
    assert "平仓" in str(sent[1]["title"])
    assert "价差" in close_msg
    assert "手续费" in close_msg
    assert "滑点损耗" in close_msg
    assert "资金费率" in close_msg
    assert "-1.25U" in close_msg

    # Duplicate fill event does not double-notify
    assert (
        state._engine.apply_exchange_fill(
            ExchangeFill(
                symbol="BTC/USDT",
                side="SELL",
                avg_price=61005.0,
                filled_qty=0.1,
                fee_usdt=1.22,
                is_maker=True,
                is_partial=False,
                order_id="oid-close-1",
            )
        )
        is False
    )
    assert len(sent) == 2


def test_futures_pro_skips_sub_dust_open_and_upgrades_sub_dust_reduce_to_exit() -> None:
    class _SpyExchange:
        def __init__(self) -> None:
            self.orders: list[tuple[str, str, str, float, object]] = []

        def create_order(
            self,
            sym: str,
            order_type: str,
            side: str,
            amount: float,
            price: float | None = None,
            params: dict[str, object] | None = None,
        ) -> dict[str, object]:
            self.orders.append((sym, order_type, side, amount, params))
            return {
                "id": f"ord-{len(self.orders)}",
                "status": "closed",
                "average": 1.0,
                "filled": amount,
                "fee": {"cost": amount * 0.0002},
            }

        def fetch_open_orders(
            self, sym: str | None = None, **kwargs: object
        ) -> list[dict[str, object]]:
            return []

    prices = {sym: 1.0 for sym in DEFAULT_SYMBOLS}
    chgs = {sym: 0.0 for sym in DEFAULT_SYMBOLS}
    engine = LiveStrategyEngine(DEFAULT_SYMBOLS)
    engine.use_maker_orders = False
    engine.hard_stop_enabled = False
    ex = _SpyExchange()
    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    pro.status = "running"
    pro.allocated_capital = 100.0

    # 1. Sub-dust opening target (-0.09 -> $9 < $10 DUST_NOTIONAL_USD) MUST NOT send or log
    engine.on_market_tick(
        prices,
        chgs,
        futures_pro_targets={"APT/USDT": -0.09},
        exchange=ex,  # type: ignore[arg-type]
        is_sandbox=False,
    )
    assert ex.orders == []
    assert list(engine.logs) == []
    assert "APT/USDT" not in pro.pro_legs

    # 2. Above-dust target (-0.15 -> $15) opens cleanly and records OPEN
    pro.last_trade_mono = 0.0
    engine.on_market_tick(
        prices,
        chgs,
        futures_pro_targets={"APT/USDT": -0.15},
        exchange=ex,  # type: ignore[arg-type]
        is_sandbox=False,
    )
    assert "APT/USDT" in pro.pro_legs
    assert engine.logs[0].trade_action == "OPEN"
    assert len(ex.orders) == 1

    # 3. Partial reduce leaving < $10 (-0.07 -> $7 remaining) upgrades to full CLOSE
    pro.last_trade_mono = 0.0
    engine.on_market_tick(
        prices,
        chgs,
        futures_pro_targets={"APT/USDT": -0.07},
        exchange=ex,  # type: ignore[arg-type]
        is_sandbox=False,
    )
    assert "APT/USDT" not in pro.pro_legs
    assert engine.logs[0].trade_action == "CLOSE"
    assert abs(engine.logs[0].closed_qty - 15.0) < 0.05


def test_tg_close_notification_formats_small_fees_without_zero_truncation() -> None:
    from quant.web.live_engine import ExchangeFill, LiveLogRecord
    from quant.web.risk_notify import RiskConfig

    state = _demo_state()
    state._risk_guard.update_config(
        RiskConfig(notify_trades=True, webhook_url="tg://123456:tok/999")
    )
    sent: list[dict[str, object]] = []
    state._notifier.notify_async = lambda cfg, **kw: sent.append(kw)  # type: ignore[method-assign]

    strat = next(s for s in state._engine.strategies if s.id == "futures-pro-v4")
    strat.status = "running"
    rec = LiveLogRecord(
        timestamp="01-01 12:30:00",
        strategy_id=strat.id,
        strategy_name=strat.name,
        symbol="APT/USDT",
        side="BUY",
        price=0.3729,
        signal_price=0.3729,
        qty=24.3188,
        notional_usdt=9.07,
        fee=0.0018,
        fee_rate_pct=0.02,
        slippage_usdt=0.0009,
        slippage_bps=1.0,
        realized_pnl=0.0102,
        order_type="LIMIT (Post-Only)",
        status="FILLED",
        order_id="oid-small-1",
        closed_qty=24.3188,
        trade_action="CLOSE",
        funding_pnl=-0.0025,
        entry_fee=0.0018,
        entry_slippage_usdt=0.0009,
    )
    state._engine._record_log_locked(rec)
    assert (
        state._engine.apply_exchange_fill(
            ExchangeFill(
                symbol="APT/USDT",
                side="BUY",
                avg_price=0.3729,
                filled_qty=24.3188,
                fee_usdt=0.0018,
                is_maker=True,
                is_partial=False,
                order_id="oid-small-1",
            )
        )
        is True
    )
    assert len(sent) == 1
    msg = str(sent[0]["message"])
    assert "0.0036" in msg
    assert "0.0018" in msg
    assert "-0.0025U" in msg
    assert "+0.0120U" in msg


def test_flatten_positions_only_keeps_strategies_running() -> None:
    class _FlattenOnlyExchange:
        def __init__(self) -> None:
            self.orders: list[tuple[str, str, str, float, object]] = []
            self.canceled: list[str] = []
            self.open_regular: list[dict[str, object]] = [
                {
                    "id": "ord-r1",
                    "symbol": "ETH/USDT:USDT",
                    "side": "buy",
                    "type": "limit",
                    "price": 1900.0,
                    "amount": 0.1,
                    "status": "open",
                }
            ]
            self.positions: list[dict[str, object]] = [
                {
                    "symbol": "BTC/USDT:USDT",
                    "contracts": 0.05,
                    "side": "long",
                    "entryPrice": 60000.0,
                    "markPrice": 60500.0,
                }
            ]

        def fetch_positions(self) -> list[dict[str, object]]:
            return list(self.positions)

        def fetch_open_orders(
            self,
            sym: str | None = None,
            since: int | None = None,
            limit: int | None = None,
            params: dict[str, object] | None = None,
        ) -> list[dict[str, object]]:
            if params and params.get("stop"):
                return []
            if sym is None:
                return list(self.open_regular)
            return [o for o in self.open_regular if o["symbol"] == sym]

        def cancel_order(
            self, oid: str, sym: str, params: dict[str, object] | None = None
        ) -> dict[str, object]:
            self.canceled.append(oid)
            self.open_regular = [o for o in self.open_regular if o["id"] != oid]
            return {"id": oid, "status": "canceled"}

        def create_order(
            self,
            sym: str,
            order_type: str,
            side: str,
            amount: float,
            price: float | None = None,
            params: dict[str, object] | None = None,
        ) -> dict[str, object]:
            self.orders.append((sym, order_type, side, amount, params))
            self.positions = []
            return {"id": f"flt-{len(self.orders)}", "status": "closed", "average": 60500.0}

    state = _demo_state()
    ex = _FlattenOnlyExchange()
    state._mode = "live"
    state._sandbox = False
    state._market_type = "future"
    state._exchange = ex  # type: ignore[assignment]

    run_s = next(s for s in state._engine.strategies if s.id == "breakout-btc")
    paused_s = next(s for s in state._engine.strategies if s.id == "grid-eth")
    run_s.status = "running"
    run_s.pos_symbol = "BTC/USDT"
    run_s.pos_side = 1
    run_s.pos_qty = 0.05
    run_s.entry_price = 60000.0
    run_s.realized_pnl = 18.0
    paused_s.status = "paused"

    client = TestClient(create_app(state))
    res = client.post("/api/positions/flatten")
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert run_s.pos_side == 0 and run_s.pos_qty == 0.0
    assert run_s.status == "running"
    assert paused_s.status == "paused"
    assert any(o[0] == "BTC/USDT:USDT" and o[2] == "sell" for o in ex.orders)
    assert ex.open_regular == []
    assert run_s.realized_pnl != 0.0


def test_close_all_and_reset_preserves_settings_and_background_collection_data(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "selective_reset.db"
    state = DashboardState(
        seed=1,
        enable_public_market_fetch=False,
        database_url=f"sqlite:///{db_file}",
        auto_load_saved=False,
    )
    state._db.set_setting("custom_api_key_keep", {"k": "v"})
    state._db.record_equity("2026-12-05T00:00:00Z", 10_000.0, 12.0, 1.5)
    state._db.record_trade(
        strategy_id="breakout-btc",
        strategy_name="BTC Breakout",
        symbol="BTC/USDT",
        side="BUY",
        price=60000.0,
        signal_price=60000.0,
        qty=0.1,
        notional_usdt=6000.0,
        fee=3.0,
        slippage_bps=1.0,
        realized_pnl=25.0,
        order_type="MARKET",
    )
    state._db.upsert_micro_bars(
        [
            {
                "symbol": "BTC/USDT",
                "ts_ms": 1_700_000_000_000,
                "open": 60000.0,
                "high": 60100.0,
                "low": 59900.0,
                "close": 60050.0,
            }
        ]
    )
    state._db.record_signal(
        ts_ms=1_700_000_000_000,
        symbol="BTC/USDT",
        source="whale-radar",
        direction=1,
        score=80.0,
        features={"cvd": 1.0},
        atr=100.0,
    )
    state._db.record_maker_attempt(
        {
            "ts": 1_700_000_000.0,
            "symbol": "BTC/USDT:USDT",
            "side": "buy",
            "price": 60000.0,
            "qty": 0.01,
            "outcome": "filled",
            "filled_qty": 0.01,
            "timeout_sec": 20.0,
        }
    )

    client = TestClient(create_app(state))
    res = client.post("/api/reset")
    assert res.status_code == 200
    assert res.json()["ok"] is True

    # Equity & trades cleared; settings + background collection tables preserved
    assert state._db.get_equity_history("demo") == []
    assert state._db.get_strategy_analytics() == []
    assert state._db.get_setting("custom_api_key_keep") == {"k": "v"}
    assert len(state._db.get_micro_bars("BTC/USDT")) == 1
    assert len(state._db.get_signal_ledger()) == 1
    assert len(state._db.get_maker_attempts()) == 1


def test_strategy_enabled_toggle_hides_pauses_flattens_and_persists() -> None:
    state = _demo_state()
    pro = next(s for s in state._engine.strategies if s.id == "futures-pro-v4")
    pro.status = "running"
    pro.pro_legs["BTC/USDT"] = (0.1, 60000.0)

    client = TestClient(create_app(state))
    r_dis = client.post(
        "/api/strategies/futures-pro-v4/enabled", json={"enabled": False}
    )
    assert r_dis.status_code == 200
    body_dis = r_dis.json()
    assert body_dis["enabled"] is False
    assert body_dis["status"] == "paused"
    assert not pro.pro_legs

    # Bulk start must skip disabled strategies even when allocation_pct > 0
    r_all = client.post("/api/strategies/all/start")
    assert r_all.status_code == 200
    pro_row = next(s for s in r_all.json() if s["id"] == "futures-pro-v4")
    assert pro_row["enabled"] is False
    assert pro_row["status"] == "paused"

    # Persistence across export/import
    exported = state._engine.export_state()
    engine2 = LiveStrategyEngine(DEFAULT_SYMBOLS)
    engine2.import_state(exported)
    pro2 = next(s for s in engine2.strategies if s.id == "futures-pro-v4")
    assert pro2.enabled is False

    # Re-enable restores visibility in enabled state
    r_en = client.post(
        "/api/strategies/futures-pro-v4/enabled", json={"enabled": True}
    )
    assert r_en.status_code == 200
    assert r_en.json()["enabled"] is True
