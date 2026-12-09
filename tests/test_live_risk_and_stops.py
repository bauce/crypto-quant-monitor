"""Tests for live Chandelier stops, active alerts, and tiered account risk breaker."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from quant.strategies.futures_pro import (
    FuturesProConfig,
    _chandelier_direction_with_stops,
    compute_live_chandelier_stops,
)
from quant.web.live_engine import LiveStrategyEngine
from quant.web.reconciler import PositionReconciler
from quant.web.risk_notify import AccountRiskGuard, RiskConfig
from quant.web.server import create_app
from quant.web.state import DEFAULT_SYMBOLS, DashboardState, PositionItem


def _make_state(tmp_path: Path, name: str = "risk_stops.db") -> DashboardState:
    tmp_path.mkdir(parents=True, exist_ok=True)
    return DashboardState(
        seed=19,
        enable_public_market_fetch=False,
        database_url=f"sqlite:///{tmp_path / name}",
        auto_load_saved=False,
        enable_background_worker=False,
        enable_ws_feed=False,
    )


def _trend_ohlcv(n_bars: int = 120) -> dict[str, pd.DataFrame]:
    idx = pd.date_range("2026-01-01", periods=n_bars, freq="1h", tz="UTC")
    # Quiet sideways base then strong uptrend in BTC, downtrend in ETH
    btc_close = np.concatenate([
        np.full(50, 100.0),
        np.linspace(100.0, 140.0, n_bars - 50),
    ])
    eth_close = np.concatenate([
        np.full(50, 100.0),
        np.linspace(100.0, 65.0, n_bars - 50),
    ])
    out: dict[str, pd.DataFrame] = {}
    for sym, c in (("BTC", btc_close), ("ETH", eth_close)):
        o = np.concatenate([[c[0]], c[:-1]])
        h = np.maximum(o, c) + 0.1
        lo = np.minimum(o, c) - 0.1
        out[sym] = pd.DataFrame(
            {"open": o, "high": h, "low": lo, "close": c, "volume": 1000.0},
            index=idx,
        )
    return out


def test_compute_live_chandelier_stops_causal_and_parity() -> None:
    cfg = FuturesProConfig(donchian_window=24, atr_window=10, atr_mult=3.0)
    ohlcv = _trend_ohlcv(120)

    # Prefix invariance: stops computed on first 100 bars match bar t=100 stop in full series
    ohlcv_prefix = {c: df.iloc[:100].copy() for c, df in ohlcv.items()}
    prefix_stops = compute_live_chandelier_stops(ohlcv_prefix, cfg)
    assert "long" in prefix_stops["BTC"]
    assert "short" in prefix_stops["ETH"]

    # Mutate bars >= 100 violently; prefix result must stay identical
    ohlcv_mut = {c: df.copy() for c, df in ohlcv.items()}
    ohlcv_mut["BTC"].iloc[100:, :] = 999.0
    prefix_stops_mut = compute_live_chandelier_stops(
        {c: df.iloc[:100].copy() for c, df in ohlcv_mut.items()},
        cfg,
    )
    assert prefix_stops_mut == prefix_stops

    # Parity with _chandelier_direction_with_stops at index t=100 (uses data up to t=99)
    _, hist_stops = _chandelier_direction_with_stops(ohlcv, cfg)
    assert prefix_stops["BTC"]["long"] == pytest.approx(
        float(hist_stops["BTC"]["long"].iloc[100]),
        rel=1e-9,
    )
    assert prefix_stops["ETH"]["short"] == pytest.approx(
        float(hist_stops["ETH"]["short"].iloc[100]),
        rel=1e-9,
    )
    assert compute_live_chandelier_stops({}) == {}


def test_live_engine_chandelier_stop_executes_market_exit_and_cooldown() -> None:
    engine = LiveStrategyEngine(DEFAULT_SYMBOLS)
    engine.use_maker_orders = True  # Must override Post-Only to immediate market on stop
    engine.risk_halted = True  # Soft-halted: stops must still be allowed to exit!

    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    pro.status = "running"
    pro.allocated_capital = 10_000.0
    pro.pro_legs["BTC/USDT"] = (0.5, 60_000.0)
    pro.last_trade_mono = time.monotonic()  # Inside 300s rebalance throttle window

    prices = {sym: 100.0 for sym in DEFAULT_SYMBOLS}
    prices["BTC/USDT"] = 56_500.0  # Crosses Chandelier stop 57,000 (far above 18% hard stop 49,200)
    changes = {sym: 0.0 for sym in DEFAULT_SYMBOLS}

    engine.on_market_tick(
        prices,
        changes,
        futures_pro_targets={"BTC/USDT": 0.40},  # Target still bullish; stop overrides
        futures_pro_stops={"BTC/USDT": {"long": 57_000.0}},
    )

    assert "BTC/USDT" not in pro.pro_legs
    cd = pro.pro_stop_cooldowns.get("BTC/USDT")
    assert cd is not None
    assert cd[0] == 1
    assert cd[1] > time.monotonic() + 11.5 * 3600.0
    assert engine._logs and "吊灯止损" in engine._logs[0].order_type

    # Immediate next tick past 300s throttle must NOT re-enter long while cooldown is active
    pro.last_trade_mono = 0.0
    prices["BTC/USDT"] = 58_000.0
    engine.risk_halted = False
    engine.on_market_tick(
        prices,
        changes,
        futures_pro_targets={"BTC/USDT": 0.40},
        futures_pro_stops={},
    )
    assert "BTC/USDT" not in pro.pro_legs


def test_futures_pro_hard_stop_sets_12h_cooldown() -> None:
    engine = LiveStrategyEngine(DEFAULT_SYMBOLS)
    engine.testnet_order_enabled = True
    engine.use_maker_orders = False

    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    pro.status = "running"
    pro.allocated_capital = 10_000.0
    pro.pro_legs["ETH/USDT"] = (-2.0, 2_000.0)
    pro.last_trade_mono = 0.0

    class _Ex:
        def fetch_open_orders(self, symbol=None):  # type: ignore[no-untyped-def]
            return []

        def create_order(self, sym, order_type, side, amount, price=None, params=None):  # type: ignore[no-untyped-def]
            return {"id": "stop-1", "status": "closed", "filled": float(amount), "average": 2_400.0}

    prices = {sym: 100.0 for sym in DEFAULT_SYMBOLS}
    prices["ETH/USDT"] = 2_400.0  # +20% against short -> exceeds 18% HARD_STOP_PCT
    changes = {sym: 0.0 for sym in DEFAULT_SYMBOLS}

    engine.on_market_tick(
        prices,
        changes,
        futures_pro_targets={"ETH/USDT": -0.30},
        exchange=_Ex(),  # type: ignore[arg-type]
    )
    assert "ETH/USDT" not in pro.pro_legs
    cd = pro.pro_stop_cooldowns.get("ETH/USDT")
    assert cd is not None and cd[0] == -1
    assert cd[1] > time.monotonic() + 11.5 * 3600.0
    assert any("硬止损" in lg.order_type for lg in engine.logs)

    # Brief flat target (0.0) on next tick must NOT erase the 12h cooldown!
    pro.last_trade_mono = 0.0
    engine.on_market_tick(prices, changes, futures_pro_targets={"ETH/USDT": 0.0})
    assert "ETH/USDT" in pro.pro_stop_cooldowns
    engine.on_market_tick(prices, changes, futures_pro_targets={"ETH/USDT": -0.30})
    assert "ETH/USDT" not in pro.pro_legs


def test_dashboard_state_caches_and_exposes_chandelier_stops(tmp_path: Path) -> None:
    state = _make_state(tmp_path)
    raw_ohlcv = _trend_ohlcv(100)
    state._futures_pro_stops = compute_live_chandelier_stops(
        raw_ohlcv,
        FuturesProConfig(donchian_window=24, atr_window=10),
    )
    micro = state.get_micro_snapshot()
    assert "chandelier_stops" in micro
    assert "BTC" in micro["chandelier_stops"]


def test_reconciler_drift_alerts_after_streak_and_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = _make_state(tmp_path)
    state.update_risk_config(
        RiskConfig(
            webhook_url="https://open.feishu.cn/open-apis/bot/v2/hook/test123",
            notify_alerts=True,
        )
    )
    sent: list[dict[str, object]] = []

    def _fake_notify(
        cfg: RiskConfig,
        *,
        event_key: str,
        title: str,
        message: str,
        level: str = "INFO",
        min_interval_sec: float = 0.0,
    ) -> None:
        sent.append({"event_key": event_key, "title": title, "message": message, "level": level})

    monkeypatch.setattr(state._notifier, "notify_async", _fake_notify)

    orphan_pos = [
        PositionItem(
            symbol="SOL/USDT",
            side="LONG",
            contracts=2.5,
            entry_price=100.0,
            mark_price=100.0,
            liquidation_price=0.0,
            leverage=3,
            unrealized_pnl=0.0,
            margin_usdt=83.33,
        )
    ]

    # First DRIFT is debounced (no alert)
    rep1 = state._run_reconcile(orphan_pos, repair=False)
    assert rep1.status == "DRIFT"
    assert sent == []

    # Second consecutive DRIFT triggers active alert
    rep2 = state._run_reconcile(orphan_pos, repair=False)
    assert rep2.status == "DRIFT"
    assert len(sent) == 1
    assert sent[0]["event_key"] == "reconcile:drift"
    assert sent[0]["level"] == "ALERT"

    # Reconcile back to flat sends recovery notice and clears streak
    rep3 = state._run_reconcile([], repair=False)
    assert rep3.status == "OK"
    assert len(sent) == 2
    assert sent[1]["event_key"] == "reconcile:recovered"
    assert sent[1]["level"] == "INFO"


def test_crowding_sustained_degradation_alert_and_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = _make_state(tmp_path)
    state.update_risk_config(
        RiskConfig(
            webhook_url="https://open.feishu.cn/open-apis/bot/v2/hook/test123",
            notify_alerts=True,
        )
    )
    sent: list[dict[str, object]] = []

    def _fake_notify(
        cfg: RiskConfig,
        *,
        event_key: str,
        title: str,
        message: str,
        level: str = "INFO",
        min_interval_sec: float = 0.0,
    ) -> None:
        sent.append({"event_key": event_key, "title": title, "message": message, "level": level})

    monkeypatch.setattr(state._notifier, "notify_async", _fake_notify)

    degraded = {
        "scope": "mkt_all_5m",
        "active": False,
        "reason": "insufficient_majors",
        "majors_used": ["BTC"],
    }
    state._check_crowding_health_alert(degraded, now_mono=1_000.0)
    state._check_crowding_health_alert(degraded, now_mono=5_000.0)  # < 2h
    assert sent == []

    # Beyond 2h threshold -> active alert
    state._check_crowding_health_alert(degraded, now_mono=8_300.0)
    assert len(sent) == 1
    assert sent[0]["event_key"] == "crowding:degraded"
    assert sent[0]["level"] == "ALERT"

    # Recovery -> INFO notification and timer reset
    recovered = {
        "scope": "mkt_all_5m",
        "active": True,
        "reason": "ok",
        "majors_used": ["BTC", "ETH", "SOL", "BNB", "XRP"],
        "mkt_cs_5m": 0.12,
    }
    state._check_crowding_health_alert(recovered, now_mono=9_000.0)
    assert len(sent) == 2
    assert sent[1]["event_key"] == "crowding:recovered"
    assert sent[1]["level"] == "INFO"

    # scope='off' never triggers alerts
    state._check_crowding_health_alert({"scope": "off", "active": False}, now_mono=20_000.0)
    assert len(sent) == 2


def test_tiered_risk_breaker_escalation_and_baseline_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Default thresholds updated for FuturesPro V5 (~50% alloc)
    default_cfg = RiskConfig()
    assert default_cfg.max_daily_loss_pct == 6.0
    assert default_cfg.max_total_dd_pct == 22.0

    state = _make_state(tmp_path)
    sent: list[dict[str, object]] = []

    def _fake_notify(
        cfg: RiskConfig,
        *,
        event_key: str,
        title: str,
        message: str,
        level: str = "INFO",
        min_interval_sec: float = 0.0,
    ) -> None:
        sent.append({"event_key": event_key, "title": title, "message": message})

    monkeypatch.setattr(state._notifier, "notify_async", _fake_notify)

    client = TestClient(create_app(state))
    client.post(
        "/api/risk",
        json={
            "enabled": True,
            "max_daily_loss_pct": 6.0,
            "max_total_dd_pct": 22.0,
            "trip_action": "tiered",
            "auto_pause_on_trip": True,
            "webhook_url": "https://open.feishu.cn/open-apis/bot/v2/hook/test123",
            "notify_alerts": True,
        },
    )
    assert client.post("/api/strategies/breakout-sol/toggle").json()["status"] == "running"

    # Establish $10,000 baseline
    state._risk_guard.evaluate(10_000.0)

    # -7% daily loss: trips SOFT halt (risk_halted=True, strategy keeps running!)
    state._evaluate_risk_and_record(9_300.0, total_fees=1.0)
    assert state._engine.risk_halted is True
    assert state._risk_guard.status().trip_kind == "daily_loss"
    sol = next(s for s in state._engine.strategies if s.id == "breakout-sol")
    assert sol.status == "running"
    assert len(sent) == 1
    assert sent[0]["event_key"] == "risk:circuit_breaker:daily_loss"
    assert "软熔断" in str(sent[0]["message"])

    # -25% total drawdown: escalates to HARD flatten + pause all!
    state._evaluate_risk_and_record(7_500.0, total_fees=2.0)
    assert state._engine.risk_halted is True
    assert state._risk_guard.status().trip_kind == "total_dd"
    assert all(s.status == "paused" for s in state._engine.strategies)
    assert len(sent) == 2
    assert sent[1]["event_key"] == "risk:circuit_breaker:total_dd"
    assert "全平" in str(sent[1]["message"])

    # Reset and verify halt_new_only never flattens on daily_loss or total_dd (only zero_equity)
    client.post("/api/risk/reset")
    guard_soft = AccountRiskGuard(
        RiskConfig(max_daily_loss_pct=6.0, max_total_dd_pct=22.0, trip_action="halt_new_only")
    )
    assert guard_soft.evaluate(10_000.0)[1] is False
    st_dd, tri_dd = guard_soft.evaluate(7_000.0)
    assert tri_dd is True and st_dd.trip_kind == "total_dd"

    # Sync baseline endpoint prevents false drawdown after manual withdrawal
    state._risk_guard.evaluate(10_000.0)
    state._demo_base_equity = 5_000.0
    state._equity_history[-1].equity = 5_000.0
    sync_resp = client.post("/api/risk/sync-baseline")
    assert sync_resp.status_code == 200
    sync_json = sync_resp.json()
    assert sync_json["daily_start_equity"] == pytest.approx(5_000.0)
    assert sync_json["peak_equity"] == pytest.approx(5_000.0)
    assert sync_json["daily_loss_pct"] == 0.0
    assert sync_json["total_dd_pct"] == 0.0


def test_reconciler_never_wipes_inflight_or_recently_completed_async_orders() -> None:
    import threading

    entered = threading.Event()
    release = threading.Event()

    class _BlockingExchange:
        def fetch_open_orders(self, symbol=None):  # type: ignore[no-untyped-def]
            return []

        def create_order(self, sym, order_type, side, amount, price=None, params=None):  # type: ignore[no-untyped-def]
            entered.set()
            release.wait(timeout=5.0)
            return {
                "id": "async-ord-1",
                "status": "closed",
                "filled": float(amount),
                "average": 100.0,
            }

    prices = {sym: 100.0 for sym in DEFAULT_SYMBOLS}
    changes = {sym: 0.0 for sym in DEFAULT_SYMBOLS}
    engine = LiveStrategyEngine(DEFAULT_SYMBOLS)
    engine.testnet_order_enabled = True
    engine.use_maker_orders = False

    cs = next(s for s in engine.strategies if s.id == "cs-neutral-50")
    cs.allocated_capital = 2_000.0
    engine.toggle_strategy("cs-neutral-50", prices)

    targets = {
        "SOL/USDT": 0.05,
        "ETH/USDT": -0.05,
    }
    meta = {"valid_coins": 50, "net_beta": 0.0, "stagger_slots": 3, "rebal_every": 72}
    engine.on_market_tick(
        prices,
        changes,
        cs_neutral_targets=targets,
        cs_neutral_meta=meta,
        exchange=_BlockingExchange(),  # type: ignore[arg-type]
        is_sandbox=True,
    )
    assert entered.wait(timeout=2.0)

    # Even if last_trade_mono is aged out (>120s), in-flight async orders must protect legs
    # in BOTH PositionReconciler and sync_missing_exchange_positions.
    cs.last_trade_mono = 0.0
    inflight = engine.get_inflight_order_symbols(grace_sec=60.0)
    assert "SOL/USDT" in inflight
    assert "ETH/USDT" in inflight

    rec = PositionReconciler()
    r1 = rec.reconcile(engine.strategies, [], prices, open_order_symbols=inflight)
    r2 = rec.reconcile(engine.strategies, [], prices, open_order_symbols=inflight)
    assert r1.drifts == []
    assert r2.confirmed_missing_symbols == []
    assert engine.sync_missing_exchange_positions(["SOL/USDT", "ETH/USDT"], prices) == []
    assert set(cs.pro_legs.keys()) == {"SOL/USDT", "ETH/USDT"}

    # Unblock the exchange order threads and wait for completion
    release.set()
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        with engine._lock:
            if not engine._inflight_orders:
                break
        time.sleep(0.01)

    # Within the 60s post-completion grace window, legs are still protected from wipeout
    cs.last_trade_mono = 0.0
    grace_syms = engine.get_inflight_order_symbols(grace_sec=60.0)
    assert "SOL/USDT" in grace_syms
    assert engine.sync_missing_exchange_positions(["SOL/USDT"], prices) == []
    assert "SOL/USDT" in cs.pro_legs

    # Once aged past the 60s post-completion grace window, genuinely missing legs can sync
    with engine._lock:
        for k in list(engine._recent_order_done_mono.keys()):
            engine._recent_order_done_mono[k] = time.monotonic() - 120.0
    assert "SOL/USDT" not in engine.get_inflight_order_symbols(grace_sec=60.0)
    actions = engine.sync_missing_exchange_positions(["SOL/USDT"], prices)
    assert len(actions) == 1
    assert "SOL/USDT" not in cs.pro_legs
