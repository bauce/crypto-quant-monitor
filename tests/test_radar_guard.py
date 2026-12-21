"""Tests for Radar + Manual Position Bodyguard & Guard-Only Mode."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from quant.web.live_engine import LiveStrategyEngine
from quant.web.radar_guard import (
    PositionRuleOverride,
    PriceAlertRule,
    RadarGuardConfig,
    RadarGuardEngine,
)
from quant.web.risk_notify import RiskConfig
from quant.web.server import create_app
from quant.web.state import DashboardState, PositionItem


class _FakeExchange:
    def __init__(self, positions: list[dict[str, object]] | None = None) -> None:
        self.positions = list(positions or [])
        self.orders: list[dict[str, object]] = []

    def fetch_positions(self) -> list[dict[str, object]]:
        return list(self.positions)

    def amount_to_precision(self, _sym: str, qty: float) -> str:
        return f"{qty:.4f}"

    def create_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        amount: float,
        price: float | None = None,
        params: dict[str, object] | None = None,
    ) -> dict[str, object]:
        rec = {
            "id": f"ord-{len(self.orders) + 1}",
            "symbol": symbol,
            "type": order_type,
            "side": side,
            "amount": amount,
            "price": price,
            "params": dict(params or {}),
        }
        self.orders.append(rec)
        return rec


def _make_state(tmp_path: Path, *, auto_load_saved: bool = False) -> DashboardState:
    return DashboardState(
        database_url=f"sqlite:///{tmp_path / 'rg_test.db'}",
        enable_ws_feed=False,
        enable_public_market_fetch=False,
        enable_background_worker=False,
        auto_load_saved=auto_load_saved,
    )


def _sample_bars(
    closes: list[float],
    *,
    liq_sell: float = 0.0,
    big_buy: float = 0.0,
    cvd: float = 0.0,
) -> list[dict[str, float]]:
    bars = []
    for i, c in enumerate(closes):
        bars.append(
            {
                "close": c,
                "liq_buy_usd": 0.0,
                "liq_sell_usd": liq_sell if i == len(closes) - 1 else 0.0,
                "big_buy_usd": big_buy if i == len(closes) - 1 else 0.0,
                "big_sell_usd": 0.0,
                "cvd_usd": cvd if i == len(closes) - 1 else 0.0,
            }
        )
    return bars


# ---------------------------------------------------------------------------
# Module 1: Guard-Only Mode
# ---------------------------------------------------------------------------


def test_guard_only_mode_pauses_without_flatten_blocks_starts_and_skips_reconcile(
    tmp_path: Path,
) -> None:
    st = _make_state(tmp_path)
    ex = _FakeExchange(
        positions=[
            {
                "symbol": "SOL/USDT:USDT",
                "side": "long",
                "contracts": 2.0,
                "entryPrice": 100.0,
                "markPrice": 101.0,
                "leverage": 3,
                "unrealizedPnl": 2.0,
            }
        ]
    )
    st._mode = "live"
    st._market_type = "future"
    st._exchange = ex  # type: ignore[assignment]

    # Start a strategy first
    st.toggle_strategy("macro-trend-majors")
    strat = next(s for s in st._engine.strategies if s.id == "macro-trend-majors")
    assert strat.status == "running"

    # Enable guard-only mode: pauses running strategy WITHOUT closing exchange position
    snap = st.set_guard_only_mode(True)
    assert snap["config"]["guard_only_mode"] is True  # type: ignore[index]
    assert strat.status == "paused"
    assert st._engine.guard_only_mode is True
    assert ex.orders == []

    # Starting strategies is blocked
    with pytest.raises(ValueError, match="辅助盯盘模式"):
        st.toggle_strategy("macro-trend-majors")
    with pytest.raises(ValueError, match="辅助盯盘模式"):
        st.set_all_strategies(True)
    with pytest.raises(ValueError, match="辅助盯盘模式"):
        st.set_all_aggressive(True)

    # Reconcile skips repair and does NOT close manual exchange position as orphan
    manual_pos = [
        PositionItem(
            symbol="SOL/USDT",
            side="LONG",
            contracts=2.0,
            entry_price=100.0,
            mark_price=101.0,
            liquidation_price=50.0,
            leverage=3,
            unrealized_pnl=2.0,
            margin_usdt=67.0,
        )
    ]
    rep = st._run_reconcile(manual_pos, repair=True)
    assert rep.status == "OK"
    assert rep.mismatches == 0
    assert "辅助盯盘模式" in rep.summary
    assert ex.orders == []

    rep_now = st.reconcile_now(repair=True)
    assert rep_now.status == "OK"
    assert ex.orders == []

    # Config persists across restart
    st2 = _make_state(tmp_path, auto_load_saved=True)
    assert st2._radar_guard.get_config().guard_only_mode is True
    assert st2._engine.guard_only_mode is True


def test_live_engine_sends_zero_orders_when_guard_only_mode_enabled() -> None:
    eng = LiveStrategyEngine(["BTC/USDT", "SOL/USDT"])
    eng.testnet_order_enabled = True
    eng.guard_only_mode = True
    ex = _FakeExchange()

    s = next(x for x in eng.strategies if x.id == "macro-trend-majors")
    s.enabled = True
    s.status = "running"
    s.allocated_capital = 500.0
    s.allocation_pct = 50.0

    eng.on_market_tick(
        {"BTC/USDT": 50000.0, "SOL/USDT": 100.0},
        {"BTC/USDT": 2.0, "SOL/USDT": 2.0},
        macro_trend_targets={"BTC/USDT": 0.5, "SOL/USDT": 0.5},
        macro_trend_meta={"reason": "ok", "bars": 5000, "required_bars": 1081},
        exchange=ex,  # type: ignore[arg-type]
    )
    assert ex.orders == []


# ---------------------------------------------------------------------------
# Module 2: Market Anomaly Radar & Custom Price Alerts
# ---------------------------------------------------------------------------


def test_radar_spike_liq_cvd_funding_and_cooldown() -> None:
    cfg = RadarGuardConfig(
        watch_symbols=["BTC/USDT"],
        cooldown_sec=900,
        spike_5m_pct=1.5,
        liq_5m_usd=500_000.0,
        cvd_big_flow_usd=300_000.0,
        funding_abs_pct=0.03,
        funding_mins_window=60.0,
    )
    eng = RadarGuardEngine(cfg)
    bars = _sample_bars(
        [100.0, 100.0, 100.0, 100.0, 100.0, 102.0],  # +2.0% 5m spike
        liq_sell=750_000.0,
        big_buy=400_000.0,
        cvd=350_000.0,
    )
    ev1, changed1 = eng.evaluate_radar(
        now_mono=1000.0,
        prices={"BTC/USDT": 102.0},
        funding_rates_pct={"BTC/USDT": 0.04},
        micro_bars_by_sym={"BTC/USDT": bars},
        mins_to_funding=30.0,
    )
    cats1 = {e.category for e in ev1}
    assert changed1 is False
    assert cats1 == {"spike", "liq", "cvd", "funding"}

    # Second tick inside cooldown emits zero duplicates
    ev2, _ = eng.evaluate_radar(
        now_mono=1100.0,
        prices={"BTC/USDT": 102.5},
        funding_rates_pct={"BTC/USDT": 0.04},
        micro_bars_by_sym={"BTC/USDT": bars},
        mins_to_funding=28.0,
    )
    assert ev2 == []

    # After cooldown expires (900s for spike/liq/cvd; 1800s for funding)
    ev3, _ = eng.evaluate_radar(
        now_mono=2000.0,
        prices={"BTC/USDT": 102.0},
        funding_rates_pct={"BTC/USDT": 0.04},
        micro_bars_by_sym={"BTC/USDT": bars},
        mins_to_funding=10.0,
    )
    assert {e.category for e in ev3} == {"spike", "liq", "cvd"}

    # Extreme funding >= 2x triggers even outside mins window
    eng2 = RadarGuardEngine(cfg)
    ev4, _ = eng2.evaluate_radar(
        now_mono=100.0,
        prices={"BTC/USDT": 100.0},
        funding_rates_pct={"BTC/USDT": -0.07},
        mins_to_funding=300.0,
    )
    assert [e.category for e in ev4] == ["funding"]


def test_price_alert_one_shot_and_webhook_notification(tmp_path: Path) -> None:
    st = _make_state(tmp_path)
    st.update_risk_config(
        RiskConfig(
            enabled=True,
            notify_alerts=True,
            webhook_url="https://example.com/hook",
        )
    )
    st._notifier.notify_async = MagicMock()  # type: ignore[method-assign]

    st.add_radar_price_alert(
        PriceAlertRule(symbol="sol", direction="above", target_price=150.0, note="突破")
    )
    st._prices["SOL/USDT"] = 149.0
    st._evaluate_radar_and_bodyguard(positions=[])
    assert st._notifier.notify_async.call_count == 0

    st._prices["SOL/USDT"] = 151.0
    st._evaluate_radar_and_bodyguard(positions=[])
    assert st._notifier.notify_async.call_count == 1
    alerts = st._radar_guard.get_config().price_alerts
    assert alerts[0].enabled is False
    assert alerts[0].triggered_at != ""

    # One-shot stays disabled and does not re-fire
    st._prices["SOL/USDT"] = 155.0
    st._evaluate_radar_and_bodyguard(positions=[])
    assert st._notifier.notify_async.call_count == 1

    # Persisted to DB
    st2 = _make_state(tmp_path, auto_load_saved=True)
    assert st2._radar_guard.get_config().price_alerts[0].enabled is False


# ---------------------------------------------------------------------------
# Module 3: Manual Position Bodyguard (Configurable Setting)
# ---------------------------------------------------------------------------


def test_bodyguard_default_alert_only_sends_zero_orders() -> None:
    eng = RadarGuardEngine(
        RadarGuardConfig(
            bodyguard_enabled=True,
            bodyguard_auto_close=False,  # default
            hard_stop_loss_usd=12.0,
            hard_stop_loss_pct=1.5,
            take_profit_pct=2.5,
            trailing_activate_pct=1.2,
            trailing_callback_pct=0.4,
            daily_loss_limit_usd=30.0,
        )
    )
    # Breaches hard SL USD (-15 <= -12) AND daily loss (-35 <= -30)
    pos = PositionItem(
        symbol="ETH/USDT",
        side="LONG",
        contracts=0.5,
        entry_price=2000.0,
        mark_price=1970.0,
        liquidation_price=1000.0,
        leverage=3,
        unrealized_pnl=-15.0,
        margin_usdt=333.0,
    )
    statuses, events, close_reqs = eng.evaluate_positions(
        100.0, [pos], daily_pnl_usd=-35.0, today_ymd="2026-12-21"
    )
    assert close_reqs == []
    assert statuses[0].status == "alert_triggered"
    assert statuses[0].auto_close_effective is False
    cats = {e.category for e in events}
    assert "bodyguard_alert" in cats
    assert "daily_loss" in cats

    # Daily loss fires only once per day
    _, events2, _ = eng.evaluate_positions(
        105.0, [pos], daily_pnl_usd=-40.0, today_ymd="2026-12-21"
    )
    assert "daily_loss" not in {e.category for e in events2}


def test_bodyguard_opt_in_auto_close_trailing_and_override(tmp_path: Path) -> None:
    st = _make_state(tmp_path)
    ex = _FakeExchange(
        positions=[
            {
                "symbol": "SOL/USDT:USDT",
                "side": "long",
                "contracts": 2.0,
                "entryPrice": 100.0,
                "markPrice": 101.0,
                "leverage": 3,
                "unrealizedPnl": 2.0,
            }
        ]
    )
    st._mode = "live"
    st._market_type = "future"
    st._exchange = ex  # type: ignore[assignment]

    # Global alert-only, but enable auto_close override specifically for SOL/USDT
    st.set_bodyguard_position_override(
        "SOL/USDT",
        PositionRuleOverride(
            trailing_activate_pct=1.2,
            trailing_callback_pct=0.4,
            auto_close=True,
        ),
    )

    def _pos(mark: float) -> PositionItem:
        return PositionItem(
            symbol="SOL/USDT",
            side="LONG",
            contracts=2.0,
            entry_price=100.0,
            mark_price=mark,
            liquidation_price=50.0,
            leverage=3,
            unrealized_pnl=(mark - 100.0) * 2.0,
            margin_usdt=66.0,
        )

    # Arm trailing at +1.5%
    st._evaluate_radar_and_bodyguard(positions=[_pos(101.5)])
    assert ex.orders == []
    gp = st.get_radar_guard_snapshot()["guarded_positions"][0]  # type: ignore[index]
    assert gp["trailing_armed"] is True
    assert gp["auto_close_effective"] is True

    # Pullback to +1.0% (retrace 0.5% >= 0.4% callback) -> reduceOnly close!
    st._evaluate_radar_and_bodyguard(positions=[_pos(101.0)])
    assert len(ex.orders) == 1
    assert ex.orders[0]["side"] == "sell"
    assert ex.orders[0]["params"] == {"reduceOnly": True}


# ---------------------------------------------------------------------------
# API Endpoints & Frontend Presence
# ---------------------------------------------------------------------------


def test_radar_guard_api_endpoints_and_html_presence(tmp_path: Path) -> None:
    st = _make_state(tmp_path)
    ex = _FakeExchange(
        positions=[
            {
                "symbol": "BNB/USDT:USDT",
                "side": "short",
                "contracts": 0.5,
                "entryPrice": 500.0,
                "markPrice": 495.0,
                "leverage": 3,
                "unrealizedPnl": 2.5,
            }
        ]
    )
    st._mode = "live"
    st._market_type = "future"
    st._exchange = ex  # type: ignore[assignment]

    client = TestClient(create_app(state=st))

    r0 = client.get("/api/radar-guard")
    assert r0.status_code == 200
    assert r0.json()["config"]["guard_only_mode"] is False
    assert r0.json()["config"]["bodyguard_auto_close"] is False

    # Enable guard-only mode via API
    r_mode = client.post("/api/radar-guard/mode", json={"guard_only_mode": True})
    assert r_mode.status_code == 200
    assert r_mode.json()["config"]["guard_only_mode"] is True

    # Toggle strategy start -> HTTP 409
    r_tog = client.post("/api/strategies/macro-trend-majors/toggle")
    assert r_tog.status_code == 409

    # Add & delete price alert
    r_add = client.post(
        "/api/radar-guard/price-alerts",
        json={"symbol": "BTC", "direction": "below", "target_price": 80000, "note": "低吸"},
    )
    assert r_add.status_code == 200
    rule_id = r_add.json()["config"]["price_alerts"][0]["id"]
    r_del = client.delete(f"/api/radar-guard/price-alerts/{rule_id}")
    assert r_del.status_code == 200
    assert r_del.json()["config"]["price_alerts"] == []

    # Manual one-click close sends strictly reduceOnly buy to close short
    r_close = client.post("/api/radar-guard/close-position", json={"symbol": "BNB/USDT"})
    assert r_close.status_code == 200
    assert r_close.json()["ok"] is True
    assert ex.orders[-1]["side"] == "buy"
    assert ex.orders[-1]["params"] == {"reduceOnly": True}

    # Clear events
    r_clr = client.post("/api/radar-guard/events/clear")
    assert r_clr.status_code == 200
    assert r_clr.json()["events"] == []

    # Verify index.html contains required UI hooks
    html = (
        Path(__file__).resolve().parent.parent
        / "src"
        / "quant"
        / "web"
        / "static"
        / "index.html"
    ).read_text(encoding="utf-8")
    for marker in (
        'id="radar-guard-section"',
        'id="settings-tab-radar"',
        'id="rg-close-dialog"',
        'id="rg-override-dialog"',
    ):
        assert marker in html
