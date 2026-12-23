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


# ---------------------------------------------------------------------------
# Granular Alert Rules & Account Drawdown Tracking
# ---------------------------------------------------------------------------


def test_granular_trailing_usd_profit_usd_loss_toggles_and_takeover() -> None:
    # Takeover notify off by default -> no takeover noise event
    eng = RadarGuardEngine(
        RadarGuardConfig(
            bodyguard_enabled=True,
            bodyguard_auto_close=False,
            bodyguard_takeover_notify=False,
            enable_loss_usd_alert=True,
            hard_stop_loss_usd=50.0,
            enable_loss_pct_alert=False,  # pct disabled
            enable_trailing_usd_alert=True,
            trailing_activate_usd=60.0,
            trailing_drawdown_usd=25.0,
            enable_trailing_pct_alert=False,
            enable_profit_usd_alert=False,
            enable_profit_pct_alert=False,
            enable_account_dd_pct_alert=False,
            enable_total_upnl_loss_alert=False,
            enable_daily_loss_alert=False,
        )
    )

    def _mk_pos(mark: float, upnl: float) -> PositionItem:
        return PositionItem(
            symbol="ETH/USDT",
            side="SHORT",
            contracts=1.0,
            entry_price=2000.0,
            mark_price=mark,
            liquidation_price=3000.0,
            leverage=3,
            unrealized_pnl=upnl,
            margin_usdt=666.0,
        )

    # First sight reaches +$80 profit: arms USD trailing, NO takeover event
    st1, ev1, cr1 = eng.evaluate_positions(100.0, [_mk_pos(1920.0, 80.0)])
    assert ev1 == []
    assert cr1 == []
    assert st1[0].trailing_usd_armed is True
    assert st1[0].drawdown_from_peak_usd == 0.0

    # Retrace from +$80 -> +$50 (drawdown $30 >= $25) -> triggers trailing USD alert
    st2, ev2, cr2 = eng.evaluate_positions(110.0, [_mk_pos(1950.0, 50.0)])
    assert cr2 == []
    assert st2[0].drawdown_from_peak_usd == 30.0
    assert [e.category for e in ev2] == ["bodyguard_alert"]
    assert "金额线" in ev2[0].detail

    # Disable loss % and test big % loss with small USD loss -> stays silent
    eng2 = RadarGuardEngine(
        RadarGuardConfig(
            bodyguard_enabled=True,
            enable_loss_usd_alert=True,
            hard_stop_loss_usd=50.0,
            enable_loss_pct_alert=False,
            hard_stop_loss_pct=1.0,
            enable_trailing_usd_alert=False,
            enable_trailing_pct_alert=False,
            enable_profit_usd_alert=True,
            take_profit_usd=40.0,
            enable_account_dd_pct_alert=False,
            enable_total_upnl_loss_alert=False,
            enable_daily_loss_alert=False,
        )
    )
    _, ev_small_usd, _ = eng2.evaluate_positions(100.0, [_mk_pos(2100.0, -10.0)])
    assert ev_small_usd == []

    # Hit floating profit USD target (+45 >= +40)
    _, ev_tp_usd, _ = eng2.evaluate_positions(110.0, [_mk_pos(1955.0, 45.0)])
    assert [e.category for e in ev_tp_usd] == ["bodyguard_alert"]
    assert "浮盈达金额线" in ev_tp_usd[0].detail

    # Disabling trailing_usd_alert suppresses USD pullback alert
    eng3 = RadarGuardEngine(
        RadarGuardConfig(
            bodyguard_enabled=True,
            enable_loss_usd_alert=False,
            enable_loss_pct_alert=False,
            enable_trailing_usd_alert=False,
            trailing_activate_usd=20.0,
            trailing_drawdown_usd=5.0,
            enable_trailing_pct_alert=False,
            enable_account_dd_pct_alert=False,
            enable_total_upnl_loss_alert=False,
            enable_daily_loss_alert=False,
        )
    )
    eng3.evaluate_positions(100.0, [_mk_pos(1950.0, 50.0)])
    _, ev_silent, _ = eng3.evaluate_positions(110.0, [_mk_pos(1980.0, 20.0)])
    assert ev_silent == []


def test_account_drawdown_total_upnl_reset_peak_test_alert_and_spike_split(
    tmp_path: Path,
) -> None:
    st = _make_state(tmp_path)
    st.update_radar_guard_config(
        RadarGuardConfig(
            bodyguard_enabled=True,
            bodyguard_alert_cooldown_sec=300,
            enable_account_dd_pct_alert=True,
            account_max_dd_pct=3.0,
            enable_account_dd_usd_alert=True,
            account_max_dd_usd=200.0,
            enable_total_upnl_loss_alert=True,
            total_upnl_loss_usd=80.0,
            enable_daily_loss_alert=False,
            enable_loss_usd_alert=False,
            enable_loss_pct_alert=False,
            enable_trailing_usd_alert=False,
            enable_trailing_pct_alert=False,
            enable_spike_5m_alert=False,
            enable_spike_15m_alert=True,
            spike_5m_pct=1.0,
            spike_15m_pct=5.0,
        )
    )

    # Spike 5m disabled: +2% 5m jump stays silent
    bars_5m = _sample_bars([100.0, 100.0, 100.0, 100.0, 100.0, 102.0])
    ev_sp, _ = st._radar_guard.evaluate_radar(
        now_mono=100.0,
        prices={"BTC/USDT": 102.0},
        micro_bars_by_sym={"BTC/USDT": bars_5m},
    )
    assert [e for e in ev_sp if e.category == "spike"] == []

    # Set account peak at $10,000 then drop to $9,600 (-$400 / -4.0%) with total uPnL -$90
    st._evaluate_radar_and_bodyguard(positions=[], daily_pnl_usd=0.0, total_equity=10_000.0)
    pos_loss = PositionItem(
        symbol="BTC/USDT",
        side="LONG",
        contracts=0.1,
        entry_price=50_000.0,
        mark_price=49_100.0,
        liquidation_price=30_000.0,
        leverage=3,
        unrealized_pnl=-90.0,
        margin_usdt=1636.0,
    )
    st._evaluate_radar_and_bodyguard(
        positions=[pos_loss], daily_pnl_usd=-400.0, total_equity=9_600.0
    )
    snap = st.get_radar_guard_snapshot()
    acc = snap["account_guard"]
    assert acc["peak_equity"] == 10_000.0  # type: ignore[index]
    assert acc["drawdown_usd"] == 400.0  # type: ignore[index]
    assert acc["drawdown_pct"] == 4.0  # type: ignore[index]
    assert acc["total_upnl_usd"] == -90.0  # type: ignore[index]
    cats = {e["category"] for e in snap["events"]}  # type: ignore[index]
    assert {"account_dd_pct", "account_dd_usd", "total_upnl_loss"}.issubset(cats)

    # Reset peak via API
    client = TestClient(create_app(state=st))
    st._mode = "live"
    st._cached_live_total_eq = 9_600.0
    r_reset = client.post("/api/radar-guard/reset-peak")
    assert r_reset.status_code == 200
    assert r_reset.json()["account_guard"]["peak_equity"] == 9_600.0
    assert r_reset.json()["account_guard"]["drawdown_usd"] == 0.0

    # Test alert endpoint without webhook configured returns ok=False clearly
    r_test = client.post("/api/radar-guard/test-alert")
    assert r_test.status_code == 200
    assert r_test.json()["ok"] is False

    # With webhook configured sends test alert
    st.update_risk_config(
        RiskConfig(enabled=True, notify_alerts=True, webhook_url="https://example.com/hook")
    )
    st._notifier.notify_async = MagicMock()  # type: ignore[method-assign]
    r_test2 = client.post("/api/radar-guard/test-alert")
    assert r_test2.status_code == 200
    assert r_test2.json()["ok"] is True
    assert st._notifier.notify_async.call_count == 1


# ---------------------------------------------------------------------------
# Do-Not-Disturb: mute_when_flat & quiet_hours
# ---------------------------------------------------------------------------


def test_mute_when_flat_suppresses_radar_price_alert_and_account_dd(tmp_path: Path) -> None:
    st = _make_state(tmp_path)
    st.update_radar_guard_config(
        RadarGuardConfig(
            mute_when_flat=True,
            spike_5m_pct=1.0,
            enable_account_dd_pct_alert=True,
            account_max_dd_pct=2.0,
            price_alerts=[
                PriceAlertRule(symbol="BTC/USDT", direction="above", target_price=50_000.0)
            ],
        )
    )
    bars = _sample_bars([50_000.0, 50_000.0, 50_000.0, 50_000.0, 50_000.0, 51_000.0])

    # Flat: spike, one-shot price alert, and account DD are all muted and NOT consumed
    ev_flat, chg_flat = st._radar_guard.evaluate_radar(
        now_mono=100.0,
        prices={"BTC/USDT": 51_000.0},
        micro_bars_by_sym={"BTC/USDT": bars},
        has_open_position=False,
    )
    assert ev_flat == []
    assert chg_flat is False
    assert st._radar_guard.get_config().price_alerts[0].enabled is True

    st._radar_guard.evaluate_positions(100.0, [], total_equity=10_000.0)
    _, ev_dd_flat, _ = st._radar_guard.evaluate_positions(110.0, [], total_equity=9_500.0)
    assert ev_dd_flat == []

    # Open position exists: radar spike & one-shot price alert fire normally!
    ev_open, chg_open = st._radar_guard.evaluate_radar(
        now_mono=120.0,
        prices={"BTC/USDT": 51_000.0},
        micro_bars_by_sym={"BTC/USDT": bars},
        has_open_position=True,
    )
    cats_open = {e.category for e in ev_open}
    assert {"spike", "price_alert"}.issubset(cats_open)
    assert chg_open is True
    assert st._radar_guard.get_config().price_alerts[0].enabled is False

    # Persisted via config API
    client = TestClient(create_app(state=st))
    r_get = client.get("/api/radar-guard")
    assert r_get.status_code == 200
    assert r_get.json()["config"]["mute_when_flat"] is True
    assert r_get.json()["mute_status"]["muted"] is True
    assert r_get.json()["mute_status"]["reason"] == "空仓免打扰"


def test_quiet_hours_cross_midnight_and_allow_position_wakeup(tmp_path: Path) -> None:
    st = _make_state(tmp_path)
    cfg = RadarGuardConfig(
        quiet_hours_enabled=True,
        quiet_start_hm="23:30",
        quiet_end_hm="08:00",
        quiet_hours_allow_position_alerts=True,
        spike_5m_pct=1.0,
        enable_loss_usd_alert=True,
        hard_stop_loss_usd=50.0,
        enable_loss_pct_alert=False,
        enable_trailing_usd_alert=False,
        enable_trailing_pct_alert=False,
        enable_account_dd_pct_alert=False,
        enable_total_upnl_loss_alert=False,
        enable_daily_loss_alert=False,
    )
    eng = RadarGuardEngine(cfg)
    bars = _sample_bars([100.0, 100.0, 100.0, 100.0, 100.0, 103.0])
    pos = PositionItem(
        symbol="ETH/USDT",
        side="LONG",
        contracts=1.0,
        entry_price=2000.0,
        mark_price=1920.0,
        liquidation_price=1000.0,
        leverage=3,
        unrealized_pnl=-80.0,
        margin_usdt=666.0,
    )

    # At 01:00 with allow_position_alerts=True: radar muted, position loss STILL wakes up
    ev_r1, _ = eng.evaluate_radar(
        now_mono=100.0,
        prices={"BTC/USDT": 103.0},
        micro_bars_by_sym={"BTC/USDT": bars},
        has_open_position=True,
        now_hm="01:00",
    )
    assert ev_r1 == []
    _, ev_p1, _ = eng.evaluate_positions(100.0, [pos], now_hm="01:00")
    assert [e.category for e in ev_p1] == ["bodyguard_alert"]

    # At 01:00 with allow_position_alerts=False: both radar & position muted
    cfg.quiet_hours_allow_position_alerts = False
    eng2 = RadarGuardEngine(cfg)
    ev_r2, _ = eng2.evaluate_radar(
        now_mono=100.0,
        prices={"BTC/USDT": 103.0},
        micro_bars_by_sym={"BTC/USDT": bars},
        has_open_position=True,
        now_hm="01:00",
    )
    _, ev_p2, _ = eng2.evaluate_positions(100.0, [pos], now_hm="01:00")
    assert ev_r2 == []
    assert ev_p2 == []

    # At 10:00 (outside quiet window): both fire normally
    ev_r3, _ = eng2.evaluate_radar(
        now_mono=200.0,
        prices={"BTC/USDT": 103.0},
        micro_bars_by_sym={"BTC/USDT": bars},
        has_open_position=True,
        now_hm="10:00",
    )
    _, ev_p3, _ = eng2.evaluate_positions(200.0, [pos], now_hm="10:00")
    assert [e.category for e in ev_r3] == ["spike"]
    assert [e.category for e in ev_p3] == ["bodyguard_alert"]

    # API config round-trip persistence
    client = TestClient(create_app(state=st))
    payload = cfg.model_dump()
    r_post = client.post("/api/radar-guard/config", json=payload)
    assert r_post.status_code == 200
    assert r_post.json()["config"]["quiet_hours_enabled"] is True
    assert r_post.json()["config"]["quiet_start_hm"] == "23:30"
    assert r_post.json()["config"]["quiet_end_hm"] == "08:00"
    assert r_post.json()["config"]["quiet_hours_allow_position_alerts"] is False


def test_collection_only_pauses_silences_and_persists(tmp_path: Path) -> None:
    st = _make_state(tmp_path)
    st.toggle_strategy("macro-trend-majors")
    client = TestClient(create_app(state=st))
    endpoint = "/api/radar-guard/collection-only"
    assert client.post(endpoint, json={"enabled": True}).json()["collection_only"]
    assert all(s.status != "running" for s in st._engine.strategies)
    with pytest.raises(ValueError, match="仅采集"):
        st.set_all_strategies(True)
    assert not st.send_test_notification()[0]
    assert not st.send_test_radar_alert()["ok"]
    assert not st._notifier.send_sync("https://example.invalid", {})[0]
    assert not st._notifier.notify_async(
        RiskConfig(webhook_url="https://example.invalid"), "key", "title", "body"
    )
    restored = _make_state(tmp_path, auto_load_saved=True)
    assert restored._notifier.muted
    assert restored._engine.guard_only_mode
    assert restored.get_radar_guard_snapshot()["collection_only"]
    restored.set_guard_only_mode(True)
    restored.set_collection_only(False)
    assert restored._engine.guard_only_mode
    assert not restored._notifier.muted
    assert all(s.status != "running" for s in restored._engine.strategies)


def test_collection_only_keeps_live_data_without_orders(tmp_path: Path) -> None:
    st = _make_state(tmp_path)
    st.set_collection_only(True)
    st._mode = "live"
    st._market_type = "future"
    st._exchange = MagicMock()
    st._fetch_live_markets_and_balances = MagicMock(return_value=([], [], 100.0))
    st._refresh_open_orders = MagicMock()
    st._refresh_live_trades_async = MagicMock()
    st._refresh_futures_pro_targets_async = MagicMock()
    st._refresh_cs_neutral_targets_async = MagicMock()
    st._refresh_cs50_prices_async = MagicMock()
    st._refresh_whale_flow_async = MagicMock()
    st._engine.on_market_tick = MagicMock()
    st._risk_guard.evaluate = MagicMock()
    st._radar_guard.evaluate_positions = MagicMock()
    st._db.record_equity = MagicMock(return_value=True)
    st._run_realtime_jobs = MagicMock()
    snap = st.step_once()
    assert snap.connection.collection_only
    assert not snap.connection.last_error
    st._db.record_equity.assert_called_once()
    st._refresh_live_trades_async.assert_called_once()
    st._refresh_cs50_prices_async.assert_called_once()
    st._run_realtime_jobs.assert_called_once()
    st._risk_guard.evaluate.assert_not_called()
    st._engine.on_market_tick.assert_not_called()
    st._radar_guard.evaluate_positions.assert_not_called()
    st._exchange.create_order.assert_not_called()
