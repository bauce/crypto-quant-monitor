"""Tests for execution friction diagnostics, liquidity-vacuum gate & intraday telemetry."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from quant.web.database import Database
from quant.web.live_engine import LiveStrategyEngine
from quant.web.server import create_app
from quant.web.state import DashboardState


def test_execution_diagnostics_flags_high_friction_coins_and_utc_hours(tmp_path) -> None:
    db = Database(f"sqlite:///{tmp_path / 'diag.db'}")
    now_s = int(time.time())

    # BTC: 4 clean Maker trades (1 bps adverse slip), all maker attempts filled cleanly
    for i in range(4):
        db.record_trade(
            strategy_id="cs-neutral-50",
            strategy_name="CS50",
            symbol="BTC/USDT",
            side="BUY",
            price=60006.0,
            signal_price=60000.0,
            qty=0.01,
            notional_usdt=600.0,
            fee=0.12,
            slippage_bps=1.0,
            realized_pnl=None,
            order_type="LIMIT (Post-Only)",
            ts=now_s - (i + 1) * 3600,
        )
        db.record_maker_attempt(
            {
                "ts": now_s - (i + 1) * 3600,
                "symbol": "BTC/USDT:USDT",
                "side": "buy",
                "price": 60000.0,
                "qty": 0.01,
                "best_bid": 59999.0,
                "best_ask": 60001.0,
                "outcome": "filled",
                "filled_qty": 0.01,
                "timeout_sec": 45.0,
            }
        )

    # ALT: 4 high-friction Taker fallback trades (~15 bps slip) + rejected maker attempts
    for i in range(4):
        db.record_trade(
            strategy_id="cs-neutral-50",
            strategy_name="CS50",
            symbol="ALT/USDT",
            side="SELL",
            price=9.985,
            signal_price=10.0,
            qty=50.0,
            notional_usdt=500.0,
            fee=0.25,
            slippage_bps=15.0,
            realized_pnl=None,
            order_type="MARKET",
            ts=now_s - i * 60,
        )
        db.record_maker_attempt(
            {
                "ts": now_s - i * 60,
                "symbol": "ALT/USDT:USDT",
                "side": "sell",
                "price": 10.0,
                "qty": 50.0,
                "best_bid": 9.99,
                "best_ask": 10.01,
                "outcome": "rejected" if i < 3 else "unfilled_timeout",
                "filled_qty": 0.0,
                "timeout_sec": 45.0,
            }
        )

    diag = db.get_execution_diagnostics(days=30)
    assert diag["ok"] is True
    assert diag["summary"]["trades"] == 8
    assert diag["summary"]["high_friction_count"] == 1
    assert diag["high_friction_symbols"] == ["ALT/USDT"]

    by_sym = {row["symbol"]: row for row in diag["by_symbol"]}
    assert by_sym["BTC/USDT"]["status"] == "OK"
    assert by_sym["BTC/USDT"]["maker_fill_rate_pct"] == 100.0
    assert by_sym["BTC/USDT"]["avg_slip_bps"] == pytest.approx(1.0, abs=0.05)

    assert by_sym["ALT/USDT"]["status"] == "HIGH_FRICTION"
    assert by_sym["ALT/USDT"]["avg_slip_bps"] == pytest.approx(15.0, abs=0.1)
    assert by_sym["ALT/USDT"]["maker_fill_rate_pct"] == 0.0
    assert by_sym["ALT/USDT"]["avg_spread_bps"] == pytest.approx(20.0, abs=0.2)
    assert diag["by_utc_hour"]
    db.close()


def test_liquidity_gate_defers_routine_entries_but_allows_stops_and_exits() -> None:
    prices = {"BTC/USDT": 60_000.0, "ETH/USDT": 2_000.0, "SOL/USDT": 100.0, "XRP/USDT": 1.0}
    changes = {k: 0.0 for k in prices}
    engine = LiveStrategyEngine(list(prices.keys()))
    engine.testnet_order_enabled = True

    v5 = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    cs = next(s for s in engine.strategies if s.id == "cs-neutral-50")
    v5.allocated_capital = 2_000.0
    cs.allocated_capital = 2_000.0
    engine.toggle_strategy("futures-pro-v4", prices)
    engine.toggle_strategy("cs-neutral-50", prices)

    # 1. defer_rebalance=True blocks routine fresh opens on both V5 & CS50
    engine.on_market_tick(
        prices,
        changes,
        futures_pro_targets={"BTC/USDT": 0.25, "ETH/USDT": -0.25},
        cs_neutral_targets={"SOL/USDT": 0.05, "XRP/USDT": -0.05},
        cs_neutral_meta={"valid_coins": 50, "net_beta": 0.0, "stagger_slots": 3, "rebal_every": 72},
        execution_gate={"defer_rebalance": True, "block_new_shorts": False, "reason": "强平$6.0M"},
    )
    assert v5.pro_legs == {}
    assert cs.pro_legs == {}
    assert "流动性保护(强平$6.0M)" in v5.signal_summary
    assert "流动性保护(强平$6.0M)" in cs.signal_summary

    # 2. block_new_shorts=True blocks V5 short open while allowing V5 long open
    engine.on_market_tick(
        prices,
        changes,
        futures_pro_targets={"BTC/USDT": 0.25, "ETH/USDT": -0.25},
        execution_gate={"defer_rebalance": False, "block_new_shorts": True, "reason": ""},
    )
    assert "BTC/USDT" in v5.pro_legs
    assert "ETH/USDT" not in v5.pro_legs
    assert "强平后禁追空" in v5.signal_summary

    # 3. With open position (clear 300s throttle), defer_rebalance=True still allows Chandelier stop
    #    and explicit reduce-only exits!
    v5.last_trade_mono = 0.0
    engine.on_market_tick(
        prices,
        changes,
        futures_pro_targets={"BTC/USDT": 0.25},
        execution_gate={"defer_rebalance": False, "block_new_shorts": False, "reason": ""},
    )
    v5.last_trade_mono = 0.0
    engine.on_market_tick(
        prices,
        changes,
        futures_pro_targets={},
        execution_gate={"defer_rebalance": False, "block_new_shorts": False, "reason": ""},
    )
    # Force an open short ETH leg + long SOL CS50 leg without gate
    engine.on_market_tick(
        prices,
        changes,
        futures_pro_targets={"ETH/USDT": -0.25},
        cs_neutral_targets={"SOL/USDT": 0.05, "XRP/USDT": -0.05},
        cs_neutral_meta={"valid_coins": 50, "net_beta": 0.0, "stagger_slots": 3, "rebal_every": 72},
    )
    assert "ETH/USDT" in v5.pro_legs
    assert "SOL/USDT" in cs.pro_legs

    # Chandelier stop on ETH short must execute immediately even while defer_rebalance=True
    prices["ETH/USDT"] = 2_050.0
    v5.last_trade_mono = 0.0
    cs.last_trade_mono = 0.0
    engine.on_market_tick(
        prices,
        changes,
        futures_pro_targets={"ETH/USDT": -0.25, "BTC/USDT": 0.25},
        futures_pro_stops={"ETH/USDT": {"short": 2_040.0}},
        cs_neutral_targets={"XRP/USDT": -0.05},  # SOL dropped -> exit!
        cs_neutral_meta={"valid_coins": 50, "net_beta": 0.0, "stagger_slots": 3, "rebal_every": 72},
        execution_gate={"defer_rebalance": True, "block_new_shorts": True, "reason": "点差15.0bps"},
    )
    assert "ETH/USDT" not in v5.pro_legs  # stopped out immediately
    assert "BTC/USDT" not in v5.pro_legs  # new long deferred
    assert "SOL/USDT" not in cs.pro_legs  # exit allowed immediately


def test_micro_execution_gate_latch_from_force_order_and_spread(tmp_path) -> None:
    state = DashboardState(
        database_url=f"sqlite:///{tmp_path / 'gate1.db'}",
        enable_public_market_fetch=False,
        auto_load_saved=False,
        enable_background_worker=False,
        enable_ws_feed=False,
    )
    snaps_liq = {
        "BTC/USDT": SimpleNamespace(
            liq_buy_usd_300s=2_000_000.0,
            liq_sell_usd_300s=4_000_000.0,
            spread_bps=2.5,
        )
    }
    state._micro_feed = SimpleNamespace(snapshot=lambda max_age_sec=15.0: snaps_liq)  # type: ignore[assignment]
    gate = state._compute_micro_execution_gate()
    assert gate["defer_rebalance"] is True
    assert gate["block_new_shorts"] is True
    assert "强平" in str(gate["reason"])
    assert float(gate["defer_remaining_sec"]) > 800.0
    assert float(gate["short_block_remaining_sec"]) > 1700.0

    # Separate state: wide spread alone triggers defer_rebalance without blocking shorts
    state2 = DashboardState(
        database_url=f"sqlite:///{tmp_path / 'gate2.db'}",
        enable_public_market_fetch=False,
        auto_load_saved=False,
        enable_background_worker=False,
        enable_ws_feed=False,
    )
    snaps_spread = {
        "SOL/USDT": SimpleNamespace(liq_buy_usd_300s=0.0, liq_sell_usd_300s=0.0, spread_bps=15.5)
    }
    state2._micro_feed = SimpleNamespace(snapshot=lambda max_age_sec=15.0: snaps_spread)  # type: ignore[assignment]
    gate2 = state2._compute_micro_execution_gate()
    assert gate2["defer_rebalance"] is True
    assert gate2["block_new_shorts"] is False
    assert "点差15.5bps" in str(gate2["reason"])


def test_micro_execution_gate_trips_on_missing_book_only_when_expected(tmp_path) -> None:
    def _state(name: str) -> DashboardState:
        return DashboardState(
            database_url=f"sqlite:///{tmp_path / name}",
            enable_public_market_fetch=False,
            auto_load_saved=False,
            enable_background_worker=False,
            enable_ws_feed=False,
        )

    stale = {
        "BTC/USDT": SimpleNamespace(
            liq_buy_usd_300s=0.0, liq_sell_usd_300s=0.0, spread_bps=0.0
        )
    }

    # Book stream subscribed but every reading is stale: 0.0 means "unknown".
    s1 = _state("gate3.db")
    s1._micro_feed = SimpleNamespace(  # type: ignore[assignment]
        snapshot=lambda max_age_sec=15.0: stale, heavy_streams_enabled=True
    )
    g1 = s1._compute_micro_execution_gate()
    assert g1["defer_rebalance"] is True
    assert g1["spread_book_ok"] is False
    assert "盘口缺失" in str(g1["reason"])

    # Same data, but no book stream is configured at all: not an outage.
    s2 = _state("gate4.db")
    s2._micro_feed = SimpleNamespace(  # type: ignore[assignment]
        snapshot=lambda max_age_sec=15.0: stale, heavy_streams_enabled=False
    )
    g2 = s2._compute_micro_execution_gate()
    assert g2["defer_rebalance"] is False
    assert g2["spread_book_ok"] is True

    # Book stream subscribed and delivering: normal path unaffected.
    s3 = _state("gate5.db")
    s3._micro_feed = SimpleNamespace(  # type: ignore[assignment]
        snapshot=lambda max_age_sec=15.0: {
            "BTC/USDT": SimpleNamespace(
                liq_buy_usd_300s=0.0, liq_sell_usd_300s=0.0, spread_bps=1.7
            )
        },
        heavy_streams_enabled=True,
    )
    g3 = s3._compute_micro_execution_gate()
    assert g3["defer_rebalance"] is False
    assert g3["spread_book_ok"] is True
    assert float(g3["max_spread_bps"]) == pytest.approx(1.7, abs=0.01)


def test_intraday_funding_snapshot_persistence_and_api_endpoints(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = DashboardState(
        database_url=f"sqlite:///{tmp_path / 'intra.db'}",
        enable_public_market_fetch=True,
        auto_load_saved=False,
        enable_background_worker=False,
        enable_ws_feed=False,
    )
    next_ft_ms = int((time.time() + 1800.0) * 1000)

    class _PubEx:
        def fapiPublicGetPremiumIndex(self) -> list[dict[str, object]]:
            return [
                {
                    "symbol": "BTCUSDT",
                    "markPrice": "60060.0",
                    "indexPrice": "60000.0",
                    "lastFundingRate": "0.0002",
                    "nextFundingTime": next_ft_ms,
                },
                {
                    "symbol": "TAOUSDT",
                    "markPrice": "400.4",
                    "indexPrice": "400.0",
                    "lastFundingRate": "-0.00015",
                    "nextFundingTime": next_ft_ms,
                },
            ]

    monkeypatch.setattr(state, "_get_futures_public_exchange", lambda: _PubEx())
    state._refresh_cs50_prices_async()
    deadline = time.monotonic() + 2.0
    while state._cs50_price_fetching and time.monotonic() < deadline:
        time.sleep(0.01)

    res = state.get_intraday_funding_snapshots(limit=50)
    assert res["ok"] is True
    assert res["total_stored"] == 2
    by_sym = {r["symbol"]: r for r in res["rows"]}  # type: ignore[index]
    assert by_sym["BTC/USDT"]["basis_bps"] == pytest.approx(10.0, abs=0.05)
    assert by_sym["BTC/USDT"]["funding_rate_pct"] == pytest.approx(0.02)
    assert 25.0 <= float(by_sym["BTC/USDT"]["mins_to_funding"]) <= 35.0
    assert by_sym["TAO/USDT"]["basis_bps"] == pytest.approx(10.0, abs=0.05)
    assert by_sym["TAO/USDT"]["funding_rate_pct"] == pytest.approx(-0.015)

    # FastAPI endpoints smoke test
    app = create_app(state)
    with TestClient(app) as client:
        r_diag = client.get("/api/analytics/execution?days=30")
        assert r_diag.status_code == 200
        d_json = r_diag.json()
        assert d_json["ok"] is True
        assert d_json["intraday_snapshots_count"] == 2
        assert "execution_gate" in d_json

        r_intra = client.get("/api/realtime/intraday-funding?symbol=TAO/USDT&limit=10")
        assert r_intra.status_code == 200
        i_json = r_intra.json()
        assert i_json["ok"] is True
        assert i_json["count"] == 1
        assert i_json["rows"][0]["symbol"] == "TAO/USDT"
