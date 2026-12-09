"""Regression tests for the 5 production safeguards adapted from quant-book:
1. Order-exit hard risk veto gate (notional, gross leverage, rate storm, never blocks exits)
2. Per-strategy shadow mode (live paper PnL without exchange orders / reconciler / netting)
3. Portfolio-level aggregate risk exposure (gross/net dollar, net beta, netting, shadow split)
4. Live execution & performance drift monitor (slippage, maker ratio, strategy drawdown)
5. Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from quant.backtest.metrics import deflated_sharpe_ratio
from quant.strategies.cs_neutral import (
    adapt_weights_for_capital,
    resolve_cs_min_leg_notional,
)
from quant.web.live_engine import LiveStrategyEngine
from quant.web.reconciler import PositionReconciler
from quant.web.server import create_app
from quant.web.state import DashboardState


def _demo_state() -> DashboardState:
    return DashboardState(
        seed=7,
        enable_public_market_fetch=False,
        database_url="sqlite://",
        auto_load_saved=False,
        enable_background_worker=False,
    )


class _RecordingExchange:
    """Minimal mock ccxt exchange that records any order/stop calls."""

    def __init__(self) -> None:
        self.orders: list[tuple[str, str, float]] = []
        self.markets = {
            "BTC/USDT:USDT": {
                "active": True,
                "limits": {"amount": {"min": 0.001}, "cost": {"min": 5.0}},
                "precision": {"amount": 3, "price": 2},
            },
            "ETH/USDT:USDT": {
                "active": True,
                "limits": {"amount": {"min": 0.01}, "cost": {"min": 5.0}},
                "precision": {"amount": 3, "price": 2},
            },
        }

    def amount_to_precision(self, _sym: str, qty: float) -> str:
        return f"{qty:.3f}"

    def create_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        amount: float,
        price: float | None = None,
        params: dict | None = None,
    ) -> dict[str, object]:
        self.orders.append((symbol, side, float(amount)))
        return {
            "id": f"ord-{len(self.orders)}",
            "status": "closed",
            "average": price or 50_000.0,
            "filled": amount,
            "fee": {"cost": 0.0},
        }


# ---------------------------------------------------------------------------
# #5 Deflated Sharpe Ratio (DSR)
# ---------------------------------------------------------------------------


def test_deflated_sharpe_ratio_multiple_testing_and_non_normality() -> None:
    rng = np.random.default_rng(42)
    # Strong steady hourly alpha (~Sh 3.0)
    strong = pd.Series(rng.normal(0.0005, 0.015, size=8760))
    res_1 = deflated_sharpe_ratio(strong, n_trials=1)
    res_50 = deflated_sharpe_ratio(strong, n_trials=50)
    assert res_1.expected_max_sharpe == 0.0
    assert res_50.expected_max_sharpe > 0.0
    assert res_50.dsr_prob < res_1.dsr_prob
    assert res_1.dsr_prob > 0.95
    assert res_1.passed_95 is True

    # Noisy zero-edge return series fails under multiple testing
    noise = pd.Series(rng.normal(0.00005, 0.02, size=2000))
    res_noise = deflated_sharpe_ratio(noise, n_trials=40)
    assert res_noise.dsr_prob < 0.95
    assert res_noise.passed_95 is False

    # Negative skew / fat tails penalize DSR relative to symmetric returns of same Sharpe
    sym_ret = pd.Series(rng.normal(0.0004, 0.01, size=4000))
    crash_ret = sym_ret.copy()
    crash_ret.iloc[:8] = -0.12
    # Rescale mean so observed Sharpe matches
    sr_sym = float(sym_ret.mean() / sym_ret.std(ddof=1))
    crash_ret = crash_ret - crash_ret.mean() + sr_sym * float(crash_ret.std(ddof=1))
    r_sym = deflated_sharpe_ratio(sym_ret, n_trials=10)
    r_crash = deflated_sharpe_ratio(crash_ret, n_trials=10)
    assert r_crash.skewness < -1.0
    assert r_crash.kurtosis > 10.0
    assert r_crash.dsr_prob < r_sym.dsr_prob


# ---------------------------------------------------------------------------
# #1 Hard Order-Exit Risk Veto Gate
# ---------------------------------------------------------------------------


def test_hard_order_veto_gate_blocks_excess_notional_leverage_and_storm_never_exits() -> None:
    engine = LiveStrategyEngine(["BTC/USDT", "ETH/USDT"])
    engine.sync_capital_pool(10_000.0)
    strat = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    prices = {"BTC/USDT": 50_000.0, "ETH/USDT": 3_000.0}

    with engine._lock:
        # NaN / non-positive rejected
        assert not engine._check_hard_order_veto_locked(
            strat, "BTC/USDT", float("nan"), 50_000.0, prices
        )
        assert not engine._check_hard_order_veto_locked(
            strat, "BTC/USDT", -1.0, 50_000.0, prices
        )

        # Single order > 60% of $10k ($6,000) rejected
        assert not engine._check_hard_order_veto_locked(
            strat, "BTC/USDT", 0.14, 50_000.0, prices
        )  # $7,000 > $6,000

        # Valid order <= $4,500 passes
        assert engine._check_hard_order_veto_locked(
            strat, "BTC/USDT", 0.05, 50_000.0, prices
        )  # $2,500

        # Simulate existing live gross at $24,000 (2.4x on $10k equity)
        strat.pro_legs["ETH/USDT"] = (8.0, 3_000.0)
        # Adding $2,000 -> $26,000 > 2.5x ($25,000) -> VETO
        assert not engine._check_hard_order_veto_locked(
            strat, "BTC/USDT", 0.04, 50_000.0, prices
        )

        # Exits / reduce-only are NEVER vetoed even when gross leverage is blown out
        strat.pro_legs["ETH/USDT"] = (20.0, 3_000.0)  # $60k = 6.0x
        assert engine._check_hard_order_veto_locked(
            strat, "ETH/USDT", 20.0, 3_000.0, prices, is_reduce_only=True
        )

        # Rate-limit storm breaker: clear legs and fill 60s bucket up to cap
        strat.pro_legs.clear()
        engine._veto_order_stamps.clear()
        cap = engine._veto_max_orders_per_min
        for _ in range(cap):
            assert engine._check_hard_order_veto_locked(
                strat, "BTC/USDT", 0.002, 50_000.0, prices
            )
        # Next order within 60s must be vetoed
        assert not engine._check_hard_order_veto_locked(
            strat, "BTC/USDT", 0.002, 50_000.0, prices
        )
        assert engine._veto_count >= 5
        assert engine._last_veto_reason is not None


# ---------------------------------------------------------------------------
# #2 Per-Strategy Shadow Mode + Reconciler & Netting Isolation
# ---------------------------------------------------------------------------


def test_shadow_mode_isolates_orders_reconciler_and_netting_and_persists() -> None:
    engine = LiveStrategyEngine(["BTC/USDT", "ETH/USDT"])
    engine.sync_capital_pool(10_000.0)
    engine.testnet_order_enabled = True

    mt = next(s for s in engine.strategies if s.id == "macro-trend-majors")
    mt.status = "running"
    mt.allocated_capital = 2_500.0
    mt.allocation_pct = 25.0

    toggled = engine.toggle_shadow("macro-trend-majors")
    assert toggled is not None and toggled.shadow_only is True

    ex = _RecordingExchange()
    prices = {"BTC/USDT": 50_000.0, "ETH/USDT": 3_000.0}
    engine.on_market_tick(
        prices,
        {"BTC/USDT": 2.0, "ETH/USDT": 1.0},
        macro_trend_targets={"BTC/USDT": 0.35, "ETH/USDT": 0.35},
        macro_trend_meta={"valid_coins": 2, "btc_regime": "bull", "short_scale": 0.4},
        exchange=ex,
    )

    # Shadow strategy MUST book simulated legs & trades, with ZERO exchange orders
    assert len(mt.pro_legs) == 2
    assert mt.trades_count >= 2
    assert ex.orders == []

    # Reconciler MUST ignore shadow strategies completely (expected net & gross = empty)
    assert PositionReconciler.compute_expected_net(engine.strategies) == {}
    assert PositionReconciler.compute_expected_gross(engine.strategies) == {}

    # Cross-strategy netting MUST ignore shadow legs
    with engine._lock:
        assert engine._other_strategies_signed_qty_locked("cs-neutral-50", "BTC/USDT") == 0.0

    # Toggling shadow while open positions exist MUST be forbidden
    with pytest.raises(ValueError, match="持仓期间禁止切换"):
        engine.toggle_shadow("macro-trend-majors")

    # Export / import state preserves shadow_only
    saved = engine.export_state()
    engine2 = LiveStrategyEngine(["BTC/USDT", "ETH/USDT"])
    engine2.import_state(saved)
    mt2 = next(s for s in engine2.strategies if s.id == "macro-trend-majors")
    assert mt2.shadow_only is True

    # Pausing shadow strategy closes paper legs with ZERO exchange orders
    engine.toggle_strategy("macro-trend-majors", prices, exchange=ex)
    assert mt.status == "paused"
    assert mt.pro_legs == {}
    assert ex.orders == []

    # Once flat, toggling shadow back to live succeeds
    toggled_back = engine.toggle_shadow("macro-trend-majors")
    assert toggled_back is not None and toggled_back.shadow_only is False


# ---------------------------------------------------------------------------
# #3 Portfolio-Level Aggregate Risk Exposure
# ---------------------------------------------------------------------------


def test_portfolio_exposure_gross_net_beta_netting_and_shadow_split() -> None:
    engine = LiveStrategyEngine(["BTC/USDT", "ETH/USDT", "SOL/USDT"])
    engine.sync_capital_pool(10_000.0)
    prices = {"BTC/USDT": 50_000.0, "ETH/USDT": 3_000.0, "SOL/USDT": 150.0}

    v5 = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    cs50 = next(s for s in engine.strategies if s.id == "cs-neutral-50")
    mt = next(s for s in engine.strategies if s.id == "macro-trend-majors")

    # Live: V5 long 0.1 BTC ($5k), CS50 short 0.04 BTC (-$2k) + long 10 SOL ($1.5k)
    v5.pro_legs["BTC/USDT"] = (0.1, 50_000.0)
    cs50.pro_legs["BTC/USDT"] = (-0.04, 50_000.0)
    cs50.pro_legs["SOL/USDT"] = (10.0, 150.0)

    # Shadow strategy: MT long 1 ETH ($3,000) — must stay excluded from live exposure
    mt.shadow_only = True
    mt.pro_legs["ETH/USDT"] = (1.0, 3_000.0)

    exp = engine.compute_portfolio_exposure(
        prices,
        symbol_betas={"BTC": 1.0, "SOL": 1.5, "ETH": 1.2},
        account_equity=10_000.0,
    )
    assert exp["long_notional_usd"] == 6500.0
    assert exp["short_notional_usd"] == 2000.0
    assert exp["gross_notional_usd"] == 8500.0
    assert exp["gross_leverage"] == 0.85
    # Exchange-netted gross: BTC net +$3,000, SOL +$1,500 => $4,500
    assert exp["net_exchange_gross_usd"] == 4500.0
    assert exp["net_dollar_usd"] == 4500.0
    assert exp["net_dollar_pct"] == 45.0
    # Net beta USD: BTC +3000*1.0 + SOL +1500*1.5 = 5250 => net_beta = 0.525
    assert exp["net_beta_usd"] == 5250.0
    assert exp["net_beta"] == 0.525
    assert exp["netted_symbols"] == ["BTC/USDT"]
    assert exp["shadow_strategies"] == ["macro-trend-majors"]
    assert exp["shadow_gross_usd"] == 3000.0


# ---------------------------------------------------------------------------
# #4 Drift Monitor + FastAPI Endpoints Integration
# ---------------------------------------------------------------------------


def test_drift_monitor_and_api_endpoints() -> None:
    state = _demo_state()
    client = TestClient(create_app(state))

    # Healthy initial state -> drift OK, snapshot contains portfolio_exposure & drift_status
    r_exp = client.get("/api/analytics/portfolio-exposure")
    assert r_exp.status_code == 200
    assert "gross_leverage" in r_exp.json()

    r_drift = client.get("/api/analytics/drift?days=14")
    assert r_drift.status_code == 200
    assert r_drift.json()["status"] == "OK"

    snap = client.get("/api/snapshot").json()
    assert "portfolio_exposure" in snap
    assert "drift_status" in snap

    # Toggle shadow via API works on flat strategy and blocks when holding positions
    r_sh = client.post("/api/strategies/macro-trend-majors/shadow")
    assert r_sh.status_code == 200
    assert r_sh.json()["shadow_only"] is True

    mt = next(s for s in state._engine.strategies if s.id == "macro-trend-majors")
    mt.pro_legs["BTC/USDT"] = (0.01, 50_000.0)
    r_sh_err = client.post("/api/strategies/macro-trend-majors/shadow")
    assert r_sh_err.status_code == 400
    mt.pro_legs.clear()
    r_sh_off = client.post("/api/strategies/macro-trend-majors/shadow")
    assert r_sh_off.status_code == 200
    assert r_sh_off.json()["shadow_only"] is False

    # Inject 12 high-slippage taker trades + cs-neutral-50 drawdown breach (>10%)
    for _i in range(12):
        state._db.record_trade(
            strategy_id="cs-neutral-50",
            strategy_name="CS50",
            symbol="BTC/USDT",
            side="BUY",
            price=50_125.0,
            signal_price=50_000.0,  # ~25 bps adverse slippage
            qty=0.02,
            notional_usdt=1002.5,
            fee=0.5,
            slippage_bps=25.0,
            realized_pnl=None,
            order_type="MARKET",
        )
    cs50 = next(s for s in state._engine.strategies if s.id == "cs-neutral-50")
    cs50.status = "running"
    cs50.allocated_capital = 5_000.0
    cs50.realized_pnl = -600.0  # -12% > 10% CS50 ALERT envelope

    r_drift_alert = client.get("/api/analytics/drift?days=14")
    assert r_drift_alert.status_code == 200
    body = r_drift_alert.json()
    assert body["status"] == "ALERT"
    codes = {a["code"] for a in body["alerts"]}
    assert "SLIPPAGE_HIGH" in codes
    assert "MAKER_RATIO_LOW" in codes
    assert "STRATEGY_DD:cs-neutral-50" in codes


# ---------------------------------------------------------------------------
# Strategy Parameter Configuration API + Persistence + Dashboard Card Smoke
# ---------------------------------------------------------------------------


def test_strategy_params_api_validation_persistence_and_reset(tmp_path) -> None:
    db_url = f"sqlite:///{tmp_path / 'params.db'}"
    state = DashboardState(
        seed=9,
        enable_public_market_fetch=False,
        database_url=db_url,
        auto_load_saved=True,
        enable_background_worker=False,
    )
    client = TestClient(create_app(state))

    # Dashboard HTML exposes exposure/drift card & strategy params tab
    html = client.get("/").text
    assert 'id="exposure-drift-section"' in html
    assert 'id="drift-status-badge"' in html
    assert 'id="settings-tab-params"' in html
    assert 'id="strategy-params-form"' in html
    assert 'data-tab="params"' in html

    # GET returns all 4 parameter groups at clean baseline
    r_get = client.get("/api/strategies/params")
    assert r_get.status_code == 200
    groups = {g["id"]: g for g in r_get.json()["groups"]}
    assert set(groups.keys()) == {
        "cs-neutral-50",
        "macro-trend-majors",
        "futures-pro-v4",
        "order-veto-gate",
    }
    assert groups["cs-neutral-50"]["customized"] is False

    # Valid updates to CS50, MacroTrend, and Order Veto Gate
    r_cs = client.post(
        "/api/strategies/cs-neutral-50/params",
        json={"params": {"factor_beta_mode": "ols", "rebal_every": 48, "gross_target": 1.2}},
    )
    assert r_cs.status_code == 200
    assert r_cs.json()["customized"] is True
    assert state._cs_neutral_cfg.factor_beta_mode == "ols"
    assert state._cs_neutral_cfg.rebal_every == 48
    assert state._cs_neutral_cfg.gross_target == 1.2

    r_mt = client.post(
        "/api/strategies/macro-trend-majors/params",
        json={"params": {"short_scale": 0.0, "max_gross_leverage": 1.1}},
    )
    assert r_mt.status_code == 200
    assert state._macro_trend_cfg.short_scale == 0.0
    assert state._macro_trend_cfg.max_gross_leverage == 1.1

    r_veto = client.post(
        "/api/strategies/order-veto-gate/params",
        json={"params": {"max_gross_leverage": 3.0, "max_orders_per_min": 45}},
    )
    assert r_veto.status_code == 200
    exp = client.get("/api/analytics/portfolio-exposure").json()
    assert exp["veto_limits"]["max_gross_leverage"] == 3.0
    assert exp["veto_limits"]["max_orders_per_min"] == 45

    # Invalid payloads rejected cleanly with 400 / 404
    assert (
        client.post(
            "/api/strategies/cs-neutral-50/params",
            json={"params": {"gross_target": 9.9}},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/strategies/cs-neutral-50/params",
            json={"params": {"factor_beta_mode": "invalid"}},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/strategies/cs-neutral-50/params",
            json={"params": {"rebal_every": 48.5}},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/strategies/cs-neutral-50/params",
            json={"params": {"unknown_key": 1}},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/strategies/nonexistent-group/params",
            json={"params": {}},
        ).status_code
        == 404
    )

    # Restart persistence: fresh DashboardState reloads saved overrides from SQLite
    state2 = DashboardState(
        seed=9,
        enable_public_market_fetch=False,
        database_url=db_url,
        auto_load_saved=True,
        enable_background_worker=False,
    )
    assert state2._cs_neutral_cfg.factor_beta_mode == "ols"
    assert state2._cs_neutral_cfg.rebal_every == 48
    assert state2._macro_trend_cfg.short_scale == 0.0
    assert state2._engine._veto_max_gross_leverage == 3.0

    # Reset restores baseline defaults and clears customized flag
    client2 = TestClient(create_app(state2))
    r_reset = client2.post("/api/strategies/cs-neutral-50/params/reset")
    assert r_reset.status_code == 200
    assert r_reset.json()["customized"] is False
    assert state2._cs_neutral_cfg.factor_beta_mode == "kalman"
    assert state2._cs_neutral_cfg.rebal_every == 72


# ---------------------------------------------------------------------------
# Small-Capital Adaptive CS50 ($512 min_leg=$12, BTC/ETH pre-filter, sticky)
# ---------------------------------------------------------------------------


def test_cs50_small_capital_adaptive_pruning_prefilter_and_sticky() -> None:
    assert resolve_cs_min_leg_notional(512.0) == 12.0
    assert resolve_cs_min_leg_notional(1500.0) == 15.0
    assert resolve_cs_min_leg_notional(5000.0) == 25.0

    # 30-coin raw cross-sectional signal including BTC & ETH at top ranks
    longs = ["BTC", "ETH"] + [f"L{i}" for i in range(13)]
    shorts = [f"S{i}" for i in range(15)]
    raw = {c: 0.035 - 0.001 * i for i, c in enumerate(longs)}
    raw.update({c: -(0.035 - 0.001 * i) for i, c in enumerate(shorts)})
    betas = {c: 1.0 + 0.02 * (i % 5) for i, c in enumerate(longs + shorts)}
    min_notional_map = {"BTC": 105.0, "ETH": 21.0}

    # On $512 with min_leg=$12: BTC ($105) & ETH ($21) pre-filtered, ~20+ diversified legs kept
    adapted = adapt_weights_for_capital(
        raw,
        512.0,
        betas=betas,
        min_leg_notional=10.0,
        gross_target=1.0,
        max_single=0.08,
        min_notional_by_coin=min_notional_map,
    )
    assert "BTC" not in adapted
    assert "ETH" not in adapted
    assert len(adapted) >= 16
    assert abs(sum(adapted.values())) < 1e-4
    assert all(abs(w) * 512.0 >= 10.0 - 1e-6 for w in adapted.values())

    # On $5,000 with min_leg=$25: BTC & ETH are retained (no small-cap exclusion)
    adapted_large = adapt_weights_for_capital(
        raw,
        5000.0,
        betas=betas,
        min_leg_notional=25.0,
        gross_target=1.0,
        max_single=0.08,
        min_notional_by_coin=min_notional_map,
    )
    assert "BTC" in adapted_large and "ETH" in adapted_large

    # Sticky incumbent priority: borderline held coin stays in instead of churning out
    borderline = {
        "A": 0.050,
        "B": 0.045,
        "C": 0.041,
        "D": 0.040,  # incumbent just slightly below C
        "X": -0.050,
        "Y": -0.045,
        "Z": -0.041,
        "W": -0.040,
    }
    # At $75 the 8% cap allows only $6 per leg (below the $10 minimum), so the book stays
    # flat instead of concentrating into 3 oversized legs per side.
    assert (
        adapt_weights_for_capital(borderline, 75.0, min_leg_notional=10.0, sticky_boost=1.0)
        == {}
    )
    # Where the cap and the minimum leg are both satisfiable, the sticky incumbent is kept
    # and no leg ever exceeds the single-coin cap.
    with_sticky = adapt_weights_for_capital(
        borderline,
        150.0,
        min_leg_notional=10.0,
        current_signs={"D": 1, "W": -1},
        sticky_boost=1.35,
    )
    assert "D" in with_sticky and "W" in with_sticky
    assert max(abs(v) for v in with_sticky.values()) <= 0.08 + 1e-9

    # Live engine _eval_cs_neutral activates small-capital tag and excludes BTC/ETH at $512
    syms = [f"{c}/USDT" for c in longs + shorts]
    prices = {s: 10.0 for s in syms}
    prices["BTC/USDT"] = 80_000.0
    prices["ETH/USDT"] = 3_000.0
    engine = LiveStrategyEngine(syms)
    cs = next(s for s in engine.strategies if s.id == "cs-neutral-50")
    cs.status = "running"
    cs.allocated_capital = 512.0
    targets_q = {f"{c}/USDT": w for c, w in raw.items()}
    engine.on_market_tick(
        prices,
        {s: 0.0 for s in syms},
        cs_neutral_targets=targets_q,
        cs_neutral_meta={
            "valid_coins": 30,
            "betas": betas,
            "gross_target": 1.0,
            "max_single": 0.08,
        },
    )
    assert "BTC/USDT" not in cs.pro_legs
    assert "ETH/USDT" not in cs.pro_legs
    assert len(cs.pro_legs) >= 16
    assert "小资金适配($12/腿)" in cs.signal_summary


def test_macro_trend_backfills_past_1000_bar_exchange_cap(monkeypatch, tmp_path) -> None:
    """When exchange caps fetch_ohlcv at 1000 bars and no parquet exists, MacroTrend still warms."""
    import time

    monkeypatch.chdir(tmp_path)  # No local data/raw/futures parquet files

    now_h_ms = (int(time.time()) // 3600) * 3_600_000

    class _Capped1000Exchange:
        def fetch_ohlcv(
            self,
            symbol: str,
            timeframe: str = "1h",
            since: int | None = None,
            limit: int = 1000,
        ) -> list[list[float]]:
            eff_lim = min(int(limit), 1000)
            if since is None:
                start_ms = now_h_ms - (eff_lim - 1) * 3_600_000
            else:
                start_ms = int(since)
            rows: list[list[float]] = []
            for i in range(eff_lim):
                ts = start_ms + i * 3_600_000
                px = 100.0 * (1.0003**i)
                rows.append([ts, px, px * 1.002, px * 0.998, px, 1000.0])
            return rows

    state = DashboardState(
        seed=11,
        enable_public_market_fetch=True,
        enable_ws_feed=False,
        database_url="sqlite://",
        auto_load_saved=False,
        enable_background_worker=False,
    )
    mt = next(s for s in state._engine.strategies if s.id == "macro-trend-majors")
    mt.status = "running"
    mt.allocated_capital = 1000.0
    state._futures_pro_cfg = state._futures_pro_cfg.model_copy(update={"crowding_scope": "off"})
    monkeypatch.setattr(state, "_get_futures_public_exchange", lambda: _Capped1000Exchange())

    state._refresh_futures_pro_targets_async()
    deadline = time.monotonic() + 10.0
    while state._futures_pro_fetching and time.monotonic() < deadline:
        time.sleep(0.05)

    assert len(state._ohlcv_1h_cache["BTC"]) >= 1400
    assert state._macro_trend_meta.get("reason") == "ok"
    assert len(state._macro_trend_targets) == 4


# ---------------------------------------------------------------------------
# Sub-Min-Notional (-4164) Hardening Regression Tests
# ---------------------------------------------------------------------------


def test_partial_maker_fill_sub_5_remainder_commits_fill_without_4164() -> None:
    """Partial Maker ($8.5/$12) + $3.5 remainder must commit Maker fill and skip market fallback."""

    class _PartialMakerEx:
        def __init__(self) -> None:
            self.orders: list[tuple[str, str, float, float | None, dict]] = []
            self.canceled = False
            self.markets = {
                "VET/USDT:USDT": {
                    "active": True,
                    "limits": {"amount": {"min": 1.0}, "cost": {"min": 5.0}},
                }
            }

        def amount_to_precision(self, _sym: str, amt: float) -> str:
            return f"{int(amt)}"

        def price_to_precision(self, _sym: str, px: float) -> str:
            return f"{px:.4f}"

        def fetch_order_book(self, _sym: str, limit: int = 5) -> dict[str, object]:
            return {"bids": [[0.0200, 50000.0]], "asks": [[0.0201, 50000.0]]}

        def create_order(
            self,
            sym: str,
            order_type: str,
            side: str,
            amount: float,
            price: float | None = None,
            params: dict | None = None,
        ) -> dict[str, object]:
            self.orders.append((order_type, side, float(amount), price, dict(params or {})))
            if order_type == "market":
                raise RuntimeError(
                    'binance {"code":-4164,"msg":"Order notional must be no smaller than 5"}'
                )
            return {"id": "mk-1", "status": "open", "filled": 0.0, "remaining": amount}

        def cancel_order(self, _oid: str, _sym: str) -> dict[str, object]:
            self.canceled = True
            return {"id": "mk-1", "status": "canceled"}

        def fetch_order(self, _oid: str, _sym: str) -> dict[str, object]:
            # Initial open -> canceled with 425 VET ($8.50) filled and 175 VET ($3.50) left
            return {
                "id": "mk-1",
                "status": "canceled" if self.canceled else "open",
                "filled": 425.0 if self.canceled else 0.0,
                "remaining": 175.0 if self.canceled else 600.0,
                "average": 0.0200,
                "fee": {"cost": 0.0017},
            }

    ex = _PartialMakerEx()
    fills: list[object] = []
    errors: list[str] = []
    rollbacks: list[int] = []
    status = LiveStrategyEngine._dispatch_testnet_order(
        ex,  # type: ignore[arg-type]
        True,
        "VET/USDT",
        "BUY",
        600.0,  # $12.00 initial order
        "future",
        leverage=3,
        order_style="maker_post_only",
        ref_price=0.0200,
        maker_timeout_sec=0.0,
        maker_poll_sec=0.0,
        sync_exec=True,
        on_fill=fills.append,
        on_order_error=lambda *args: errors.append(":".join(map(str, args))),
        on_exec_fail=lambda: rollbacks.append(1),
    )
    assert status == "FILLED"
    assert len(ex.orders) == 1 and ex.orders[0][0] == "limit"
    assert errors == []
    assert rollbacks == []
    assert len(fills) == 1
    assert fills[0].filled_qty == 425.0  # type: ignore[attr-defined]
    assert fills[0].is_maker is True  # type: ignore[attr-defined]


def test_stale_price_vs_live_best_bid_drop_skips_cleanly_without_4164() -> None:
    """When live best_bid drops order below min_notional, skip both limit and market orders."""

    class _LowerBidEx:
        def __init__(self) -> None:
            self.orders_sent = 0
            self.markets = {
                "VET/USDT:USDT": {
                    "active": True,
                    "limits": {"amount": {"min": 1.0}, "cost": {"min": 5.0}},
                }
            }

        def amount_to_precision(self, _sym: str, amt: float) -> str:
            return f"{int(amt)}"

        def price_to_precision(self, _sym: str, px: float) -> str:
            return f"{px:.4f}"

        def fetch_order_book(self, _sym: str, limit: int = 5) -> dict[str, object]:
            # Stale ref was 0.025 (220 * 0.025 = $5.50), but live best_bid is 0.020 ($4.40)
            return {"bids": [[0.0200, 50000.0]], "asks": [[0.0201, 50000.0]]}

        def create_order(self, *args: object, **kwargs: object) -> dict[str, object]:
            self.orders_sent += 1
            return {}

    ex = _LowerBidEx()
    errors: list[str] = []
    rollbacks: list[int] = []
    status = LiveStrategyEngine._dispatch_testnet_order(
        ex,  # type: ignore[arg-type]
        True,
        "VET/USDT",
        "BUY",
        220.0,
        "future",
        leverage=3,
        order_style="maker_post_only",
        ref_price=0.025,
        sync_exec=True,
        on_order_error=lambda *args: errors.append(":".join(map(str, args))),
        on_exec_fail=lambda: rollbacks.append(1),
    )
    assert status == "FAILED"
    assert ex.orders_sent == 0
    assert rollbacks == [1]
    assert errors == []


def test_opposing_leg_trim_and_crashed_exit_min_notional_behavior() -> None:
    """Opposing-leg trim (acct_reduce_only=False) skips <$6; true exit closes even <$5."""

    class _MockMinEx:
        def __init__(self) -> None:
            self.orders: list[tuple[str, str, float, dict]] = []
            self.markets = {
                "VET/USDT:USDT": {
                    "active": True,
                    "limits": {"amount": {"min": 1.0}, "cost": {"min": 5.0}},
                }
            }

        def amount_to_precision(self, _sym: str, amt: float) -> str:
            return f"{int(amt)}"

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
            return {"id": "o1", "status": "closed", "average": 0.02, "filled": amount}

    prices = {"VET/USDT": 0.0200}
    ex = _MockMinEx()

    # Check _exchange_min_notional includes limits["amount"]["min"] * price & default >= 6.0
    ex.markets["BIGLOT/USDT:USDT"] = {
        "active": True,
        "limits": {"amount": {"min": 100.0}, "cost": {"min": 5.0}},
    }
    assert LiveStrategyEngine._exchange_min_notional(ex, "VET/USDT:USDT", price=0.02) >= 5.6
    assert (
        LiveStrategyEngine._exchange_min_notional(ex, "BIGLOT/USDT:USDT", price=0.15)
        >= 15.75 - 1e-6
    )

    # Case A: V5 holds short -1200 VET; CS50 trims long 1000->730 VET (trim 270 VET = $5.40 < $6)
    # Net exposure goes |-200| -> |-470| so acct_reduce_only is False -> trim MUST be skipped.
    engine = LiveStrategyEngine(["VET/USDT"])
    v5 = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    v5.status = "running"
    v5.allocated_capital = 500.0
    v5.pro_legs["VET/USDT"] = (-1200.0, 0.0200)

    cs = next(s for s in engine.strategies if s.id == "cs-neutral-50")
    cs.status = "running"
    cs.allocated_capital = 200.0
    cs.pro_legs["VET/USDT"] = (1000.0, 0.0200)  # current +$20 (10%)

    with engine._lock:
        engine._eval_futures_pro(
            cs,
            prices,
            {"VET/USDT": 0.073},  # target $14.60 -> delta -$5.40 (rebal thr 0.025 met)
            ex,  # type: ignore[arg-type]
            True,
            label="CS50",
            entry_weight_thr=0.012,
            exit_weight_thr=0.005,
            rebal_weight_thr=0.025,
            maker_timeout_sec=0.0,
        )
    assert ex.orders == []
    assert abs(cs.pro_legs["VET/USDT"][0] - 1000.0) < 1e-6

    # Case B: Crashed leg worth only $3.50 (175 VET) with target=0 (is_exit=True, acct_reduce=True)
    # MUST still close via reduceOnly=True instead of being trapped!
    ex.orders.clear()
    v5.pro_legs.clear()
    cs.pro_legs["VET/USDT"] = (175.0, 0.0400)  # worth $3.50 now
    with engine._lock:
        engine._eval_futures_pro(
            cs,
            prices,
            {"VET/USDT": 0.0},
            ex,  # type: ignore[arg-type]
            True,
            label="CS50",
            entry_weight_thr=0.012,
            exit_weight_thr=0.005,
            rebal_weight_thr=0.025,
            maker_timeout_sec=0.0,
        )
    import time

    deadline = time.monotonic() + 3.0
    while not ex.orders and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(ex.orders) == 1
    assert ex.orders[0][1] == "sell"
    assert ex.orders[0][2] == 175.0
    assert ex.orders[0][3].get("reduceOnly") is True
    assert "VET/USDT" not in cs.pro_legs


# ---------------------------------------------------------------------------
# Liquidation / ADL Circuit Breaker + Reconcile Buyback Lock + Liq Proximity
# ---------------------------------------------------------------------------


def test_user_ws_detects_liquidation_adl_and_margin_call_events() -> None:
    from quant.web.ws_feed import BinanceUserDataStream

    events: list[dict[str, object]] = []
    ws = BinanceUserDataStream(
        object(),
        on_liquidation_event=events.append,
    )

    # 1. ORDER_TRADE_UPDATE with LIQUIDATION / autoclose-
    ws.ingest_event(
        {
            "e": "ORDER_TRADE_UPDATE",
            "o": {
                "s": "BTCUSDT",
                "S": "SELL",
                "o": "LIQUIDATION",
                "ot": "LIMIT",
                "c": "autoclose-1733600",
                "X": "FILLED",
                "x": "TRADE",
                "i": "9001",
                "z": "0.05",
                "ap": "91000",
                "rp": "-120.5",
                "n": "0",
                "N": "USDT",
            },
        }
    )
    assert events[-1]["event_type"] == "liquidation"
    assert events[-1]["symbol"] == "BTC/USDT"

    # 2. ORDER_TRADE_UPDATE with adl_autoclose
    ws.ingest_event(
        {
            "e": "ORDER_TRADE_UPDATE",
            "o": {
                "s": "SOLUSDT",
                "S": "BUY",
                "o": "LIMIT",
                "ot": "LIMIT",
                "c": "adl_autoclose",
                "X": "FILLED",
                "x": "TRADE",
                "i": "9002",
                "z": "2.0",
                "ap": "180.0",
                "rp": "15.0",
                "n": "0",
                "N": "USDT",
            },
        }
    )
    assert events[-1]["event_type"] == "adl"
    assert events[-1]["symbol"] == "SOL/USDT"

    # 3. ACCOUNT_UPDATE with reason a.m == LIQUIDATION
    ws.ingest_event(
        {
            "e": "ACCOUNT_UPDATE",
            "a": {"m": "LIQUIDATION", "P": [{"s": "ETHUSDT"}]},
        }
    )
    assert events[-1]["event_type"] == "liquidation"
    assert events[-1]["symbol"] == "ETH/USDT"

    # 4. MARGIN_CALL event
    ret = ws.ingest_event(
        {
            "e": "MARGIN_CALL",
            "p": [{"s": "BTCUSDT"}],
        }
    )
    assert ret == "MARGIN_CALL"
    assert events[-1]["event_type"] == "margin_call"
    assert events[-1]["symbol"] == "BTC/USDT"


def test_liquidation_event_trips_guard_blocks_reconcile_buyback_and_resets() -> None:
    from quant.web.state import PositionItem

    class _RepairMockEx:
        def __init__(self) -> None:
            self.orders: list[tuple[str, str, float, dict]] = []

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
            return {"id": "rep-1", "status": "closed"}

    state = _demo_state()
    ex = _RepairMockEx()
    state._mode = "live"
    state._exchange = ex  # type: ignore[assignment]
    state._engine.testnet_order_enabled = True

    cs = next(s for s in state._engine.strategies if s.id == "cs-neutral-50")
    cs.status = "running"
    cs.allocated_capital = 500.0
    cs.pro_legs["BTC/USDT"] = (0.010, 50_000.0)
    state._prices["BTC/USDT"] = 50_000.0

    # Trigger liquidation event
    state._on_liquidation_event(
        {
            "event_type": "liquidation",
            "symbol": "BTC/USDT",
            "detail": "BTC/USDT 触发交易所 LIQUIDATION 强平",
        }
    )
    assert state._risk_guard.status().tripped is True
    assert state._risk_guard.status().trip_kind == "liquidation"
    assert state._engine.risk_halted is True

    drift = state.get_drift_monitor(days=14)
    assert drift["status"] == "ALERT"
    assert any(a["code"] == "LIQ_EVENT:LIQUIDATION" for a in drift["alerts"])

    # Simulate partial liquidation leaving 0.004 BTC instead of 0.010 -> QTY_OR_SIDE_DRIFT
    # Even with repair=True, reconcile MUST NOT send a market buyback order while tripped!
    positions = [
        PositionItem(
            symbol="BTC/USDT",
            side="LONG",
            contracts=0.004,
            entry_price=50_000.0,
            mark_price=50_000.0,
            liquidation_price=42_000.0,
            leverage=3,
            unrealized_pnl=0.0,
            margin_usdt=66.7,
        )
    ]
    rep = state._run_reconcile(positions, repair=True)
    assert ex.orders == []
    assert any("禁止对账反向补仓" in msg for msg in rep.repaired_actions)

    # Reset clears breaker & halt
    st_after = state.reset_risk_breaker()
    assert st_after.tripped is False
    assert state._engine.risk_halted is False


def test_liquidation_proximity_monitor_warns_halts_and_recovers() -> None:
    from quant.web.state import PositionItem

    state = _demo_state()
    state._risk_guard.evaluate(10_000.0)

    def _pos(mark: float, liq: float, side: str = "LONG") -> list[PositionItem]:
        return [
            PositionItem(
                symbol="SOL/USDT",
                side=side,
                contracts=10.0,
                entry_price=100.0,
                mark_price=mark,
                liquidation_price=liq,
                leverage=3,
                unrealized_pnl=0.0,
                margin_usdt=333.0,
            )
        ]

    # 30% away -> OK
    res_ok = state._evaluate_liquidation_proximity(_pos(100.0, 70.0))
    assert res_ok["status"] == "OK"
    assert state._engine.risk_halted is False

    # 16% away (<= 20%) -> WARN, still allowed to trade
    res_warn = state._evaluate_liquidation_proximity(_pos(100.0, 84.0))
    assert res_warn["status"] == "WARN"
    assert res_warn["min_liq_dist_pct"] == 16.0
    assert state._engine.risk_halted is False
    assert state.get_drift_monitor()["status"] == "WARN"

    # 8% away (<= 12%) -> ALERT, halts new entries and stays halted across equity eval
    res_alert = state._evaluate_liquidation_proximity(_pos(100.0, 92.0))
    assert res_alert["status"] == "ALERT"
    assert state._engine.risk_halted is True
    state._evaluate_risk_and_record(10_000.0, 0.0)
    assert state._engine.risk_halted is True
    drift = state.get_drift_monitor()
    assert drift["status"] == "ALERT"
    assert any(a["code"] == "LIQ_PROXIMITY" for a in drift["alerts"])

    # Price recovers to 25% distance -> auto-clears proximity halt
    res_rec = state._evaluate_liquidation_proximity(_pos(100.0, 75.0))
    assert res_rec["status"] == "OK"
    assert state._engine.risk_halted is False
