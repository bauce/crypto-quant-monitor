"""Integration tests for `cs-neutral-50` live engine, small-capital pruning & reconciler."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from quant.web.live_engine import LiveStrategyEngine
from quant.web.reconciler import PositionReconciler
from quant.web.state import DashboardState


@dataclass
class _MockPos:
    symbol: str
    side: str
    contracts: float


class _StubExchange:
    def __init__(self, fill_price: float = 14.2) -> None:
        self.fill_price = fill_price
        self.orders: list[tuple[str, str, float]] = []

    def create_order(self, sym, order_type, side, amount, price=None, params=None):  # type: ignore[no-untyped-def]
        self.orders.append((str(sym), str(side), float(amount)))
        return {
            "id": f"ord-{len(self.orders)}",
            "status": "closed",
            "filled": float(amount),
            "average": float(price or self.fill_price),
        }

    def fetch_open_orders(self, symbol=None):  # type: ignore[no-untyped-def]
        return []


def _base_prices() -> dict[str, float]:
    prices = {
        "BTC/USDT": 60_000.0,
        "ETH/USDT": 2_000.0,
        "SOL/USDT": 100.0,
        "BNB/USDT": 600.0,
        "XRP/USDT": 1.0,
        "ADA/USDT": 0.5,
        "DOGE/USDT": 0.2,
        "AVAX/USDT": 20.0,
    }
    for i in range(40):
        prices[f"ALT{i:02d}/USDT"] = 10.0
    return prices


def test_default_cs_neutral_card_is_paused_zero_capital() -> None:
    state = DashboardState(
        enable_public_market_fetch=False,
        auto_load_saved=False,
        enable_background_worker=False,
        enable_ws_feed=False,
    )
    cs = next(s for s in state._engine.strategies if s.id == "cs-neutral-50")
    assert cs.status == "paused"
    assert cs.allocated_capital == 0.0
    assert cs.tier == "neutral"


def test_low_threshold_rebalance_without_breaking_v5_hysteresis() -> None:
    prices = _base_prices()
    engine = LiveStrategyEngine(list(prices.keys()))
    changes = {k: 0.0 for k in prices}

    for sid in ("futures-pro-v4", "cs-neutral-50"):
        st = next(s for s in engine.strategies if s.id == sid)
        st.allocated_capital = 2_000.0
        engine.toggle_strategy(sid, prices)

    small_targets = {
        "BTC/USDT": 0.025,
        "ETH/USDT": -0.025,
        "SOL/USDT": 0.025,
        "XRP/USDT": -0.025,
    }
    engine.on_market_tick(
        prices,
        changes,
        futures_pro_targets=small_targets,
        cs_neutral_targets=small_targets,
        cs_neutral_meta={"valid_coins": 50, "net_beta": 0.0, "stagger_slots": 3, "rebal_every": 72},
    )

    v5 = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    cs = next(s for s in engine.strategies if s.id == "cs-neutral-50")
    # V5 ignores < 5% entries, while CS50 enters 2.5% legs cleanly via Maker Post-Only
    assert v5.pro_legs == {}
    assert set(cs.pro_legs.keys()) == set(small_targets.keys())
    cs_logs = [lg for lg in engine.logs if lg.strategy_id == "cs-neutral-50"]
    assert cs_logs and all("Post-Only" in lg.order_type for lg in cs_logs)


def test_small_capital_live_adaptation_avoids_sub_min_notional() -> None:
    prices = _base_prices()
    engine = LiveStrategyEngine(list(prices.keys()))
    changes = {k: 0.0 for k in prices}

    cs = next(s for s in engine.strategies if s.id == "cs-neutral-50")
    cs.allocated_capital = 200.0
    engine.toggle_strategy("cs-neutral-50", prices)

    # 40 thin legs of 2.5% -> $5 each if unpruned; small-cap adapter ($10 floor) must prune
    thin_targets: dict[str, float] = {}
    for i in range(20):
        thin_targets[f"ALT{i:02d}/USDT"] = 0.025
        thin_targets[f"ALT{20 + i:02d}/USDT"] = -0.025

    engine.on_market_tick(
        prices,
        changes,
        cs_neutral_targets=thin_targets,
        cs_neutral_meta={"valid_coins": 40, "net_beta": 0.0, "stagger_slots": 3, "rebal_every": 72},
    )
    assert cs.pro_legs
    assert len(cs.pro_legs) < 40
    notionals = [abs(q) * prices[sym] for sym, (q, _) in cs.pro_legs.items()]
    assert min(notionals) >= 9.5
    net_usd = sum(q * prices[sym] for sym, (q, _) in cs.pro_legs.items())
    assert abs(net_usd) < 5.0


def test_coexistence_reconciliation_and_state_persistence() -> None:
    prices = _base_prices()
    engine = LiveStrategyEngine(list(prices.keys()))
    changes = {k: 0.0 for k in prices}

    v5 = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    cs = next(s for s in engine.strategies if s.id == "cs-neutral-50")
    v5.allocated_capital = 2_000.0
    cs.allocated_capital = 2_000.0
    engine.toggle_strategy("futures-pro-v4", prices)
    engine.toggle_strategy("cs-neutral-50", prices)

    # V5 goes long SOL/USDT (+0.10 -> +2 SOL), CS50 goes short SOL/USDT (-0.04 -> -0.8 SOL)
    engine.on_market_tick(
        prices,
        changes,
        futures_pro_targets={"SOL/USDT": 0.10},
        cs_neutral_targets={"SOL/USDT": -0.04, "ETH/USDT": 0.04},
        cs_neutral_meta={"valid_coins": 50, "net_beta": 0.0, "stagger_slots": 3, "rebal_every": 72},
    )
    assert v5.pro_legs["SOL/USDT"][0] > 0
    assert cs.pro_legs["SOL/USDT"][0] < 0

    net_sol = v5.pro_legs["SOL/USDT"][0] + cs.pro_legs["SOL/USDT"][0]
    eth_q = cs.pro_legs["ETH/USDT"][0]
    actual = [
        _MockPos(symbol="SOL/USDT", side="LONG", contracts=abs(net_sol)),
        _MockPos(symbol="ETH/USDT", side="LONG", contracts=abs(eth_q)),
    ]
    report = PositionReconciler().reconcile(engine.strategies, actual, prices)
    assert report.status == "OK"
    assert report.drifts == []

    # Export / import state round-trip preserves cs-neutral-50 legs cleanly
    saved = engine.export_state()
    engine2 = LiveStrategyEngine(list(prices.keys()))
    engine2.import_state(saved)
    cs2 = next(s for s in engine2.strategies if s.id == "cs-neutral-50")
    assert cs2.pro_legs == cs.pro_legs
    assert cs2.allocated_capital == 2_000.0


def test_empty_targets_preserve_legs_and_35pct_hard_stop_triggers() -> None:
    prices = _base_prices()
    engine = LiveStrategyEngine(list(prices.keys()))
    engine.testnet_order_enabled = True
    changes = {k: 0.0 for k in prices}

    cs = next(s for s in engine.strategies if s.id == "cs-neutral-50")
    cs.allocated_capital = 2_000.0
    engine.toggle_strategy("cs-neutral-50", prices)

    # Paper-open initial positions cleanly
    targets = {"ALT00/USDT": 0.04, "ALT01/USDT": -0.04}
    engine.on_market_tick(
        prices,
        changes,
        cs_neutral_targets=targets,
        cs_neutral_meta={"valid_coins": 50, "net_beta": 0.0, "stagger_slots": 3, "rebal_every": 72},
        exchange=None,
    )
    assert set(cs.pro_legs.keys()) == {"ALT00/USDT", "ALT01/USDT"}

    # Empty targets during transient fetch failure must keep existing legs open
    engine.on_market_tick(
        prices,
        changes,
        cs_neutral_targets={},
        cs_neutral_meta={"reason": "fetch_error", "valid_coins": 0},
        exchange=None,
    )
    assert set(cs.pro_legs.keys()) == {"ALT00/USDT", "ALT01/USDT"}

    # Extreme +42% spike against short ALT01 triggers 0.35 emergency hard stop even within cooldown
    prices["ALT01/USDT"] = 14.2
    ex = _StubExchange(fill_price=14.2)
    engine.on_market_tick(
        prices,
        changes,
        cs_neutral_targets=targets,
        cs_neutral_meta={"valid_coins": 50, "net_beta": 0.0, "stagger_slots": 3, "rebal_every": 72},
        exchange=ex,  # type: ignore[arg-type]
    )
    assert "ALT01/USDT" not in cs.pro_legs
    assert "ALT00/USDT" in cs.pro_legs
    assert ex.orders


def test_live_allocation_resize_rebalances_and_zero_exits_cleanly() -> None:
    prices = _base_prices()
    engine = LiveStrategyEngine(list(prices.keys()))
    changes = {k: 0.0 for k in prices}

    v5 = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    cs = next(s for s in engine.strategies if s.id == "cs-neutral-50")
    engine.set_allocation("futures-pro-v4", 10_000.0, allocation_pct=50.0)
    engine.set_allocation("cs-neutral-50", 10_000.0, allocation_pct=30.0)
    engine.toggle_strategy("futures-pro-v4", prices)
    engine.toggle_strategy("cs-neutral-50", prices)

    v5_targets = {"BTC/USDT": 0.20, "ETH/USDT": -0.20}
    cs_targets = {"SOL/USDT": 0.05, "XRP/USDT": -0.05}
    engine.on_market_tick(
        prices,
        changes,
        futures_pro_targets=v5_targets,
        cs_neutral_targets=cs_targets,
        cs_neutral_meta={"valid_coins": 50, "net_beta": 0.0, "stagger_slots": 3, "rebal_every": 72},
    )
    init_btc_qty = v5.pro_legs["BTC/USDT"][0]
    assert init_btc_qty > 0
    assert set(cs.pro_legs.keys()) == {"SOL/USDT", "XRP/USDT"}

    # Running allocation resize without confirm_running=True must fail cleanly
    with pytest.raises(ValueError, match="二次确认"):
        engine.set_allocation("futures-pro-v4", 10_000.0, allocation_pct=20.0)

    # Live-shrink running V5 from 50% ($5,000) to 20% ($2,000): must unlock immediate rebalance
    engine.set_allocation(
        "futures-pro-v4", 10_000.0, allocation_pct=20.0, confirm_running=True
    )
    assert v5.last_trade_mono == 0.0
    engine.on_market_tick(
        prices,
        changes,
        futures_pro_targets=v5_targets,
        cs_neutral_targets=cs_targets,
        cs_neutral_meta={"valid_coins": 50, "net_beta": 0.0, "stagger_slots": 3, "rebal_every": 72},
    )
    assert v5.pro_legs["BTC/USDT"][0] < init_btc_qty * 0.55

    # Dial running cs-neutral-50 down to 0%: must require confirm_running and cleanly close all legs
    with pytest.raises(ValueError, match="二次确认"):
        engine.set_allocation("cs-neutral-50", 10_000.0, allocation_pct=0.0)
    engine.set_allocation("cs-neutral-50", 10_000.0, allocation_pct=0.0, confirm_running=True)
    assert cs.last_trade_mono == 0.0
    engine.on_market_tick(
        prices,
        changes,
        futures_pro_targets=v5_targets,
        cs_neutral_targets=cs_targets,
        cs_neutral_meta={"valid_coins": 50, "net_beta": 0.0, "stagger_slots": 3, "rebal_every": 72},
    )
    assert cs.pro_legs == {}


def test_non_trading_symbol_filtered_and_4140_quarantined_without_market_fallback() -> None:
    prices = _base_prices()
    prices["TON/USDT"] = 3.0
    engine = LiveStrategyEngine(list(prices.keys()))
    engine.testnet_order_enabled = True
    engine.use_maker_orders = True
    changes = {k: 0.0 for k in prices}

    class _FilteredExchange:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str, str, float]] = []
            self.markets: dict[str, dict[str, object]] = {
                f"{sym}:USDT": {
                    "active": True,
                    "info": {"status": "TRADING"},
                    "limits": {"amount": {"min": 0.001}, "cost": {"min": 5.0}},
                }
                for sym in (
                    "BTC/USDT",
                    "ETH/USDT",
                    "SOL/USDT",
                    "XRP/USDT",
                    "ADA/USDT",
                    "DOGE/USDT",
                    "AVAX/USDT",
                    "ALT00/USDT",
                    "ALT01/USDT",
                    "ALT02/USDT",
                )
            }
            self.markets["TON/USDT:USDT"] = {
                "active": False,
                "info": {"status": "SETTLING"},
                "limits": {"amount": {"min": 0.1}, "cost": {"min": 5.0}},
            }

        def fetch_order_book(self, sym: str, limit: int = 5) -> dict[str, list[list[float]]]:
            p = prices.get(sym.replace(":USDT", ""), 10.0)
            return {"bids": [[p * 0.999, 100.0]], "asks": [[p * 1.001, 100.0]]}

        def create_order(self, sym, order_type, side, amount, price=None, params=None):  # type: ignore[no-untyped-def]
            self.calls.append((str(sym), str(order_type), str(side), float(amount)))
            return {
                "id": f"ord-{len(self.calls)}",
                "status": "closed",
                "filled": float(amount),
                "average": float(price or 10.0),
            }

        def fetch_open_orders(self, symbol=None):  # type: ignore[no-untyped-def]
            return []

    cs = next(s for s in engine.strategies if s.id == "cs-neutral-50")
    cs.allocated_capital = 2_000.0
    engine.toggle_strategy("cs-neutral-50", prices)

    ex = _FilteredExchange()
    engine.on_market_tick(
        prices,
        changes,
        cs_neutral_targets={
            "SOL/USDT": 0.05,
            "ETH/USDT": 0.05,
            "BTC/USDT": -0.05,
            "TON/USDT": -0.05,
        },
        cs_neutral_meta={"valid_coins": 50, "net_beta": 0.0, "stagger_slots": 3, "rebal_every": 72},
        exchange=ex,  # type: ignore[arg-type]
    )
    assert "TON/USDT" not in cs.pro_legs
    assert all("TON" not in call[0] for call in ex.calls)
    net_usd = sum(q * prices[sym] for sym, (q, _) in cs.pro_legs.items())
    assert abs(net_usd) < 5.0

    # Part 2: -4140 on GTX maker order must NOT fall back to market and must quarantine symbol
    class _Err4140Exchange:
        def __init__(self) -> None:
            self.create_calls = 0

        def fetch_order_book(self, sym: str, limit: int = 5) -> dict[str, list[list[float]]]:
            return {"bids": [[2.99, 100.0]], "asks": [[3.01, 100.0]]}

        def create_order(self, sym, order_type, side, amount, price=None, params=None):  # type: ignore[no-untyped-def]
            self.create_calls += 1
            msg = 'binance {"code":-4140,"msg":"Invalid symbol status for opening position."}'
            raise RuntimeError(msg)

    errs: list[tuple[str, str, str]] = []
    err_ex = _Err4140Exchange()
    st = LiveStrategyEngine._dispatch_testnet_order(
        err_ex,  # type: ignore[arg-type]
        True,
        "TON/USDT",
        "BUY",
        20.0,
        market_type="future",
        leverage=3,
        order_style="maker_post_only",
        ref_price=3.0,
        sync_exec=True,
        on_order_error=lambda sym, side, reason: (
            errs.append((sym, side, reason)),
            engine._handle_order_error(sym, side, reason),
        ),
    )
    assert st == "FAILED"
    assert err_ex.create_calls == 1
    assert len(errs) == 1
    assert engine.is_symbol_quarantined("TON/USDT")
    assert not engine._passes_live_entry_limits(err_ex, True, "TON/USDT", 20.0, 3.0)  # type: ignore[arg-type]


def test_small_capital_cs50_preserves_beta_neutrality_with_meta_betas() -> None:
    prices = _base_prices()
    engine = LiveStrategyEngine(list(prices.keys()))
    changes = {k: 0.0 for k in prices}

    cs = next(s for s in engine.strategies if s.id == "cs-neutral-50")
    cs.allocated_capital = 800.0
    engine.toggle_strategy("cs-neutral-50", prices)

    targets: dict[str, float] = {}
    betas: dict[str, float] = {}
    for i in range(20):
        c_long = f"ALT{i:02d}"
        c_short = f"ALT{20 + i:02d}"
        w_mag = 0.060 - 0.002 * i
        targets[f"{c_long}/USDT"] = w_mag
        targets[f"{c_short}/USDT"] = -w_mag
        betas[c_long] = 1.6 if i % 2 == 0 else 0.7
        betas[c_short] = 0.6 if i % 2 == 0 else 1.5

    engine.on_market_tick(
        prices,
        changes,
        cs_neutral_targets=targets,
        cs_neutral_meta={
            "valid_coins": 40,
            "net_beta": 0.0,
            "stagger_slots": 3,
            "rebal_every": 72,
            "betas": betas,
        },
    )
    assert cs.pro_legs
    net_usd = sum(q * prices[sym] for sym, (q, _) in cs.pro_legs.items())
    net_beta_usd = sum(
        q * prices[sym] * betas[sym.split("/")[0]] for sym, (q, _) in cs.pro_legs.items()
    )
    assert abs(net_usd) < 5.0
    assert abs(net_beta_usd / cs.allocated_capital) < 0.05


def test_cs50_price_refresh_updates_all_50_coins_and_funding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    state = DashboardState(
        enable_public_market_fetch=True,
        auto_load_saved=False,
        enable_background_worker=False,
        enable_ws_feed=False,
    )
    cs = next(s for s in state._engine.strategies if s.id == "cs-neutral-50")
    cs.allocated_capital = 1_000.0
    cs.status = "running"

    class _PubEx:
        def fapiPublicGetPremiumIndex(self) -> list[dict[str, str]]:
            return [
                {"symbol": "TAOUSDT", "markPrice": "412.5", "lastFundingRate": "0.00025"},
                {"symbol": "1000PEPEUSDT", "markPrice": "0.0123", "lastFundingRate": "-0.0001"},
                {"symbol": "ENAUSDT", "markPrice": "0.88", "lastFundingRate": "0.00015"},
            ]

    monkeypatch.setattr(state, "_get_futures_public_exchange", lambda: _PubEx())
    state._refresh_cs50_prices_async()
    deadline = time.monotonic() + 2.0
    while state._cs50_price_fetching and time.monotonic() < deadline:
        time.sleep(0.01)

    assert state._prices["TAO/USDT"] == pytest.approx(412.5)
    assert state._prices["1000PEPE/USDT"] == pytest.approx(0.0123)
    assert state._prices["ENA/USDT"] == pytest.approx(0.88)
    assert state._funding_rates_pct["TAO/USDT"] == pytest.approx(0.025)
    assert state._funding_rates_pct["1000PEPE/USDT"] == pytest.approx(-0.01)


def test_v5_cs50_opposing_legs_netting_reduce_only_stops_and_reconciler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prices = _base_prices()
    engine = LiveStrategyEngine(list(prices.keys()))
    engine.testnet_order_enabled = True
    engine.use_maker_orders = False
    changes = {k: 0.0 for k in prices}

    v5 = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    cs = next(s for s in engine.strategies if s.id == "cs-neutral-50")
    v5.allocated_capital = 2_000.0
    cs.allocated_capital = 2_000.0
    engine.toggle_strategy("futures-pro-v4", prices)
    engine.toggle_strategy("cs-neutral-50", prices)

    dispatched: list[dict[str, object]] = []

    def _capture_dispatch(
        exchange,
        send_order,
        sym,
        side,
        qty,
        market_type,
        leverage,
        **kwargs,
    ):  # type: ignore[no-untyped-def]
        dispatched.append(
            {
                "sym": sym,
                "side": side,
                "qty": float(qty),
                "reduce_only": bool(kwargs.get("reduce_only", False)),
                "stop_loss_pct": float(kwargs.get("stop_loss_pct", 0.0)),
                "cancel_stop_orders": bool(kwargs.get("cancel_stop_orders", False)),
            }
        )
        return "FILLED"

    monkeypatch.setattr(engine, "_dispatch_testnet_order", _capture_dispatch)
    ex = _StubExchange(fill_price=100.0)

    # Case 1: V5 LONG +1 SOL, CS50 SHORT -2 SOL (net -1). V5 closing +1 moves net -1 -> -2
    # so reduce_only MUST be False to avoid Binance -2022 rejection.
    v5.pro_legs["SOL/USDT"] = (1.0, 100.0)
    cs.pro_legs["SOL/USDT"] = (-2.0, 100.0)
    with engine._lock:
        engine._close_single_pro_leg_locked(v5, "SOL/USDT", prices, ex, True)  # type: ignore[arg-type]
    assert dispatched[-1]["side"] == "SELL"
    assert dispatched[-1]["reduce_only"] is False

    # Case 2: V5 LONG +2 SOL, CS50 SHORT -1 SOL (net +1). V5 closing +2 crosses zero (+1 -> -1)
    # so reduce_only MUST be False.
    v5.pro_legs["SOL/USDT"] = (2.0, 100.0)
    cs.pro_legs["SOL/USDT"] = (-1.0, 100.0)
    with engine._lock:
        engine._close_single_pro_leg_locked(v5, "SOL/USDT", prices, ex, True)  # type: ignore[arg-type]
    assert dispatched[-1]["reduce_only"] is False

    # Case 3: V5 LONG +2 SOL, CS50 LONG +1 SOL (same side, net +3). V5 closing +2 shrinks +3 -> +1
    # so reduce_only MUST stay True.
    v5.pro_legs["SOL/USDT"] = (2.0, 100.0)
    cs.pro_legs["SOL/USDT"] = (1.0, 100.0)
    with engine._lock:
        engine._close_single_pro_leg_locked(v5, "SOL/USDT", prices, ex, True)  # type: ignore[arg-type]
    assert dispatched[-1]["reduce_only"] is True

    # Case 4: V5 opens LONG SOL while CS50 holds SHORT SOL -> exchange stop suppressed & canceled
    v5.pro_legs.clear()
    cs.pro_legs = {"SOL/USDT": (-2.0, 100.0), "ETH/USDT": (0.1, 2000.0)}
    v5.last_trade_mono = 0.0
    dispatched.clear()
    engine.on_market_tick(
        prices,
        changes,
        futures_pro_targets={"SOL/USDT": 0.10},
        cs_neutral_targets={"SOL/USDT": -0.10, "ETH/USDT": 0.10},
        cs_neutral_meta={
            "valid_coins": 50,
            "net_beta": 0.0,
            "stagger_slots": 3,
            "rebal_every": 72,
            "factor_beta_mode": "kalman",
        },
        exchange=ex,  # type: ignore[arg-type]
    )
    sol_orders = [d for d in dispatched if d["sym"] == "SOL/USDT"]
    assert sol_orders and sol_orders[0]["stop_loss_pct"] == 0.0
    assert sol_orders[0]["cancel_stop_orders"] is True
    assert "残差β=kalman" in cs.signal_summary

    # Case 5: Stop reconciler cancels stale V5 exchange stop when CS50 holds opposing leg
    canceled: list[tuple[str, str]] = []
    monkeypatch.setattr(engine, "_has_protective_stop", lambda _ex, _sym, _tag: True)
    monkeypatch.setattr(
        LiveStrategyEngine,
        "_cancel_symbol_stop_orders",
        staticmethod(
            lambda _ex, sym, exchange_lock=None, client_id_prefix="": (
                canceled.append((sym, client_id_prefix)) or 1
            )
        ),
    )
    v5.pro_legs = {"SOL/USDT": (2.0, 100.0)}
    cs.pro_legs = {"SOL/USDT": (-2.0, 100.0)}
    engine._reconcile_stop_orders_unlocked(ex, True, prices)  # type: ignore[arg-type]
    assert canceled and canceled[0][0].startswith("SOL/USDT")

    # Case 6: Exact-zero One-Way Mode netting (V5 +2, CS50 -2, exchange 0) reports OK (no DRIFT)
    rep = PositionReconciler().reconcile(engine.strategies, [], prices)
    assert rep.status == "OK"
    assert rep.drifts == []
    assert rep.gross_mismatches == 1
    assert any("NETTED SOL/USDT" in note for note in rep.dust_symbols)


def test_cs_neutral_env_factor_beta_mode_override(monkeypatch: pytest.MonkeyPatch) -> None:
    from quant.web.state import _build_cs_neutral_cfg_from_env

    monkeypatch.delenv("QUANT_CS_FACTOR_BETA_MODE", raising=False)
    assert _build_cs_neutral_cfg_from_env().factor_beta_mode == "kalman"

    monkeypatch.setenv("QUANT_CS_FACTOR_BETA_MODE", "ols")
    assert _build_cs_neutral_cfg_from_env().factor_beta_mode == "ols"

    monkeypatch.setenv("QUANT_CS_FACTOR_BETA_MODE", "invalid_value")
    assert _build_cs_neutral_cfg_from_env().factor_beta_mode == "kalman"


def test_cs50_10pct_hard_stop_72h_cooldown_and_pre_neutralization_filter() -> None:
    import time

    prices = _base_prices()
    engine = LiveStrategyEngine(list(prices.keys()))
    engine.testnet_order_enabled = True
    engine.use_maker_orders = False
    changes = {k: 0.0 for k in prices}

    cs = next(s for s in engine.strategies if s.id == "cs-neutral-50")
    cs.allocated_capital = 2_000.0
    engine.toggle_strategy("cs-neutral-50", prices)

    targets = {
        "ALT00/USDT": 0.05,
        "ALT01/USDT": 0.05,
        "ALT02/USDT": 0.05,
        "ALT03/USDT": -0.05,
        "ALT04/USDT": -0.05,
        "ALT05/USDT": -0.05,
    }
    meta = {
        "valid_coins": 50,
        "net_beta": 0.0,
        "stagger_slots": 3,
        "rebal_every": 72,
        "leg_hard_stop_pct": 0.10,
    }
    engine.on_market_tick(
        prices,
        changes,
        cs_neutral_targets=targets,
        cs_neutral_meta=meta,
        exchange=None,
    )
    assert set(cs.pro_legs.keys()) == set(targets.keys())

    # ALT00 long drops -12% -> exceeds default 10% leg hard stop -> closes via MARKET (硬止损)
    prices["ALT00/USDT"] = 8.8
    ex = _StubExchange(fill_price=8.8)
    engine.on_market_tick(
        prices,
        changes,
        cs_neutral_targets=targets,
        cs_neutral_meta=meta,
        exchange=ex,  # type: ignore[arg-type]
    )
    assert "ALT00/USDT" not in cs.pro_legs
    assert ex.orders
    assert any("硬止损" in lg.order_type for lg in engine.logs)
    cd = cs.pro_stop_cooldowns.get("ALT00/USDT")
    assert cd is not None
    assert cd[0] == 1
    assert cd[1] > time.monotonic() + 71.0 * 3600.0

    # Next tick (past 300s rebalance throttle) still wants ALT00 long,
    # but ALT00 must remain excluded and remaining legs stay open & balanced.
    cs.last_trade_mono = 0.0
    prices["ALT00/USDT"] = 9.0
    engine.on_market_tick(
        prices,
        changes,
        cs_neutral_targets=targets,
        cs_neutral_meta=meta,
        exchange=None,
    )
    assert "ALT00/USDT" not in cs.pro_legs
    assert len(cs.pro_legs) == 5


def test_cs50_post_exit_anti_ping_pong_cooldown_blocks_same_dir_reentry() -> None:
    import time

    prices = _base_prices()
    engine = LiveStrategyEngine(list(prices.keys()))
    engine.use_maker_orders = False
    changes = {k: 0.0 for k in prices}

    cs = next(s for s in engine.strategies if s.id == "cs-neutral-50")
    cs.allocated_capital = 2_000.0
    engine.toggle_strategy("cs-neutral-50", prices)

    targets_v1 = {
        "ALT00/USDT": 0.05,
        "ALT01/USDT": 0.05,
        "ALT02/USDT": 0.05,
        "ALT03/USDT": -0.05,
        "ALT04/USDT": -0.05,
        "ALT05/USDT": -0.05,
    }
    meta = {
        "valid_coins": 50,
        "net_beta": 0.0,
        "stagger_slots": 3,
        "rebal_every": 72,
        "leg_hard_stop_pct": 0.10,
    }
    engine.on_market_tick(prices, changes, cs_neutral_targets=targets_v1, cs_neutral_meta=meta)
    assert "ALT00/USDT" in cs.pro_legs

    # Rebalance exits ALT00 cleanly (dropped from targets)
    cs.last_trade_mono = 0.0
    targets_v2 = {k: v for k, v in targets_v1.items() if k != "ALT00/USDT"}
    targets_v2["ALT06/USDT"] = 0.05
    engine.on_market_tick(prices, changes, cs_neutral_targets=targets_v2, cs_neutral_meta=meta)
    assert "ALT00/USDT" not in cs.pro_legs
    cd = cs.pro_stop_cooldowns.get("ALT00/USDT")
    assert cd is not None and cd[0] == 1
    assert cd[1] > time.monotonic() + 5.5 * 3600.0

    # 5 minutes later (past 300s throttle), target flips back to +0.05 on ALT00:
    # same-direction re-entry is blocked for 6h!
    cs.last_trade_mono = 0.0
    engine.on_market_tick(prices, changes, cs_neutral_targets=targets_v1, cs_neutral_meta=meta)
    assert "ALT00/USDT" not in cs.pro_legs

    # Opposite-direction flip (-0.05 short on ALT00) clears cooldown and is allowed
    cs.last_trade_mono = 0.0
    targets_flip = dict(targets_v1)
    targets_flip["ALT00/USDT"] = -0.05
    engine.on_market_tick(prices, changes, cs_neutral_targets=targets_flip, cs_neutral_meta=meta)
    assert "ALT00/USDT" in cs.pro_legs
    assert cs.pro_legs["ALT00/USDT"][0] < 0.0
