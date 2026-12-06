"""Integration tests for `cs-neutral-50` live engine, small-capital pruning & reconciler."""

from __future__ import annotations

from dataclasses import dataclass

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
    cs.allocated_capital = 600.0
    engine.toggle_strategy("cs-neutral-50", prices)

    # 40 thin legs of 2.5% -> $15 each if unpruned; small-cap adapter must prune to >= ~$25/leg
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
    assert min(notionals) >= 20.0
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

    # Live-shrink running V5 from 50% ($5,000) to 20% ($2,000): must unlock immediate rebalance
    engine.set_allocation("futures-pro-v4", 10_000.0, allocation_pct=20.0)
    assert v5.last_trade_mono == 0.0
    engine.on_market_tick(
        prices,
        changes,
        futures_pro_targets=v5_targets,
        cs_neutral_targets=cs_targets,
        cs_neutral_meta={"valid_coins": 50, "net_beta": 0.0, "stagger_slots": 3, "rebal_every": 72},
    )
    assert v5.pro_legs["BTC/USDT"][0] < init_btc_qty * 0.55

    # Dial running cs-neutral-50 down to 0%: must cleanly close all open legs
    engine.set_allocation("cs-neutral-50", 10_000.0, allocation_pct=0.0)
    assert cs.last_trade_mono == 0.0
    engine.on_market_tick(
        prices,
        changes,
        futures_pro_targets=v5_targets,
        cs_neutral_targets=cs_targets,
        cs_neutral_meta={"valid_coins": 50, "net_beta": 0.0, "stagger_slots": 3, "rebal_every": 72},
    )
    assert cs.pro_legs == {}
