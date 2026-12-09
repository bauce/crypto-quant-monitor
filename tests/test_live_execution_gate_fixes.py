"""Regression tests for the live-execution gate fixes (2026-12-08 audit).

Covered gaps:
1. CS50 live book must keep the staggered row gross instead of being re-solved to cfg gross.
2. Quarantine / tradability gates must never block a risk-reducing order.
3. A tripped risk breaker must block exposure growth but never trap risk.
4. A leg without a live ticker must still be closable.
5. Empty targets must not strand legs when capital is zeroed.
6. Small-capital fallback must stay beta-neutral.
"""

from __future__ import annotations

import time

from quant.strategies.cs_neutral import adapt_weights_for_capital
from quant.web.live_engine import LiveStrategyEngine

SYMS = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT"]


def _wait_until(pred, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


class _RecExchange:
    def __init__(self) -> None:
        self.orders: list[tuple[str, str, float, dict]] = []
        self.markets = {
            f"{s}:USDT": {
                "active": True,
                "limits": {"amount": {"min": 0.001}, "cost": {"min": 5.0}},
            }
            for s in SYMS
        }

    def set_leverage(self, lev: int, sym: str) -> None:
        pass

    def amount_to_precision(self, _sym: str, amt: float) -> str:
        return f"{amt:.6f}"

    def create_order(self, sym, order_type, side, amount, price=None, params=None):  # type: ignore[no-untyped-def]
        self.orders.append((sym, side, float(amount), dict(params or {})))
        return {
            "id": f"o{len(self.orders)}",
            "status": "closed",
            "average": 100.0,
            "filled": amount,
        }


def _v5(engine: LiveStrategyEngine):
    pro = next(s for s in engine.strategies if s.id == "futures-pro-v4")
    pro.status = "running"
    return pro


# --------------------------------------------------------------------------- #1 CS50 gross


def test_cs50_capital_adaptation_keeps_row_gross() -> None:
    """A staggered live row (gross ~0.73) must not be re-solved up to cfg gross_target=1.0."""
    mags = [
        0.045, 0.040, 0.035, 0.030, 0.028, 0.025, 0.022, 0.020, 0.018, 0.016, 0.014, 0.013,
        0.012, 0.011, 0.010, 0.009, 0.008, 0.007, 0.006, 0.005, 0.004, 0.003, 0.002, 0.001,
        0.0005,
    ]
    raw: dict[str, float] = {}
    for i, m in enumerate(mags):
        raw[f"L{i}"] = m
        raw[f"S{i}"] = -m
    for cap, min_leg in ((5_000.0, 25.0), (500.0, 10.0)):
        adapted = adapt_weights_for_capital(
            raw,
            cap,
            betas={c: 1.0 for c in raw},
            min_leg_notional=min_leg,
            gross_target=0.73,
            max_single=0.08,
        )
        assert adapted
        gross = sum(abs(v) for v in adapted.values())
        assert abs(gross - 0.73) < 0.01, f"gross drifted to {gross:.3f} at cap={cap}"
        assert abs(sum(adapted.values())) < 1e-6
        assert min(abs(v) * cap for v in adapted.values()) >= min_leg - 1e-6


def test_small_capital_stays_flat_instead_of_breaking_the_cap() -> None:
    raw = {f"C{i}": (0.03 if i < 25 else -0.03) for i in range(50)}
    betas = {c: (1.6 if i % 2 == 0 else 0.6) for i, c in enumerate(raw)}
    # $60 * 8% = $4.80 per leg is below the $10 minimum, so no cap-respecting book exists:
    # stay flat rather than concentrating into a few oversized legs.
    assert (
        adapt_weights_for_capital(
            raw, 60.0, betas=betas, min_leg_notional=10.0, gross_target=1.0, max_single=0.08
        )
        == {}
    )
    adapted = adapt_weights_for_capital(
        raw, 5_000.0, betas=betas, min_leg_notional=10.0, gross_target=1.0, max_single=0.08
    )
    assert adapted
    assert max(abs(v) for v in adapted.values()) <= 0.08 + 1e-9
    net_beta = sum(v * betas[c] for c, v in adapted.items())
    assert abs(net_beta) < 0.05, f"book left net beta {net_beta:+.3f}"


# --------------------------------------------------------------------------- #2 quarantine


def test_quarantine_never_blocks_protective_exit() -> None:
    """Opposing cross-strategy leg makes acct_reduce_only False; a quarantined symbol
    must still be closable by a stop/exit."""
    engine = LiveStrategyEngine(SYMS)
    engine.use_maker_orders = False
    pro = _v5(engine)
    pro.allocated_capital = 5_000.0
    pro.pro_legs["BTC/USDT"] = (10.0, 100.0)  # +$1,000
    pro.last_trade_mono = 0.0

    cs = next(s for s in engine.strategies if s.id == "cs-neutral-50")
    cs.status = "running"
    cs.allocated_capital = 5_000.0
    cs.pro_legs["BTC/USDT"] = (-30.0, 100.0)  # -$3,000 -> account net -2,000

    engine.quarantine_symbol("BTC/USDT")
    ex = _RecExchange()
    engine.on_market_tick(
        {s: 100.0 for s in SYMS},
        {s: 0.0 for s in SYMS},
        futures_pro_targets={"BTC/USDT": 0.0},
        exchange=ex,  # type: ignore[arg-type]
        is_sandbox=True,
    )
    assert _wait_until(lambda: len(ex.orders) >= 1)
    assert ex.orders[0][0].startswith("BTC/USDT")
    assert ex.orders[0][1] == "sell"
    assert "BTC/USDT" not in pro.pro_legs


def test_quarantine_still_blocks_new_entry() -> None:
    engine = LiveStrategyEngine(SYMS)
    engine.use_maker_orders = False
    pro = _v5(engine)
    pro.allocated_capital = 5_000.0
    pro.last_trade_mono = 0.0
    engine.quarantine_symbol("BTC/USDT")
    ex = _RecExchange()
    engine.on_market_tick(
        {s: 100.0 for s in SYMS},
        {s: 0.0 for s in SYMS},
        futures_pro_targets={"BTC/USDT": 0.40},
        exchange=ex,  # type: ignore[arg-type]
        is_sandbox=True,
    )
    time.sleep(0.15)
    assert ex.orders == []
    assert "BTC/USDT" not in pro.pro_legs


# --------------------------------------------------------------------------- #3 risk halt


def test_risk_halted_allows_trim_but_blocks_increase() -> None:
    engine = LiveStrategyEngine(SYMS)
    engine.use_maker_orders = False
    pro = _v5(engine)
    pro.allocated_capital = 5_000.0
    pro.pro_legs["BTC/USDT"] = (10.0, 100.0)  # +$1,000 (0.20x)
    pro.pro_legs["ETH/USDT"] = (10.0, 100.0)  # +$1,000 (0.20x)
    pro.last_trade_mono = 0.0
    engine.risk_halted = True
    ex = _RecExchange()
    engine.on_market_tick(
        {s: 100.0 for s in SYMS},
        {s: 0.0 for s in SYMS},
        # BTC trims 0.20 -> 0.05 (de-risk); ETH grows 0.20 -> 0.60 (blocked)
        futures_pro_targets={"BTC/USDT": 0.05, "ETH/USDT": 0.60},
        exchange=ex,  # type: ignore[arg-type]
        is_sandbox=True,
    )
    assert _wait_until(lambda: len(ex.orders) >= 1)
    time.sleep(0.1)
    # Only BTC traded (trim + its exchange-side protective stop); ETH growth stayed blocked
    assert all(o[0] == "BTC/USDT:USDT" for o in ex.orders)
    assert ex.orders[0][1] == "sell"
    assert abs(ex.orders[0][2] - 7.5) < 0.05  # 10 -> 2.5 units
    assert "ETH/USDT" in pro.pro_legs
    assert abs(pro.pro_legs["BTC/USDT"][0]) < 10.0


# --------------------------------------------------------------------------- #4 stale price


def test_missing_ticker_still_allows_flatten_but_not_entry() -> None:
    engine = LiveStrategyEngine(SYMS)
    engine.use_maker_orders = False
    pro = _v5(engine)
    pro.allocated_capital = 5_000.0
    pro.pro_legs["BTC/USDT"] = (10.0, 100.0)
    pro.last_trade_mono = 0.0
    ex = _RecExchange()
    prices = {"ETH/USDT": 100.0, "BNB/USDT": 100.0}  # BTC & SOL tickers missing
    engine.on_market_tick(
        prices,
        {s: 0.0 for s in SYMS},
        futures_pro_targets={"BTC/USDT": 0.0, "SOL/USDT": 0.40},
        exchange=ex,  # type: ignore[arg-type]
        is_sandbox=True,
    )
    assert _wait_until(lambda: len(ex.orders) >= 1)
    time.sleep(0.15)
    # Held BTC flattens off entry_p; the SOL entry has no ticker and must be skipped
    assert all(o[0] == "BTC/USDT:USDT" for o in ex.orders)
    assert "BTC/USDT" not in pro.pro_legs
    assert "SOL/USDT" not in pro.pro_legs


# --------------------------------------------------------------------------- #5 empty targets


def test_empty_targets_with_zero_capital_still_flattens() -> None:
    engine = LiveStrategyEngine(SYMS)
    engine.use_maker_orders = False
    pro = _v5(engine)
    pro.allocated_capital = 0.0
    pro.pro_legs["BTC/USDT"] = (10.0, 100.0)
    pro.last_trade_mono = 0.0
    ex = _RecExchange()
    engine.on_market_tick(
        {s: 100.0 for s in SYMS},
        {s: 0.0 for s in SYMS},
        futures_pro_targets={},
        exchange=ex,  # type: ignore[arg-type]
        is_sandbox=True,
    )
    assert _wait_until(lambda: "BTC/USDT" not in pro.pro_legs)
    assert ex.orders and ex.orders[0][1] == "sell"
