"""Anti-churn regression tests for the ema-cross-btc live rule rewrite."""

from __future__ import annotations

import time

import pytest

from quant.web import live_engine as le
from quant.web.live_engine import LiveStrategyEngine, TechIndicators

SYMS = ["BTC/USDT", "ETH/USDT", "BNB/USDT", "SOL/USDT", "XRP/USDT"]


class _FakeInd:
    """Mutable indicator source so each eval call sees a controlled signal."""

    def __init__(self) -> None:
        self.bull = True
        self.sep = 0.0020

    def __call__(self, prices: list[float]) -> TechIndicators:  # noqa: ARG002
        cur = prices[-1] if prices else 0.0
        sign = 1.0 if self.bull else -1.0
        return TechIndicators(
            ema_fast=cur * (1.0 + sign * self.sep),
            ema_slow=cur,
            macd_hist=sign,
            rsi=60.0,
            signal_label="测试",
            signal_tone="bull" if self.bull else "bear",
            detail="",
        )


def _setup(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[LiveStrategyEngine, le.RuntimeStrategy, _FakeInd]:
    fake = _FakeInd()
    monkeypatch.setattr(le, "compute_tech_indicators", fake)
    engine = LiveStrategyEngine(SYMS)
    s = next(x for x in engine.strategies if x.id == "ema-cross-btc")
    s.status = "running"
    s.allocated_capital = 1000.0
    dq = engine._ticks["BTC/USDT"]
    dq.clear()
    for _ in range(20):
        dq.append(100.0)
    return engine, s, fake


def _eval(engine: LiveStrategyEngine, s: le.RuntimeStrategy) -> None:
    engine._eval_ema_cross(s, "BTC/USDT", {"BTC/USDT": 100.0}, None, False)


def _debounced(s: le.RuntimeStrategy) -> None:
    s.ema_since_mono = time.monotonic() - (le.EMA_CROSS_CONFIRM_SEC + 1.0)


def test_entry_debounce_and_one_trade_per_streak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, s, fake = _setup(monkeypatch)
    _eval(engine, s)  # streak starts now: debounce blocks entry
    assert s.pos_side == 0
    _debounced(s)
    _eval(engine, s)
    assert s.pos_side == 1
    assert s.trades_count == 1
    # Streak already fired: further identical ticks never re-enter.
    for _ in range(5):
        _eval(engine, s)
    assert s.trades_count == 1


def test_stop_out_closes_and_blocks_reentry_same_streak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, s, fake = _setup(monkeypatch)
    _eval(engine, s)
    _debounced(s)
    _eval(engine, s)
    assert s.pos_side == 1
    entry = s.entry_price
    # Price breaches the 1.2% stop.
    engine._ticks["BTC/USDT"].append(entry * (1.0 - le.EMA_CROSS_STOP_PCT - 0.001))
    _eval(engine, s)
    assert s.pos_side == 0
    assert s.ema_block_until_mono > time.monotonic()
    # Bull streak continues (already fired) -> no churn re-entry even after block.
    s.ema_block_until_mono = 0.0
    for _ in range(5):
        _eval(engine, s)
    assert s.pos_side == 0
    assert s.trades_count == 2  # open + stop close, nothing else


def test_flip_needs_exit_hysteresis_and_fresh_streak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, s, fake = _setup(monkeypatch)
    _eval(engine, s)
    _debounced(s)
    _eval(engine, s)
    assert s.pos_side == 1
    # Weak bear (sep < sep_exit) must NOT close the long.
    fake.bull = False
    fake.sep = (le.EMA_CROSS_SEP_ENTRY + le.EMA_CROSS_SEP_EXIT) / 2.0
    _eval(engine, s)
    assert s.pos_side == 1
    # Strong bear closes the long.
    fake.sep = le.EMA_CROSS_SEP_EXIT + 0.0010
    _eval(engine, s)
    assert s.pos_side == 0
    # But the fresh bear streak is still debouncing -> no same-tick flip.
    assert s.trades_count == 2
    # A new tick resets nothing; make the streak old and cooldown passable, then
    # a NEW streak (state flip back to bull, then bear again) is required to trade.
    s.ema_fired = False
    s.ema_since_mono = time.monotonic() - (le.EMA_CROSS_CONFIRM_SEC + 1.0)
    s.last_trade_mono = 0.0
    _eval(engine, s)
    assert s.pos_side == -1


def test_no_same_direction_reentry_until_new_streak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, s, fake = _setup(monkeypatch)
    _eval(engine, s)
    _debounced(s)
    _eval(engine, s)
    assert s.pos_side == 1
    # Neutral tick (no confirmed side) ends the streak...
    fake.sep = 0.0005  # below entry gate -> raw 0
    _eval(engine, s)
    assert s.ema_state == 0
    # ...then a fresh bull streak may enter again once debounced.
    fake.sep = 0.0020
    _eval(engine, s)
    assert s.ema_state == 1
    assert s.pos_side == 1  # still holding, no duplicate entry
    _debounced(s)
    s.last_trade_mono = 0.0
    _eval(engine, s)
    assert s.trades_count == 1  # position was never closed, no re-open


def test_state_roundtrip_persists_ema_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, s, _fake = _setup(monkeypatch)
    _eval(engine, s)
    _debounced(s)
    _eval(engine, s)
    assert s.ema_fired is True
    s.ema_block_until_mono = time.monotonic() + 600.0
    payload = engine.export_state()
    raw = payload["strategies"]
    assert isinstance(raw, list)
    item = next(x for x in raw if x["id"] == "ema-cross-btc")  # type: ignore[index]
    assert int(item["ema_state"]) == 1  # type: ignore[index]
    assert bool(item["ema_fired"]) is True  # type: ignore[index]
    assert int(item["ema_block_ms"]) > 1_700_000_000_000  # type: ignore[index]

    restored = LiveStrategyEngine(SYMS)
    restored.import_state(payload)
    r = next(x for x in restored.strategies if x.id == "ema-cross-btc")
    assert r.ema_state == 1
    assert r.ema_fired is True
    assert r.ema_block_until_mono > time.monotonic()
