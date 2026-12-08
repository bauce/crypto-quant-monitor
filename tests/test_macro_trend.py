"""Unit & live-engine integration tests for `quant.strategies.macro_trend`."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.backtest.futures_engine import verify_extension_invariance, verify_zero_lookahead
from quant.strategies.macro_trend import (
    MACRO_TREND_MAJORS,
    MacroTrendConfig,
    compute_live_macro_trend_targets,
    generate_macro_trend_weights,
)
from quant.web.live_engine import LiveStrategyEngine
from quant.web.reconciler import PositionReconciler
from quant.web.state import DashboardState, _build_macro_trend_cfg_from_env


def _make_majors_panel(
    n_bars: int = 1600,
    *,
    drifts: dict[str, float] | None = None,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-10-01", periods=n_bars, freq="1h", tz="UTC")
    mkt = rng.normal(0.0, 0.004, size=n_bars)
    drifts = drifts or {"BTC": 0.0005, "ETH": 0.0004, "SOL": 0.0006, "BNB": 0.0003}

    out: dict[str, pd.DataFrame] = {}
    for c in MACRO_TREND_MAJORS:
        r = drifts.get(c, 0.0) + mkt + rng.normal(0.0, 0.004, size=n_bars)
        close = 100.0 * np.exp(np.cumsum(r))
        high = close * (1.0 + np.abs(rng.normal(0.002, 0.001, size=n_bars)))
        low = close * (1.0 - np.abs(rng.normal(0.002, 0.001, size=n_bars)))
        open_p = np.roll(close, 1)
        open_p[0] = 100.0
        out[c] = pd.DataFrame(
            {
                "open": open_p,
                "high": high,
                "low": low,
                "close": close,
                "volume": rng.uniform(1e5, 1e6, size=n_bars),
            },
            index=idx,
        )
    return out


def test_macro_trend_zero_lookahead_and_extension_invariance() -> None:
    panel = _make_majors_panel(n_bars=1500, seed=7)
    for ss in (0.0, 0.40):
        cfg = MacroTrendConfig(short_scale=ss)

        def _sig_fn(sub: dict[str, pd.DataFrame], *, _c: MacroTrendConfig = cfg) -> pd.DataFrame:
            return generate_macro_trend_weights(sub, _c)

        assert verify_zero_lookahead(_sig_fn, panel, cutoff_ratio=0.82)
        assert verify_extension_invariance(_sig_fn, panel, cut_fracs=(0.78, 0.88))


def test_macro_trend_asymmetric_long_cash_and_btc_gated_shorts() -> None:
    # 1. Bull market on BTC + ETH/SOL/BNB -> all positive weights within caps
    bull = _make_majors_panel(
        n_bars=1500,
        drifts={"BTC": 0.0008, "ETH": 0.0007, "SOL": 0.0009, "BNB": 0.0006},
        seed=11,
    )
    cfg = MacroTrendConfig(short_scale=0.40)
    w_bull = generate_macro_trend_weights(bull, cfg)
    last_bull = w_bull.iloc[-1]
    assert (last_bull > 0.0).all()
    assert float(last_bull.abs().sum()) <= cfg.max_gross_leverage + 1e-9
    assert float(last_bull.abs().max()) <= cfg.max_single_weight + 1e-9

    # 2. BTC bullish while SOL falls -> BTC gate blocks SOL short (stays 0.0 cash!)
    mixed = _make_majors_panel(
        n_bars=1500,
        drifts={"BTC": 0.0009, "ETH": 0.0006, "SOL": -0.0012, "BNB": 0.0004},
        seed=13,
    )
    w_mixed = generate_macro_trend_weights(mixed, cfg)
    assert float(w_mixed["BTC"].iloc[-1]) > 0.0
    assert float(w_mixed["SOL"].iloc[-1]) == 0.0

    # 3. Bear market across BTC + majors -> light defensive shorts when short_scale=0.40,
    #    pure 0.0 cash when short_scale=0.0
    bear = _make_majors_panel(
        n_bars=1500,
        drifts={"BTC": -0.0009, "ETH": -0.0010, "SOL": -0.0011, "BNB": -0.0008},
        seed=17,
    )
    w_bear_asym = generate_macro_trend_weights(bear, cfg)
    w_bear_long_only = generate_macro_trend_weights(bear, MacroTrendConfig(short_scale=0.0))
    assert (w_bear_asym.iloc[-1] < 0.0).all()
    assert float(w_bear_asym.iloc[-1].abs().sum()) < float(last_bull.abs().sum())
    assert float(w_bear_long_only.iloc[-1].abs().sum()) == 0.0


def test_compute_live_macro_trend_targets_slide_invariance_and_degradation() -> None:
    panel = _make_majors_panel(n_bars=1600, seed=21)
    cfg = MacroTrendConfig()

    # Short history degrades cleanly with insufficient_data
    short_panel = {c: df.iloc[:500] for c, df in panel.items()}
    t_short, m_short = compute_live_macro_trend_targets(short_panel, cfg)
    assert t_short == {}
    assert m_short["reason"] == "insufficient_data"

    # UTC-anchored start makes front-trimmed same-end windows identical
    sub_a = {c: df.iloc[5:1505] for c, df in panel.items()}
    sub_b = {c: df.iloc[6:1505] for c, df in panel.items()}
    t_a, m_a = compute_live_macro_trend_targets(sub_a, cfg)
    t_b, _ = compute_live_macro_trend_targets(sub_b, cfg)
    assert m_a["reason"] == "ok"
    assert m_a["btc_regime"] in ("bull", "bear")
    assert set(t_a.keys()) == {"BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT"}
    max_diff = max(abs(t_a[k] - t_b[k]) for k in t_a)
    assert max_diff < 1e-4


def test_macro_trend_live_engine_execution_coexistence_and_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = DashboardState(
        enable_public_market_fetch=False,
        auto_load_saved=False,
        enable_background_worker=False,
        enable_ws_feed=False,
    )
    mt = next(s for s in state._engine.strategies if s.id == "macro-trend-majors")
    assert mt.status == "paused"
    assert mt.allocated_capital == 0.0
    assert mt.tier == "aggressive"

    prices = {"BTC/USDT": 60_000.0, "ETH/USDT": 2_000.0, "SOL/USDT": 100.0, "BNB/USDT": 600.0}
    changes = {k: 0.0 for k in prices}
    engine = LiveStrategyEngine(list(prices.keys()))
    mt_e = next(s for s in engine.strategies if s.id == "macro-trend-majors")
    cs_e = next(s for s in engine.strategies if s.id == "cs-neutral-50")
    mt_e.allocated_capital = 2_000.0
    cs_e.allocated_capital = 2_000.0
    engine.toggle_strategy("macro-trend-majors", prices)
    engine.toggle_strategy("cs-neutral-50", prices)

    engine.on_market_tick(
        prices,
        changes,
        macro_trend_targets={"BTC/USDT": 0.30, "SOL/USDT": 0.25, "ETH/USDT": 0.0, "BNB/USDT": 0.0},
        macro_trend_meta={"valid_coins": 4, "btc_regime": "bull", "short_scale": 0.40},
        cs_neutral_targets={"SOL/USDT": -0.25, "ETH/USDT": 0.25},
        cs_neutral_meta={"valid_coins": 50, "net_beta": 0.0, "stagger_slots": 3, "rebal_every": 72},
    )
    assert mt_e.pro_legs["BTC/USDT"][0] > 0
    assert mt_e.pro_legs["SOL/USDT"][0] > 0
    assert cs_e.pro_legs["SOL/USDT"][0] < 0
    assert "4主流 2槽/24h BTC=多头 空系数=0.40" in mt_e.signal_summary

    # SOL legs net to 0 (MacroTrend +0.25 vs CS50 -0.25) -> reconciler sees OK when exchange has
    # only BTC LONG & ETH LONG!
    class _Pos:
        def __init__(self, sym: str, side: str, contracts: float) -> None:
            self.symbol = sym
            self.side = side
            self.contracts = contracts

    actual = [
        _Pos("BTC/USDT", "LONG", abs(mt_e.pro_legs["BTC/USDT"][0])),
        _Pos("ETH/USDT", "LONG", abs(cs_e.pro_legs["ETH/USDT"][0])),
    ]
    rep = PositionReconciler().reconcile(engine.strategies, actual, prices)
    assert rep.status == "OK"

    # Zero-capital resize cleanly unwinds all MacroTrend legs
    engine.set_allocation("macro-trend-majors", 10_000.0, allocation_pct=0.0, confirm_running=True)
    engine.on_market_tick(
        prices,
        changes,
        macro_trend_targets={"BTC/USDT": 0.30, "SOL/USDT": 0.25},
        macro_trend_meta={"valid_coins": 4, "btc_regime": "bull", "short_scale": 0.40},
    )
    assert mt_e.pro_legs == {}

    # Env override helper
    monkeypatch.delenv("QUANT_MACRO_SHORT_SCALE", raising=False)
    assert _build_macro_trend_cfg_from_env().short_scale == pytest.approx(0.40)
    monkeypatch.setenv("QUANT_MACRO_SHORT_SCALE", "0.50")
    assert _build_macro_trend_cfg_from_env().short_scale == pytest.approx(0.50)
    monkeypatch.setenv("QUANT_MACRO_SHORT_SCALE", "bad")
    assert _build_macro_trend_cfg_from_env().short_scale == pytest.approx(0.40)


def test_macro_trend_stagger_slots_causality_and_bounds() -> None:
    from fastapi.testclient import TestClient

    from quant.web.server import create_app

    panel = _make_majors_panel(n_bars=1500, seed=31)
    for slots in (2, 3):
        cfg = MacroTrendConfig(stagger_slots=slots)

        def _sig_fn(sub: dict[str, pd.DataFrame], *, _c: MacroTrendConfig = cfg) -> pd.DataFrame:
            return generate_macro_trend_weights(sub, _c)

        assert verify_zero_lookahead(_sig_fn, panel, cutoff_ratio=0.82)
        assert verify_extension_invariance(_sig_fn, panel, cut_fracs=(0.78, 0.88))

        w = generate_macro_trend_weights(panel, cfg)
        assert float(w.abs().sum(axis=1).max()) <= cfg.max_gross_leverage + 1e-9

    _, meta = compute_live_macro_trend_targets(panel, MacroTrendConfig())
    assert meta["stagger_slots"] == 2
    assert meta["rebalance_every"] == 24

    state = DashboardState(
        enable_public_market_fetch=False,
        auto_load_saved=False,
        enable_background_worker=False,
        enable_ws_feed=False,
    )
    client = TestClient(create_app(state))
    assert (
        client.post(
            "/api/strategies/macro-trend-majors/params",
            json={"params": {"stagger_slots": 3}},
        ).status_code
        == 200
    )
    assert state._macro_trend_cfg.stagger_slots == 3
    assert (
        client.post(
            "/api/strategies/macro-trend-majors/params",
            json={"params": {"stagger_slots": 5}},
        ).status_code
        == 400
    )
