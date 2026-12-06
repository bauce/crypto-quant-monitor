"""Unit & integration tests for the reduce-only FuturesPro V5 crowding risk-throttle."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant.backtest.futures_engine import verify_extension_invariance, verify_zero_lookahead
from quant.strategies.futures_pro import (
    FuturesProConfig,
    compute_crowding_scores,
    generate_futures_pro_weights,
)
from quant.web.live_engine import LiveStrategyEngine
from quant.web.state import DashboardState, _build_futures_pro_cfg_from_env

SYMS_8 = ["BTC", "ETH", "SOL", "BNB", "XRP", "DOGE", "AVAX", "SUI"]


def _fast_v5_cfg(**overrides: object) -> FuturesProConfig:
    params: dict[str, object] = {
        "slow_horizons": (48, 96),
        "fast_confirm_span": 8,
        "mid_confirm_span": 24,
        "donchian_window": 48,
        "atr_window": 16,
        "vol_span": 24,
        "btc_fast_span": 12,
        "btc_slow_span": 48,
        "st_warmup_bars": 48,
        "crowding_warmup_bars": 60,
    }
    params.update(overrides)
    return FuturesProConfig(**params)  # type: ignore[arg-type]


def _synthetic_universe_with_derivs(
    n_bars: int = 520, seed: int = 101
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.Series]]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n_bars, freq="1h", tz="UTC")
    ohlcv: dict[str, pd.DataFrame] = {}
    funding: dict[str, pd.Series] = {}
    fund_idx = idx[::8]

    for i, sym in enumerate(SYMS_8):
        drift = 0.0012 if i < 5 else -0.0008
        rets = rng.normal(drift, 0.009, size=n_bars)
        close = 100.0 * np.exp(np.cumsum(rets))
        open_p = np.concatenate([[close[0]], close[:-1]])
        high = np.maximum(open_p, close) * 1.004
        low = np.minimum(open_p, close) * 0.996

        oi = 10_000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.008, size=n_bars)))
        ls = np.exp(rng.normal(0.0, 0.08, size=n_bars))
        prem = rng.normal(0.0002, 0.0003, size=n_bars)
        fr = rng.normal(0.0001, 0.00005, size=len(fund_idx))

        # Inject market-wide positive and negative extreme crowding bursts in both prefix & suffix
        # so zero-lookahead, reduce-only, and latch-release invariants are all exercised.
        if n_bars >= 260:
            oi[240:255] *= np.exp(np.linspace(0.05, 0.40, 15))
            ls[240:255] *= 1.8
            prem[240:255] += 0.0030
        if n_bars >= 410:
            oi[390:405] *= np.exp(np.linspace(0.05, 0.40, 15))
            ls[390:405] *= 0.45
            prem[390:405] -= 0.0035

        ohlcv[sym] = pd.DataFrame(
            {
                "open": open_p,
                "high": high,
                "low": low,
                "close": close,
                "volume": 1000.0,
                "sum_open_interest": oi,
                "count_long_short_ratio": ls,
                "premium_close": prem,
            },
            index=idx,
        )
        funding[sym] = pd.Series(fr, index=fund_idx, dtype=float)

    return ohlcv, funding


def _make_state(db_dir: Path, name: str = "crowding_test.db") -> DashboardState:
    db_dir.mkdir(parents=True, exist_ok=True)
    return DashboardState(
        seed=7,
        enable_public_market_fetch=False,
        database_url=f"sqlite:///{db_dir / name}",
        auto_load_saved=False,
        enable_background_worker=False,
        enable_ws_feed=False,
    )


@pytest.mark.parametrize("scope", ["mkt_all_5m", "hybrid_mkt", "5m_only"])
def test_crowding_throttle_strict_reduce_only_invariants(scope: str) -> None:
    universe, funding = _synthetic_universe_with_derivs(n_bars=520, seed=11)
    idx = universe["BTC"].index
    cs = compute_crowding_scores(universe, idx, funding_map=funding, coins=SYMS_8)

    cfg_base = _fast_v5_cfg(crowding_scope="off")
    cfg_throt = _fast_v5_cfg(crowding_scope=scope, crowding_enter_thr=0.55, crowding_exit_thr=0.15)
    info: dict[str, object] = {}

    w_base = generate_futures_pro_weights(universe, cfg_base)
    w_throt = generate_futures_pro_weights(
        universe, cfg_throt, crowding_scores=cs, crowding_info_out=info
    )

    assert info.get("active") is True
    assert info.get("scope") == scope

    wb = w_base.to_numpy(dtype=float)
    wt = w_throt.to_numpy(dtype=float)
    assert np.all(np.abs(wt) <= np.abs(wb) + 1e-12)
    assert np.all(wt * wb >= -1e-12)
    assert np.all(np.abs(wt).sum(axis=1) <= cfg_throt.max_gross_leverage + 1e-12)
    zero_mask = wb == 0.0
    assert np.all(wt[zero_mask] == 0.0)

    active_mask = np.abs(wb) > 1e-6
    throttled_mask = active_mask & (np.abs(wt) < np.abs(wb) - 1e-6)
    assert int(throttled_mask.sum()) > 0


@pytest.mark.parametrize("scope", ["mkt_all_5m", "hybrid_mkt"])
def test_crowding_throttle_zero_lookahead_and_extension_invariance(scope: str) -> None:
    universe, funding = _synthetic_universe_with_derivs(n_bars=700, seed=29)
    cfg = _fast_v5_cfg(crowding_scope=scope, crowding_enter_thr=0.55, crowding_exit_thr=0.15)
    cfg_base = _fast_v5_cfg(crowding_scope="off")

    def _run_all(
        d: dict[str, pd.DataFrame], fund: dict[str, pd.Series] | None = None
    ) -> pd.DataFrame:
        ref_idx = pd.DataFrame({k: v["close"] for k, v in d.items()}).sort_index().index
        cs = compute_crowding_scores(d, ref_idx, funding_map=fund or funding, coins=SYMS_8)
        return generate_futures_pro_weights(d, cfg, crowding_scores=cs)

    assert verify_zero_lookahead(lambda d: _run_all(d), universe, cutoff_ratio=0.70) is True
    assert (
        verify_extension_invariance(lambda d: _run_all(d), universe, cut_fracs=(0.55, 0.75)) is True
    )

    # Also mutate derivative & funding columns exclusively after cutoff_ratio and confirm
    # prefix weights remain bit-identical while prefix itself has active throttling.
    w_orig = _run_all(universe)
    w_base = generate_futures_pro_weights(universe, cfg_base)
    cutoff = int(len(w_orig) * 0.70)
    cutoff_ts = w_orig.index[cutoff]
    assert float(w_orig.iloc[:cutoff].abs().sum().sum()) > 10.0
    prefix_cuts = (
        np.abs(w_orig.iloc[:cutoff].to_numpy()) < np.abs(w_base.iloc[:cutoff].to_numpy()) - 1e-6
    ).sum()
    assert int(prefix_cuts) > 0

    mut_u: dict[str, pd.DataFrame] = {}
    mut_f: dict[str, pd.Series] = {}
    for sym, df in universe.items():
        m = df.copy()
        mask = m.index > cutoff_ts
        m.loc[mask, "sum_open_interest"] = m.loc[mask, "sum_open_interest"] * 3.5
        m.loc[mask, "count_long_short_ratio"] = m.loc[mask, "count_long_short_ratio"] * 2.2
        m.loc[mask, "premium_close"] = m.loc[mask, "premium_close"] + 0.015
        mut_u[sym] = m

        fs = funding[sym].copy()
        fs.loc[fs.index > cutoff_ts] = 0.01
        mut_f[sym] = fs

    w_mut = _run_all(mut_u, mut_f)
    pd.testing.assert_frame_equal(
        w_orig.iloc[: cutoff + 1],
        w_mut.iloc[: cutoff + 1],
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )


def test_backwards_compatibility_and_env_config(monkeypatch: pytest.MonkeyPatch) -> None:
    universe, _ = _synthetic_universe_with_derivs(n_bars=400, seed=5)
    w_default_none = generate_futures_pro_weights(universe, _fast_v5_cfg())
    w_off = generate_futures_pro_weights(universe, _fast_v5_cfg(crowding_scope="off"))
    pd.testing.assert_frame_equal(w_default_none, w_off, rtol=1e-12, atol=1e-12)

    cfg_m5 = FuturesProConfig(crowding_scope="mkt_all_5m")
    cfg_hyb_s = FuturesProConfig(crowding_scope="hybrid_mkt")
    cfg_5m = FuturesProConfig(crowding_scope="5m_only")
    assert cfg_m5.resolved_crowding_thresholds() == (0.90, 0.25)
    assert cfg_hyb_s.resolved_crowding_thresholds() == (1.35, 0.35)
    assert cfg_5m.resolved_crowding_thresholds() == (1.35, 0.35)

    for env_k in (
        "QUANT_CROWDING_SCOPE",
        "QUANT_CROWDING_ENTER_THR",
        "QUANT_CROWDING_EXIT_THR",
        "QUANT_CROWDING_CUT_MULT",
        "QUANT_CROWDING_MAX_HOLD",
    ):
        monkeypatch.delenv(env_k, raising=False)
    cfg_def = _build_futures_pro_cfg_from_env()
    assert cfg_def.crowding_scope == "mkt_all_5m"
    assert cfg_def.resolved_crowding_thresholds() == (0.90, 0.25)

    monkeypatch.setenv("QUANT_CROWDING_SCOPE", "hybrid_mkt")
    monkeypatch.setenv("QUANT_CROWDING_CUT_MULT", "0.40")
    monkeypatch.setenv("QUANT_CROWDING_MAX_HOLD", "24")
    cfg_hyb = _build_futures_pro_cfg_from_env()
    assert cfg_hyb.crowding_scope == "hybrid_mkt"
    assert cfg_hyb.resolved_crowding_thresholds() == (1.35, 0.35)
    assert cfg_hyb.crowding_cut_mult == 0.40
    assert cfg_hyb.crowding_max_hold == 24

    monkeypatch.setenv("QUANT_CROWDING_SCOPE", "off")
    assert _build_futures_pro_cfg_from_env().crowding_scope == "off"

    monkeypatch.setenv("QUANT_CROWDING_SCOPE", "unknown_mode")
    assert _build_futures_pro_cfg_from_env().crowding_scope == "mkt_all_5m"


def test_fetch_major_crowding_scores_majors_only_causal_and_graceful_fallback(
    tmp_path: Path,
) -> None:
    universe, _ = _synthetic_universe_with_derivs(n_bars=260, seed=19)
    idx = universe["BTC"].index
    common_end = idx[-1]
    now_utc = common_end + pd.Timedelta(minutes=10)

    class _MockFuturesDerivExchange:
        def __init__(self, *, inject_future: bool = False, stale_hours: int = 0) -> None:
            self.queried_syms: list[str] = []
            self.inject_future = inject_future
            self.stale_hours = stale_hours

        def _active_idx(self) -> pd.DatetimeIndex:
            return idx - pd.Timedelta(hours=self.stale_hours) if self.stale_hours else idx

        def fapiDataGetOpenInterestHist(self, params: dict[str, object]) -> list[dict[str, object]]:
            sym = str(params["symbol"])
            self.queried_syms.append(sym)
            use_idx = self._active_idx()
            rows = [
                {
                    "symbol": sym,
                    "sumOpenInterest": float(10_000.0 + i * 25.0),
                    "timestamp": int((ts + pd.Timedelta(hours=1)).timestamp() * 1000),
                }
                for i, ts in enumerate(use_idx)
            ]
            if self.inject_future:
                rows.append(
                    {
                        "symbol": sym,
                        "sumOpenInterest": 999_999.0,
                        "timestamp": int((common_end + pd.Timedelta(hours=3)).timestamp() * 1000),
                    }
                )
            return rows

        def fapiDataGetGlobalLongShortAccountRatio(
            self, params: dict[str, object]
        ) -> list[dict[str, object]]:
            sym = str(params["symbol"])
            self.queried_syms.append(sym)
            use_idx = self._active_idx()
            rows = [
                {
                    "symbol": sym,
                    "longShortRatio": float(1.0 + 0.002 * (i % 17)),
                    "timestamp": int((ts + pd.Timedelta(hours=1)).timestamp() * 1000),
                }
                for i, ts in enumerate(use_idx)
            ]
            if self.inject_future:
                rows.append(
                    {
                        "symbol": sym,
                        "longShortRatio": 8.0,
                        "timestamp": int((common_end + pd.Timedelta(hours=3)).timestamp() * 1000),
                    }
                )
            return rows

        def fapiPublicGetPremiumIndexKlines(
            self, params: dict[str, object]
        ) -> list[list[object]]:
            sym = str(params["symbol"])
            self.queried_syms.append(sym)
            use_idx = self._active_idx()
            rows: list[list[object]] = [
                [int(ts.timestamp() * 1000), "0.0001", "0.0002", "0.0", "0.00015", "0"]
                for ts in use_idx
            ]
            if self.inject_future:
                rows.append(
                    [
                        int((common_end + pd.Timedelta(hours=2)).timestamp() * 1000),
                        "0.0",
                        "0.05",
                        "0.0",
                        "0.05",
                        "0",
                    ]
                )
            return rows

        def fapiPublicGetFundingRate(self, params: dict[str, object]) -> list[dict[str, object]]:
            sym = str(params["symbol"])
            self.queried_syms.append(sym)
            rows = [
                {
                    "symbol": sym,
                    "fundingTime": int(ts.timestamp() * 1000),
                    "fundingRate": 0.0001,
                }
                for ts in idx[::8]
            ]
            if self.inject_future:
                rows.append(
                    {
                        "symbol": sym,
                        "fundingTime": int((common_end + pd.Timedelta(hours=3)).timestamp() * 1000),
                        "fundingRate": 0.02,
                    }
                )
            return rows

    state_clean = _make_state(tmp_path / "clean")
    ex_clean = _MockFuturesDerivExchange(inject_future=False)
    scores_clean, info_clean = state_clean._fetch_major_crowding_scores(
        ex_clean, universe, common_end, now_utc  # type: ignore[arg-type]
    )
    assert info_clean == {}
    assert scores_clean is not None
    assert set(scores_clean.keys()) == {"BTC", "ETH", "SOL", "BNB", "XRP"}
    assert set(ex_clean.queried_syms) == {
        "BTCUSDT",
        "ETHUSDT",
        "SOLUSDT",
        "BNBUSDT",
        "XRPUSDT",
    }

    # Injecting records after common_end+1h must not alter computed scores at common_end
    state_fut = _make_state(tmp_path / "fut")
    ex_fut = _MockFuturesDerivExchange(inject_future=True)
    scores_fut, info_fut = state_fut._fetch_major_crowding_scores(
        ex_fut, universe, common_end, now_utc  # type: ignore[arg-type]
    )
    assert info_fut == {}
    assert scores_fut is not None
    for coin in ("BTC", "ETH", "SOL", "BNB", "XRP"):
        pd.testing.assert_series_equal(scores_clean[coin], scores_fut[coin], atol=1e-12)

    # Stale derivatives (>2h older than bar_close) -> graceful fallback (None, active=False)
    state_stale = _make_state(tmp_path / "stale")
    ex_stale = _MockFuturesDerivExchange(stale_hours=6)
    scores_stale, info_stale = state_stale._fetch_major_crowding_scores(
        ex_stale, universe, common_end, now_utc  # type: ignore[arg-type]
    )
    assert scores_stale is None
    assert info_stale.get("active") is False
    assert info_stale.get("reason") == "insufficient_majors"

    # Exchange without fapiData* endpoints -> graceful fallback without exception
    class _BareExchange:
        pass

    state_bare = _make_state(tmp_path / "bare")
    scores_bare, info_bare = state_bare._fetch_major_crowding_scores(
        _BareExchange(), universe, common_end, now_utc  # type: ignore[arg-type]
    )
    assert scores_bare is None
    assert info_bare.get("active") is False

    # DashboardState.get_micro_snapshot() exposes crowding_throttle state
    assert "crowding_throttle" in state_clean.get_micro_snapshot()


def test_live_engine_crowding_summary_and_reduce_only_hysteresis() -> None:
    syms = ["BTC/USDT", "ETH/USDT"]
    prices = {"BTC/USDT": 100.0, "ETH/USDT": 100.0}
    chgs = {"BTC/USDT": 0.0, "ETH/USDT": 0.0}

    def _engine_with_long_btc() -> LiveStrategyEngine:
        eng = LiveStrategyEngine(syms)
        s = next(x for x in eng.strategies if x.id == "futures-pro-v4")
        s.status = "running"
        s.allocated_capital = 10_000.0
        # 10 qty @ $100 = $1,000 = 0.10x leverage
        s.pro_legs["BTC/USDT"] = (10.0, 100.0)
        s.last_trade_mono = 0.0
        return eng

    # 1. Without crowding throttle, -5% weight delta (0.10x -> 0.05x) is blocked by 6% hysteresis
    eng_normal = _engine_with_long_btc()
    s_norm = next(x for x in eng_normal.strategies if x.id == "futures-pro-v4")
    eng_normal.on_market_tick(
        prices,
        chgs,
        futures_pro_targets={"BTC/USDT": 0.05},
        futures_pro_crowding={
            "scope": "mkt_all_5m",
            "active": True,
            "mkt_cs_5m": 0.20,
            "throttled_coins": [],
        },
    )
    assert s_norm.pro_legs["BTC/USDT"][0] == pytest.approx(10.0)
    assert "拥挤风控(mkt_all_5m cs=+0.20)" in s_norm.signal_summary

    # 2. When BTC is in throttled_coins, reduce-only cut 0.10x -> 0.05x bypasses 6% (uses 3%)
    eng_cut = _engine_with_long_btc()
    s_cut = next(x for x in eng_cut.strategies if x.id == "futures-pro-v4")
    eng_cut.on_market_tick(
        prices,
        chgs,
        futures_pro_targets={"BTC/USDT": 0.05},
        futures_pro_crowding={
            "scope": "mkt_all_5m",
            "active": True,
            "mkt_cs_5m": 1.15,
            "throttled_coins": ["BTC"],
        },
    )
    assert s_cut.pro_legs["BTC/USDT"][0] < 6.0
    assert "🛡️拥挤减半(mkt_all_5m cs=+1.15·1币)" in s_cut.signal_summary

    # 3. Same +5% weight INCREASE (0.10x -> 0.15x) is STILL blocked when BTC is throttled
    eng_inc = _engine_with_long_btc()
    s_inc = next(x for x in eng_inc.strategies if x.id == "futures-pro-v4")
    eng_inc.on_market_tick(
        prices,
        chgs,
        futures_pro_targets={"BTC/USDT": 0.15},
        futures_pro_crowding={
            "scope": "mkt_all_5m",
            "active": True,
            "mkt_cs_5m": 1.15,
            "throttled_coins": ["BTC"],
        },
    )
    assert s_inc.pro_legs["BTC/USDT"][0] == pytest.approx(10.0)
