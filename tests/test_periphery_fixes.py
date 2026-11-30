"""Regression tests for periphery strategy and data-layer fixes.

Each test first reproduces the original bug's trigger (synthetic data) and then
asserts the corrected behavior:
- grid: no same-bar buy->sell round trip on wide-oscillation bars
- mean_reversion: explicit RSI zero-denominator branches (100/0/50)
- pairs: causal cointegration trade gate + full reset on NaN z
- breakout: internal position reset across NaN indicator gaps
- funding_arb: config rejects exit threshold >= entry threshold
- fetcher: pagination no longer truncates, cache updates incrementally,
  missing bars are reported (never silently filled)
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from quant.config import ExchangeConfig
from quant.data import fetcher as fetcher_mod
from quant.data.fetcher import detect_bar_gaps, fetch_ohlcv_ccxt, timeframe_to_freq
from quant.strategies.breakout import BreakoutConfig, run_breakout_backtest
from quant.strategies.funding_arb import FundingArbConfig
from quant.strategies.grid import GridConfig, run_grid_backtest
from quant.strategies.mean_reversion import compute_rsi
from quant.strategies.pairs import (
    PairsConfig,
    build_pair_positions,
    check_cointegration,
    compute_cointegration_gate,
    compute_rolling_spread_zscore,
    run_pairs_backtest,
)

# ---------------------------------------------------------------- grid


def _make_ohlcv(closes: list[float], highs: list[float], lows: list[float]) -> pd.DataFrame:
    idx = pd.date_range("2025-01-01", periods=len(closes), freq="1h", tz="UTC")
    return pd.DataFrame(
        {
            "open": closes,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": [1000.0] * len(closes),
        },
        index=idx,
    )


def test_grid_no_same_bar_round_trip_on_wide_bar() -> None:
    # Levels [90, 100, 110]. Bar 0 close=100 -> slot 1 pre-buys at 100 (TP 110).
    # Bar 1 is a wide bar (low 89, high 111): the old code bought slot 0 at 90 via
    # the low AND sold it at 100 via the same bar's high (fabricated ~11% round trip).
    ohlcv = _make_ohlcv([100.0, 100.0, 100.0], [100.0, 111.0, 100.0], [100.0, 89.0, 100.0])
    cfg = GridConfig(
        lower_price=90.0,
        upper_price=110.0,
        num_grids=2,
        mode="arithmetic",
        initial_capital=10_000.0,
        maker_fee=0.0,
    )
    res = run_grid_backtest(ohlcv, cfg)
    trades = res.trades
    bar1 = ohlcv.index[1]
    bar1_sells = trades[(trades["timestamp"] == bar1) & (trades["side"] == "sell")]
    # The just-bought slot (bought at 90, TP 100) must NOT reverse on the same bar.
    assert 100.0 not in set(bar1_sells["price"].astype(float))
    # The slot opened at bar 0 (TP 110) legitimately sells on bar 1.
    assert 110.0 in set(bar1_sells["price"].astype(float))
    # The bar-1 buy at 90 gets its sell only on a LATER bar (bar 2 high=100 >= 100).
    later_sell = trades[(trades["timestamp"] == ohlcv.index[2]) & (trades["side"] == "sell")]
    assert 100.0 in set(later_sell["price"].astype(float))


# ---------------------------------------------------------------- mean reversion


def test_rsi_handles_zero_avg_loss_as_100() -> None:
    closes = pd.Series(np.linspace(100.0, 200.0, 40))
    rsi = compute_rsi(closes, window=14)
    # Old bug: avg_loss == 0 -> rs NaN -> rsi silently floored to neutral 50.
    assert rsi.iloc[-1] == pytest.approx(100.0)
    assert rsi.iloc[14:].std() == pytest.approx(0.0)
    # Warmup stays neutral.
    assert rsi.iloc[3] == pytest.approx(50.0)


def test_rsi_zero_avg_gain_is_0_and_flat_series_is_neutral() -> None:
    down = pd.Series(np.linspace(200.0, 100.0, 40))
    assert compute_rsi(down, window=14).iloc[-1] == pytest.approx(0.0)
    flat = pd.Series([100.0] * 40)
    assert compute_rsi(flat, window=14).iloc[-1] == pytest.approx(50.0)


# ---------------------------------------------------------------- pairs


def test_build_pair_positions_resets_state_on_nan_z() -> None:
    cfg = PairsConfig(lookback=20, entry_z=1.5, exit_z=0.3, stop_z=4.0)
    # Enter long-spread at z=-2, NaN stretch, then z=-0.75 at recovery.
    z = np.array([np.nan, np.nan, -2.0, np.nan, np.nan, np.nan, -0.75, -2.0])
    gate = np.ones(len(z), dtype=bool)
    pos = build_pair_positions(z, gate, cfg)
    assert pos[2] == 1
    assert list(pos[3:6]) == [0, 0, 0]
    # Old bug: internal pos survived the NaN stretch; at recovery z=-0.75 (not >= -exit_z)
    # the stale position kept being reported. Fixed code starts from flat.
    assert pos[6] == 0
    # A fresh signal after the reset can re-enter.
    assert pos[7] == 1


def test_build_pair_positions_flattens_when_gate_off() -> None:
    cfg = PairsConfig(lookback=20, entry_z=1.5, exit_z=0.3, stop_z=4.0)
    z = np.array([-2.0, -2.0, -2.0, -2.0, -2.0])
    gate = np.array([True, True, False, False, True])
    pos = build_pair_positions(z, gate, cfg)
    assert list(pos) == [1, 1, 0, 0, 1]


def _independent_walks(
    n: int = 500, seed_a: int = 101, seed_b: int = 202
) -> tuple[pd.Series, pd.Series]:
    idx = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    rng_a = np.random.default_rng(seed_a)
    rng_b = np.random.default_rng(seed_b)
    a = pd.Series(100.0 * np.exp(np.cumsum(rng_a.normal(0.0, 0.02, size=n))), index=idx)
    b = pd.Series(60.0 * np.exp(np.cumsum(rng_b.normal(0.0, 0.02, size=n))), index=idx)
    return a, b


def test_pairs_gate_blocks_non_cointegrated_pair_trading() -> None:
    a, b = _independent_walks()
    # Two independent random walks: the full-sample test says non-cointegrated, yet
    # the old code traded anyway because the result was never used as a gate.
    assert check_cointegration(a, b).is_cointegrated is False

    cfg = PairsConfig(
        lookback=60,
        entry_z=1.0,
        exit_z=0.3,
        stop_z=3.0,
        coint_window=100,
        coint_check_interval=50,
    )
    res = run_pairs_backtest(a, b, cfg)
    sig = res.signals
    # Every nonzero position must sit inside a cointegrated (gated) window.
    assert (sig.loc[sig["position"] != 0, "coint_gate"]).all()
    # Ungated (old behavior) on the same data WOULD have traded.
    df = compute_rolling_spread_zscore(a, b, lookback=cfg.lookback)
    ungated = build_pair_positions(
        df["zscore"].to_numpy(dtype=float), np.ones(len(df), dtype=bool), cfg
    )
    assert np.abs(ungated).sum() > 0
    assert np.abs(sig["position"].to_numpy()).sum() < np.abs(ungated).sum()


def test_pairs_coint_gate_is_causal_under_future_mutation() -> None:
    a, b = _independent_walks(n=400, seed_a=7, seed_b=8)
    cfg = PairsConfig(lookback=60, coint_window=100, coint_check_interval=50)
    res_orig = run_pairs_backtest(a, b, cfg)

    cutoff = 260
    a_mut = a.copy()
    b_mut = b.copy()
    a_mut.iloc[cutoff + 1 :] *= 3.0
    b_mut.iloc[cutoff + 1 :] *= 0.35
    res_mut = run_pairs_backtest(a_mut, b_mut, cfg)

    pd.testing.assert_series_equal(
        res_orig.signals["coint_gate"].iloc[: cutoff + 1],
        res_mut.signals["coint_gate"].iloc[: cutoff + 1],
    )
    pd.testing.assert_series_equal(
        res_orig.signals["position"].iloc[: cutoff + 1],
        res_mut.signals["position"].iloc[: cutoff + 1],
    )
    pd.testing.assert_series_equal(
        res_orig.equity_curve.iloc[: cutoff + 1],
        res_mut.equity_curve.iloc[: cutoff + 1],
    )


def test_cointegration_gate_off_before_first_window_and_holds_between_checks() -> None:
    a, b = _independent_walks(n=300, seed_a=31, seed_b=57)
    df = compute_rolling_spread_zscore(a, b, lookback=50)
    gate = compute_cointegration_gate(
        df["price_a"].to_numpy(dtype=float),
        df["price_b"].to_numpy(dtype=float),
        df.index,
        window=100,
        interval=40,
        significance=0.05,
    )
    assert not gate[:99].any()  # no trading before the first completed test window
    for t in range(99, len(gate) - 40, 40):
        assert gate[t : t + 40].std() == 0.0  # flag held constant until the next re-check


# ---------------------------------------------------------------- funding arb


def test_funding_arb_rejects_exit_not_below_entry() -> None:
    with pytest.raises(ValidationError):
        FundingArbConfig(entry_annualized_rate=0.02, exit_annualized_rate=0.05)
    with pytest.raises(ValidationError):
        FundingArbConfig(entry_annualized_rate=0.03, exit_annualized_rate=0.03)
    # Valid hysteresis band still constructs fine.
    cfg = FundingArbConfig(entry_annualized_rate=0.05, exit_annualized_rate=0.01)
    assert cfg.exit_annualized_rate < cfg.entry_annualized_rate


# ---------------------------------------------------------------- breakout


def test_breakout_resets_position_across_nan_indicator_gap() -> None:
    closes = [100.0] * 7 + [101.2, 105.0, 110.0, 110.0, 106.0] + [106.0] * 8
    highs = list(closes)
    lows = list(closes)
    # NaN high/low at bars 12-14 -> channel NaN at bars 13-17 (3-bar prior window).
    for t in (12, 13, 14):
        highs[t] = np.nan
        lows[t] = np.nan
    ohlcv = _make_ohlcv(closes, highs, lows)

    cfg = BreakoutConfig(
        channel_window=3,
        roc_window=2,
        min_roc_threshold=0.001,
        trailing_stop_pct=0.05,
        leverage=1.0,
    )
    res = run_breakout_backtest(ohlcv, cfg)
    pos = res.signals["position"].to_numpy()
    assert pos[7] == 1  # breakout entry before the gap
    assert pos[12] == 1  # still holding right before the NaN window
    # Old bug: internal pos survived the NaN bars; on bar 18 the stale long reappeared
    # (peak 110, stop 104.5 -> hold). Fixed code must stay flat after the full reset.
    assert list(pos[13:19]) == [0, 0, 0, 0, 0, 0]


# ---------------------------------------------------------------- fetcher


class FakeExchange:
    """Minimal ccxt-like stub with a hard per-call response cap."""

    rateLimit = 0  # avoid sleeps

    def __init__(self, params: dict) -> None:
        self.params = params
        self.bars: list[list[float]] = []
        self.server_cap = 5  # returns fewer rows than the requested limit
        self.call_count = 0
        self.calls: list[int] = []

    def parse8601(self, iso: str) -> int:
        return int(pd.Timestamp(iso, tz="UTC").timestamp() * 1000)

    def milliseconds(self) -> int:
        return int(time.time() * 1000)

    def fetch_ohlcv(self, symbol, timeframe, since, limit):  # noqa: ANN001, ANN001
        self.call_count += 1
        self.calls.append(since)
        rows = [r for r in self.bars if r[0] >= since]
        return rows[: min(limit, self.server_cap)]


@pytest.fixture()
def install_fake_binance(monkeypatch):  # noqa: ANN001, ANN201
    """Install a stub ccxt.binance in the fetcher module.

    Returns (install, get_ex): `install(bars, server_cap)` registers the stub data;
    `get_ex()` returns the exchange instance created by fetch_ohlcv_ccxt.
    """
    holder: dict[str, FakeExchange] = {}

    def install(bars: list[list[float]], server_cap: int = 5) -> None:
        def factory(params: dict) -> FakeExchange:
            ex = FakeExchange(params)
            ex.bars = bars
            ex.server_cap = server_cap
            holder["ex"] = ex
            return ex

        monkeypatch.setattr(fetcher_mod.ccxt, "binance", factory)

    def get_ex() -> FakeExchange:
        return holder["ex"]

    return install, get_ex


def _hour_bars(n: int, start_ms: int) -> list[list[float]]:
    return [
        [start_ms + i * 3_600_000, 100.0 + i, 101.0 + i, 99.0 + i, 100.5 + i, 10.0]
        for i in range(n)
    ]


def _hour_iso(ms: int) -> str:
    return pd.Timestamp(ms, unit="ms", tz="UTC").isoformat()


def test_pagination_continues_when_exchange_caps_response_below_limit(
    install_fake_binance, tmp_path: Path
) -> None:
    start = int(pd.Timestamp("2025-01-01T00:00:00Z").timestamp() * 1000)
    install, get_ex = install_fake_binance
    install(_hour_bars(12, start), server_cap=5)

    # Old bug: first batch (5 rows < limit_per_call=1000) ended pagination -> 5 bars only.
    df = fetch_ohlcv_ccxt(
        "BTC/USDT",
        timeframe="1h",
        since_iso=_hour_iso(start),
        limit_per_call=1000,
        max_bars=100,
        data_dir=tmp_path,
        exchange_cfg=ExchangeConfig(),
        use_cache=False,
        until_iso=_hour_iso(start + 11 * 3_600_000),
    )
    assert len(df) == 12
    assert df.index.is_monotonic_increasing
    assert get_ex().call_count == 3  # 5 + 5 + 2


def test_cache_hit_topups_incrementally_and_resaves(
    install_fake_binance, tmp_path: Path
) -> None:
    start = int(pd.Timestamp("2025-01-01T00:00:00Z").timestamp() * 1000)
    all_bars = _hour_bars(15, start)

    # Pre-seed cache with the first 10 bars.
    cached = pd.DataFrame(all_bars[:10], columns=["timestamp", *fetcher_mod.OHLCV_COLUMNS])
    cached["timestamp"] = pd.to_datetime(cached["timestamp"], unit="ms", utc=True)
    cache_file = fetcher_mod._cache_path(tmp_path, "binance", "BTC/USDT", "1h")
    cached.set_index("timestamp").to_parquet(cache_file)

    install, get_ex = install_fake_binance
    install(all_bars, server_cap=1000)

    df = fetch_ohlcv_ccxt(
        "BTC/USDT",
        timeframe="1h",
        since_iso=_hour_iso(start),
        max_bars=100,
        data_dir=tmp_path,
        exchange_cfg=ExchangeConfig(),
        use_cache=True,
        until_iso=_hour_iso(start + 14 * 3_600_000),
    )
    assert len(df) == 15  # old bug: cache hit returned only the 10 stale bars
    ex = get_ex()
    assert ex.calls[0] == start + 9 * 3_600_000 + 1  # resumed right after cached tail
    refreshed = pd.read_parquet(cache_file)
    assert len(refreshed) == 15


def test_cache_fully_covered_skips_network_and_slices_range(
    install_fake_binance, tmp_path: Path
) -> None:
    start = int(pd.Timestamp("2025-01-01T00:00:00Z").timestamp() * 1000)
    cached = pd.DataFrame(_hour_bars(20, start), columns=["timestamp", *fetcher_mod.OHLCV_COLUMNS])
    cached["timestamp"] = pd.to_datetime(cached["timestamp"], unit="ms", utc=True)
    cache_file = fetcher_mod._cache_path(tmp_path, "binance", "ETH/USDT", "1h")
    cached.set_index("timestamp").to_parquet(cache_file)

    install, get_ex = install_fake_binance
    install(_hour_bars(20, start), server_cap=1000)

    df = fetch_ohlcv_ccxt(
        "ETH/USDT",
        timeframe="1h",
        since_iso=_hour_iso(start + 5 * 3_600_000),
        max_bars=100,
        data_dir=tmp_path,
        exchange_cfg=ExchangeConfig(),
        use_cache=True,
        until_iso=_hour_iso(start + 12 * 3_600_000),
    )
    assert get_ex().call_count == 0  # request fully covered -> no network
    assert len(df) == 8  # sliced to [since, until]
    assert df.index[0] == pd.Timestamp(start + 5 * 3_600_000, unit="ms", tz="UTC")


def test_detect_bar_gaps_warns_without_filling(capsys, tmp_path: Path) -> None:
    assert timeframe_to_freq("1h") == "1h"
    assert timeframe_to_freq("15m") == "15min"

    idx = pd.date_range("2025-01-01", periods=6, freq="1h", tz="UTC")
    full = pd.DataFrame({"open": np.arange(6.0)}, index=idx)
    assert detect_bar_gaps(full, "1h", label="ok") == 0

    gapped = full.drop(index=idx[2])
    assert detect_bar_gaps(gapped, "1h", label="binance BTC/USDT") == 1
    assert len(gapped) == 5  # data untouched: no silent reindex/ffill
    warn = capsys.readouterr().out
    assert "[WARN] data gap" in warn
    assert "binance BTC/USDT" in warn
