"""Regression tests for the FuturesPro Chandelier stop ratchet and crowding score sign."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant.strategies.futures_pro import (
    FuturesProConfig,
    _chandelier_direction_with_stops,
    _run_crowding_latch,
    compute_crowding_scores,
    compute_live_chandelier_stops,
)


def _short_then_rebound(
    n_bars: int = 200, seed: int = 3, down_bars: int = 120, rebound_pct: float = 0.20
) -> dict[str, pd.DataFrame]:
    """Downtrend that opens a Chandelier short, then a sharp rebound that expands ATR."""
    idx = pd.date_range("2026-01-01", periods=n_bars, freq="1h", tz="UTC")
    rng = np.random.default_rng(seed)
    close = np.concatenate([
        np.linspace(100.0, 70.0, down_bars),
        np.linspace(70.0, 70.0 * (1.0 + rebound_pct), n_bars - down_bars),
    ])
    close = close * (1.0 + rng.normal(0.0, 0.004, n_bars))
    open_p = np.concatenate([[close[0]], close[:-1]])
    return {
        "BTC": pd.DataFrame(
            {
                "open": open_p,
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume": 1.0,
            },
            index=idx,
        )
    }


def _long_then_pullback(n_bars: int = 200, seed: int = 5) -> dict[str, pd.DataFrame]:
    """Uptrend that opens a Chandelier long, then a sharp pullback that expands ATR."""
    idx = pd.date_range("2026-01-01", periods=n_bars, freq="1h", tz="UTC")
    rng = np.random.default_rng(seed)
    close = np.concatenate([np.linspace(100.0, 140.0, 120), np.linspace(140.0, 122.0, 80)])
    close = close * (1.0 + rng.normal(0.0, 0.004, n_bars))
    open_p = np.concatenate([[close[0]], close[:-1]])
    return {
        "BTC": pd.DataFrame(
            {
                "open": open_p,
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume": 1.0,
            },
            index=idx,
        )
    }


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous [start, end] index pairs where `mask` is True."""
    out: list[tuple[int, int]] = []
    start: int | None = None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def test_chandelier_short_stop_never_widens_on_rebound() -> None:
    cfg = FuturesProConfig(donchian_window=24, atr_window=10, atr_mult=3.0)
    ohlcv = _short_then_rebound()
    direction, stops = _chandelier_direction_with_stops(ohlcv, cfg)

    pos = direction["BTC"].to_numpy(dtype=float)
    short_stop = stops["BTC"]["short"].to_numpy(dtype=float)
    runs = _runs(pos < 0.0)
    assert runs, "synthetic series must open at least one short"
    for lo, hi in runs:
        seg = short_stop[lo : hi + 1]
        finite = seg[np.isfinite(seg)]
        assert finite.size > 0
        assert np.all(np.diff(finite) <= 1e-12), "short stop must ratchet down, never widen"


def test_chandelier_long_stop_never_widens_on_pullback() -> None:
    cfg = FuturesProConfig(donchian_window=24, atr_window=10, atr_mult=3.0)
    ohlcv = _long_then_pullback()
    direction, stops = _chandelier_direction_with_stops(ohlcv, cfg)

    pos = direction["BTC"].to_numpy(dtype=float)
    long_stop = stops["BTC"]["long"].to_numpy(dtype=float)
    runs = _runs(pos > 0.0)
    assert runs, "synthetic series must open at least one long"
    for lo, hi in runs:
        seg = long_stop[lo : hi + 1]
        finite = seg[np.isfinite(seg)]
        assert finite.size > 0
        assert np.all(np.diff(finite) >= -1e-12), "long stop must ratchet up, never widen"


def test_chandelier_rebound_exit_and_live_stop_parity() -> None:
    cfg = FuturesProConfig(donchian_window=24, atr_window=10, atr_mult=3.0)
    # Modest rebound that is still open at the last bar: the live projection must not be
    # wider than the stop already in force.
    ohlcv = _short_then_rebound(n_bars=180, seed=7, down_bars=120, rebound_pct=0.05)
    direction, stops = _chandelier_direction_with_stops(ohlcv, cfg)

    pos = direction["BTC"].to_numpy(dtype=float)
    short_stop = stops["BTC"]["short"].to_numpy(dtype=float)
    close = ohlcv["BTC"]["close"].to_numpy(dtype=float)
    # Any bar whose close breaches the stop in force must not stay in the position.
    breached = np.isfinite(short_stop) & (close >= short_stop)
    assert not np.any(breached & (pos < 0.0)), "close through the ratcheted stop must exit"

    assert pos[-1] < 0.0
    last_hist = short_stop[np.isfinite(short_stop)]
    assert last_hist.size > 0
    live = compute_live_chandelier_stops(ohlcv, cfg)
    assert live["BTC"]["short"] <= float(last_hist[-1]) + 1e-9


def _crowding_panel(short_crowded: bool, n_bars: int = 400, seed: int = 0) -> tuple[
    pd.DataFrame, pd.Series, pd.DatetimeIndex
]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-01", periods=n_bars, freq="1h", tz="UTC")
    oi = 10_000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.006, size=n_bars)))
    ls = np.exp(rng.normal(0.0, 0.05, size=n_bars))
    prem = rng.normal(0.0, 0.0003, size=n_bars)
    fund_idx = idx[::8]
    fr = rng.normal(0.0001, 0.00004, size=len(fund_idx))

    b0 = n_bars - 16
    oi[b0:] *= np.exp(np.linspace(0.10, 0.60, n_bars - b0))
    if short_crowded:
        ls[b0:] *= 0.45
        prem[b0:] -= 0.004
        fr[fund_idx >= idx[b0]] = -0.0020
    df = pd.DataFrame(
        {
            "sum_open_interest": oi,
            "count_long_short_ratio": ls,
            "premium_close": prem,
        },
        index=idx,
    )
    return df, pd.Series(fr, index=fund_idx, dtype=float), idx


def test_crowding_score_sign_convention_short_crowding_is_negative() -> None:
    """An extremely crowded SHORT book must score below an uncrowded one and latch shorts."""
    df_short, fr_short, idx = _crowding_panel(short_crowded=True)
    df_flat, fr_flat, _ = _crowding_panel(short_crowded=False)

    cs_short = compute_crowding_scores(
        {"BTC": df_short}, idx, funding_map={"BTC": fr_short}, coins=["BTC"]
    )
    cs_flat = compute_crowding_scores(
        {"BTC": df_flat}, idx, funding_map={"BTC": fr_flat}, coins=["BTC"]
    )
    assert float(cs_short["BTC"].iloc[-1]) < float(cs_flat["BTC"].iloc[-1])
    assert float(cs_short["BTC"].iloc[-1]) < 0.0

    cfg = FuturesProConfig()
    enter_thr, exit_thr = cfg.resolved_crowding_thresholds()
    w_col = np.full(len(idx), -0.4)
    mult, latched_dir, _ = _run_crowding_latch(
        w_col,
        cs_short["BTC"].to_numpy(dtype=float),
        enter_thr=enter_thr,
        exit_thr=exit_thr,
        cut_mult=cfg.crowding_cut_mult,
        max_hold=cfg.crowding_max_hold,
        warmup_start=cfg.crowding_warmup_bars,
    )
    assert latched_dir == -1
    assert mult[-1] == cfg.crowding_cut_mult
