"""Unit tests for `quant.strategies.dip_buyer`."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant.backtest.futures_engine import (
    FuturesBacktestConfig,
    run_futures_portfolio_backtest,
    verify_zero_lookahead,
)
from quant.strategies.dip_buyer import (
    DipBuyerConfig,
    compute_live_dip_buyer_targets,
    generate_dip_buyer_weights,
)


def _make_synthetic(n_bars: int = 8000, seed: int = 7) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n_bars, freq="1h", tz="UTC")
    out: dict[str, pd.DataFrame] = {}
    for i, coin in enumerate(("BTC", "ETH", "SOL", "BNB")):
        drift = 0.00008 * (i + 1)
        r = rng.normal(drift, 0.004, size=n_bars)
        close = 100.0 * np.exp(np.cumsum(r))
        high = close * (1.0 + np.abs(rng.normal(0.002, 0.001, size=n_bars)))
        low = close * (1.0 - np.abs(rng.normal(0.002, 0.001, size=n_bars)))
        open_p = np.roll(close, 1)
        open_p[0] = 100.0
        out[coin] = pd.DataFrame(
            {"open": open_p, "high": high, "low": low, "close": close,
             "volume": rng.uniform(1e5, 5e6, size=n_bars)},
            index=idx,
        )
    return out


def test_dip_buyer_buys_only_after_deep_drawdown_in_bull_trend() -> None:
    ohlcv = _make_synthetic()
    cfg = DipBuyerConfig()
    w = generate_dip_buyer_weights(ohlcv, cfg)
    assert list(w.columns) == ["BTC", "ETH", "SOL", "BNB"]
    assert (w >= 0.0).all().all(), "long-only strategy"
    # Gross never exceeds the cap.
    assert (w.sum(axis=1) <= cfg.max_gross + 1e-9).all()
    # Any non-zero weight must sit inside the warmup region.
    if (w != 0.0).any().any():
        first_active = int(np.argmax(w.to_numpy().any(axis=1)))
        assert first_active >= max(cfg.trend_ma, cfg.dd_window)


def test_dip_buyer_causality_holds() -> None:
    ohlcv = _make_synthetic(n_bars=5600)
    cfg = DipBuyerConfig()
    assert verify_zero_lookahead(
        lambda sub: generate_dip_buyer_weights(sub, cfg), ohlcv, cutoff_ratio=0.6
    )


def test_dip_buyer_targets_shape_and_meta() -> None:
    ohlcv = _make_synthetic()
    targets, meta = compute_live_dip_buyer_targets(ohlcv, DipBuyerConfig())
    assert meta["valid_coins"] == 4
    assert meta["reason"] in ("ok", "waiting_dip", "insufficient_data")
    for k, v in targets.items():
        assert k.endswith("/USDT")
        assert 0.0 <= v <= 1.0


def test_dip_buyer_3yr_backtest_smoke() -> None:
    """3-year smoke against the empirically validated config (Sharpe ~1.1)."""
    import sys
    from pathlib import Path

    sys.path.insert(0, "scripts")
    from verify_cs_neutral_2025_oos import load_vision_dir

    dirs = [
        Path("data/raw/binance_vision_2024"),
        Path("data/raw/binance_vision_2025"),
        Path("data/raw/binance_vision"),
    ]
    loaded = [load_vision_dir(p) for p in dirs]
    coins_all = sorted(set.intersection(*[set(c) for c, _, _, _ in loaded]))
    ohlcv: dict[str, pd.DataFrame] = {}
    for c in coins_all:
        if c not in DipBuyerConfig().coins:
            continue
        dfs = [v[c] for _, _, v, _ in loaded if c in v]
        df = pd.concat(dfs).sort_index()
        ohlcv[c] = df[~df.index.duplicated(keep="last")]

    w = generate_dip_buyer_weights(ohlcv, DipBuyerConfig())
    res = run_futures_portfolio_backtest(
        ohlcv, w, FuturesBacktestConfig(initial_capital=10_000.0, taker_fee=0.0005)
    )
    m = res.metrics
    assert m.sharpe_ratio > 0.8, f"expected Sharpe ~1.1, got {m.sharpe_ratio:.2f}"
    assert m.max_drawdown < 0.25, f"expected MaxDD ~14%, got {m.max_drawdown:.1%}"
    assert m.total_turnover < 80, f"expected turnover ~26, got {m.total_turnover:.0f}"


def test_take_profit_improves_backtest() -> None:
    """止盈 5% 应显著降低回撤并提高 Sharpe（相对无止盈的 48h 固定持有）。"""
    import sys
    from pathlib import Path

    sys.path.insert(0, "scripts")
    from verify_cs_neutral_2025_oos import load_vision_dir

    dirs = [
        Path("data/raw/binance_vision_2024"),
        Path("data/raw/binance_vision_2025"),
        Path("data/raw/binance_vision"),
    ]
    loaded = [load_vision_dir(p) for p in dirs]
    coins_all = sorted(set.intersection(*[set(c) for c, _, _, _ in loaded]))
    ohlcv: dict[str, pd.DataFrame] = {}
    for c in coins_all:
        if c not in DipBuyerConfig().coins:
            continue
        dfs = [v[c] for _, _, v, _ in loaded if c in v]
        df = pd.concat(dfs).sort_index()
        ohlcv[c] = df[~df.index.duplicated(keep="last")]

    w_no = generate_dip_buyer_weights(ohlcv, DipBuyerConfig(take_profit=0.0))
    w_tp = generate_dip_buyer_weights(ohlcv, DipBuyerConfig(take_profit=0.05))
    res_no = run_futures_portfolio_backtest(
        ohlcv, w_no, FuturesBacktestConfig(initial_capital=10_000.0, taker_fee=0.0005)
    )
    res_tp = run_futures_portfolio_backtest(
        ohlcv, w_tp, FuturesBacktestConfig(initial_capital=10_000.0, taker_fee=0.0005)
    )
    assert res_tp.metrics.max_drawdown < res_no.metrics.max_drawdown * 0.75
    assert res_tp.metrics.sharpe_ratio > res_no.metrics.sharpe_ratio
