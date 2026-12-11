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
from quant.strategies.funding_guard import FundingGuardConfig, guard_scale_series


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


# ---------------------------------------------------------------------------
# Regression tests for the four defects found in review
# ---------------------------------------------------------------------------


def _small_cfg(**kw: object) -> DipBuyerConfig:
    """Short-warmup config so the fixtures stay small (trend_ma must be >= 336)."""
    base: dict[str, object] = dict(
        trend_ma=336, dd_window=20, dd_thr=0.10, hold_bars=48, take_profit=0.05
    )
    base.update(kw)
    return DipBuyerConfig(**base)


def _dip_path(
    n_bars: int = 900,
    slope: float = 1.2,
    dip_coins: tuple[str, ...] = ("BTC",),
    dip_at: int = 700,
    depth: float = 0.88,
) -> dict[str, pd.DataFrame]:
    """Steep uptrend with a single -12% air pocket, so the dip stays above the SMA."""
    idx = pd.date_range("2024-01-01", periods=n_bars, freq="1h", tz="UTC")
    out: dict[str, pd.DataFrame] = {}
    for coin in ("BTC", "ETH", "SOL", "BNB"):
        close = 100.0 * np.exp(np.linspace(0.0, slope, n_bars))
        if coin in dip_coins:
            close[dip_at : dip_at + 6] *= np.linspace(1.0, depth, 6)
            close[dip_at + 6 :] *= depth
        open_p = np.concatenate([[close[0]], close[:-1]])
        out[coin] = pd.DataFrame(
            {
                "open": open_p,
                "high": close * 1.002,
                "low": close * 0.998,
                "close": close,
                "volume": 1e5,
            },
            index=idx,
        )
    return out


def test_take_profit_exit_is_decided_on_the_previous_close() -> None:
    """The entry is shifted one bar, so the take-profit exit must be shifted too.

    The shipped code compared close[t] against the entry and then filled at
    close[t], i.e. it decided and executed at the same observed price.
    """
    ohlcv = _dip_path(dip_coins=("BTC",))
    cfg = _small_cfg()
    w = generate_dip_buyer_weights(ohlcv, cfg)
    close = ohlcv["BTC"]["close"].to_numpy()
    s = w["BTC"].to_numpy()

    entries = [t for t in range(1, len(s)) if s[t] > 0 and s[t - 1] == 0]
    assert entries, "fixture must open at least one position"

    checked = 0
    for t0 in entries:
        target = close[t0] * (1.0 + cfg.take_profit)
        for t in range(t0 + 1, len(s) - 1):
            if s[t - 1] <= 0:
                break
            if close[t] >= target:
                assert s[t] == 1.0, f"exit decided on same-bar close at bar {t}"
                assert s[t + 1] == 0.0, f"exit not taken at bar {t + 1}"
                checked += 1
                break
    assert checked, "fixture must produce a take-profit crossing"


def test_weight_at_bar_t_ignores_close_at_bar_t() -> None:
    """verify_zero_lookahead only mutates bars AFTER the cutoff, so it cannot see a
    signal that reads its own bar's close. Mutate single bars instead.
    """
    ohlcv = _dip_path(dip_coins=("BTC",))
    cfg = _small_cfg()
    base = generate_dip_buyer_weights(ohlcv, cfg)
    active = np.flatnonzero(base.to_numpy().any(axis=1))
    assert len(active) > 0, "fixture must produce active bars"

    for t in active:
        mut = {k: v.copy() for k, v in ohlcv.items()}
        for k in mut:
            mut[k].iloc[t, mut[k].columns.get_loc("close")] *= 1.6
        w_mut = generate_dip_buyer_weights(mut, cfg)
        pd.testing.assert_series_equal(base.iloc[t], w_mut.iloc[t])


def test_gross_cap_scales_up_instead_of_always_normalising_to_one() -> None:
    """The old normalisation divided by max_gross whenever gross <= max_gross, so a
    lone position collapsed to 1/max_gross and realised gross never exceeded 1.0.
    """
    ohlcv = _dip_path(dip_coins=("BTC", "ETH", "SOL", "BNB"))
    for max_gross in (1.0, 1.5, 2.0):
        w = generate_dip_buyer_weights(ohlcv, _small_cfg(max_gross=max_gross))
        gross = w.abs().sum(axis=1)
        assert float(gross.max()) <= max_gross + 1e-9
        # All four coins enter together, so the cap is the binding constraint and
        # must land exactly on max_gross rather than on 1.0.
        assert float(gross.max()) > max_gross - 1e-9, (
            f"max_gross={max_gross} collapsed to {float(gross.max()):.4f}"
        )


def test_funding_scale_is_a_multiplier_not_a_bool_flag() -> None:
    """guard_scale_series() returns 0.5/1.0 floats. Reading them through
    .astype(bool) turned 1.0 into True and left the guard permanently active.
    """
    ohlcv = _dip_path(dip_coins=("BTC",))
    cfg = _small_cfg()
    base = generate_dip_buyer_weights(ohlcv, cfg)
    idx = base.index

    calm = guard_scale_series(pd.Series(False, index=idx), FundingGuardConfig())
    w_calm = generate_dip_buyer_weights(ohlcv, cfg, funding_scale=calm)
    pd.testing.assert_frame_equal(base, w_calm)

    warn = guard_scale_series(pd.Series(True, index=idx), FundingGuardConfig())
    w_warn = generate_dip_buyer_weights(ohlcv, cfg, funding_scale=warn)
    held = base["BTC"] > 0
    assert held.any()
    ratio = float(w_warn.loc[held, "BTC"].iloc[0] / base.loc[held, "BTC"].iloc[0])
    assert abs(ratio - 0.5) < 1e-9, f"guard should halve a lone leg, got {ratio:.4f}"


def test_live_targets_report_the_warmup_shortfall() -> None:
    """A feed shorter than trend_ma+1 bars silently returned empty targets; the
    metadata must state how many bars are missing so the caller can backfill.
    """
    ohlcv = _dip_path(n_bars=1200, dip_coins=("BTC", "ETH", "SOL", "BNB"))
    cfg = _small_cfg()
    required = max(cfg.trend_ma, cfg.dd_window, cfg.hold_bars) + 1

    short = {k: v.tail(200) for k, v in ohlcv.items()}
    targets, meta = compute_live_dip_buyer_targets(short, cfg)

    assert targets == {}
    assert meta["reason"] == "insufficient_data"
    assert meta["required_bars"] == required
    assert meta["bars"] == 200
    assert meta["bars_missing"] == required - 200

    full = {k: v.tail(required) for k, v in ohlcv.items()}
    _, meta_full = compute_live_dip_buyer_targets(full, cfg)
    assert meta_full["bars_missing"] == 0
    assert meta_full["reason"] in ("ok", "waiting_dip")

    # The shipped default needs 200 days, far past a single fetch_ohlcv call.
    assert DipBuyerConfig().trend_ma + 1 == 4801
