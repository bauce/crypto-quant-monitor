"""Strict zero-lookahead multi-asset USDT-M Perpetual Futures backtest & audit engine."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


class FuturesBacktestConfig(BaseModel):
    initial_capital: float = Field(default=10_000.0, gt=0.0)
    taker_fee: float = Field(default=0.0005, ge=0.0, description="Binance USDT-M taker fee (0.05%)")
    slippage: float = Field(default=0.0002, ge=0.0, description="Per-leg market impact slippage")
    alt_slippage_mult: float = Field(
        default=1.6,
        ge=1.0,
        description="Slippage multiplier for non-major altcoins",
    )
    vol_slippage_k: float = Field(
        default=0.5,
        ge=0.0,
        description="Extra slippage scaling during intrabar volatility spikes",
    )
    execution_delay_bps: float = Field(
        default=0.5,
        ge=0.0,
        description="Signal-to-fill latency adverse selection in bps",
    )
    funding_rate_8h: float = Field(
        default=0.0001,
        description="Average 8h perp funding rate (net longs pay, net shorts receive)",
    )
    dynamic_funding: bool = Field(
        default=True,
        description="Model trend-correlated 8h funding crowding instead of constant funding",
    )
    max_gross_leverage: float = Field(default=10.0, gt=0.0, le=20.0)
    maintenance_margin_rate: float = Field(default=0.005, gt=0.0, lt=0.2)
    bars_per_day: int = Field(default=24, gt=0)


class FuturesMetrics(BaseModel):
    days: float
    total_return: float
    geom_daily_return: float
    mean_daily_return: float
    median_daily_return: float
    pct_days_positive: float
    pct_days_gt_2pct: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    calmar_ratio: float
    avg_gross_leverage: float
    total_turnover: float
    total_cost_drag: float
    total_fee_drag: float = 0.0
    total_slippage_drag: float = 0.0
    total_funding_pnl: float = 0.0
    liquidated: bool
    final_equity: float


@dataclass
class FuturesBacktestResult:
    equity_curve: pd.Series
    daily_returns: pd.Series
    weights: pd.DataFrame
    metrics: FuturesMetrics


def run_futures_portfolio_backtest(
    ohlcv_map: dict[str, pd.DataFrame],
    target_weights: pd.DataFrame,
    config: FuturesBacktestConfig | None = None,
) -> FuturesBacktestResult:
    """Run a strictly causal multi-asset futures backtest with intrabar liquidation checks.

    Causality contract:
    - `target_weights.iloc[t]` is decided using ONLY data available up to bar `t` close.
    - It is executed at bar `t` close (paying `taker_fee + slippage` on turnover) and
      earns the return over `(t -> t + 1)`.
    """
    cfg = config or FuturesBacktestConfig()
    symbols = [s for s in target_weights.columns if s in ohlcv_map]
    if not symbols:
        raise ValueError("No overlapping symbols between target_weights and ohlcv_map")

    # Align all price matrices onto target_weights index
    idx = target_weights.index
    close_df = pd.DataFrame({s: ohlcv_map[s]["close"].reindex(idx).ffill() for s in symbols})
    high_df = pd.DataFrame({s: ohlcv_map[s]["high"].reindex(idx).ffill() for s in symbols})
    low_df = pd.DataFrame({s: ohlcv_map[s]["low"].reindex(idx).ffill() for s in symbols})

    w_raw = target_weights[symbols].fillna(0.0).to_numpy(dtype=float)
    # Enforce hard gross leverage cap per bar
    gross = np.sum(np.abs(w_raw), axis=1, keepdims=True)
    scale = np.where(
        gross > cfg.max_gross_leverage,
        cfg.max_gross_leverage / np.maximum(gross, 1e-12),
        1.0,
    )
    w = w_raw * scale

    closes = close_df.to_numpy(dtype=float)
    highs = high_df.to_numpy(dtype=float)
    lows = low_df.to_numpy(dtype=float)
    n = len(idx)

    major_coins = {"BTC", "ETH", "BNB", "SOL"}
    base_slip = np.array(
        [
            cfg.slippage if s in major_coins else cfg.slippage * cfg.alt_slippage_mult
            for s in symbols
        ],
        dtype=float,
    )
    bar_range = ((high_df - low_df) / close_df.replace(0.0, np.nan)).fillna(0.005)
    med_range = (
        bar_range.rolling(cfg.bars_per_day * 7, min_periods=cfg.bars_per_day)
        .median()
        .fillna(0.008)
        .clip(lower=0.002)
    )
    vol_mult = (bar_range / med_range).clip(lower=1.0, upper=4.0).to_numpy(dtype=float)
    mom_24h = close_df.pct_change(cfg.bars_per_day).fillna(0.0)
    dyn_fund = (
        (cfg.funding_rate_8h + 0.0025 * mom_24h)
        .clip(lower=-0.0003, upper=0.0005)
        .to_numpy(dtype=float)
    )
    delay_slip = cfg.execution_delay_bps / 10_000.0

    equities = np.empty(n, dtype=float)
    equities[0] = cfg.initial_capital
    funding_every = max(1, cfg.bars_per_day // 3)  # Bars per 8-hour funding window

    # Prefer the exchange's UTC funding clock (00/08/16) over an index-count cadence,
    # so settlements do not drift when the sample starts mid-day.
    fund_interval_hours = 24.0 * funding_every / cfg.bars_per_day
    if isinstance(idx, pd.DatetimeIndex) and abs(fund_interval_hours - 8.0) < 1e-9:
        fund_mask = np.asarray(idx.hour % 8 == 0, dtype=bool)
    else:
        fund_mask = (np.arange(n) % funding_every == 0)

    total_turnover = 0.0
    total_cost_drag = 0.0
    total_fee_drag = 0.0
    total_slippage_drag = 0.0
    total_funding_pnl = 0.0
    liquidated = False

    # Initial entry cost at t=0 if non-zero
    init_dw = np.abs(w[0])
    init_to = float(np.sum(init_dw))
    if init_to > 0:
        init_slip_vec = base_slip * (1.0 + cfg.vol_slippage_k * (vol_mult[0] - 1.0)) + delay_slip
        init_fee = init_to * cfg.taker_fee
        init_slip = float(np.sum(init_dw * init_slip_vec))
        init_cost = init_fee + init_slip
        equities[0] *= max(0.0, 1.0 - init_cost)
        total_turnover += init_to
        total_fee_drag += init_fee
        total_slippage_drag += init_slip
        total_cost_drag += init_cost

    for t in range(1, n):
        if liquidated or equities[t - 1] <= 0.0:
            equities[t] = 0.0
            continue

        prev_w = w[t - 1]
        prev_c = closes[t - 1]
        valid = prev_c > 0

        # 1. Worst-case intrabar adverse excursion for realistic liquidation check
        long_w = np.maximum(prev_w, 0.0)
        short_w = np.minimum(prev_w, 0.0)
        worst_ret = 0.0
        if np.any(valid):
            low_ret = np.where(valid, (lows[t] / np.where(valid, prev_c, 1.0)) - 1.0, 0.0)
            high_ret = np.where(valid, (highs[t] / np.where(valid, prev_c, 1.0)) - 1.0, 0.0)
            worst_ret = float(np.sum(long_w * low_ret + short_w * high_ret))

        prev_gross = float(np.sum(np.abs(prev_w)))
        maint_floor = prev_gross * cfg.maintenance_margin_rate
        if prev_gross > 0 and (1.0 + worst_ret) <= maint_floor:
            liquidated = True
            equities[t] = 0.0
            continue

        # 2. Close-to-close realized bar return
        bar_rets = np.where(valid, (closes[t] / np.where(valid, prev_c, 1.0)) - 1.0, 0.0)
        port_ret = float(np.sum(prev_w * bar_rets))

        # 2b. Weights actually held at bar end: target weights drifted by relative
        # performance. Rebalance costs must be charged on the drift-to-target gap,
        # not on the target-to-target gap (that would rebalance for free every bar).
        denom = max(1e-9, 1.0 + port_ret)
        drifted = prev_w * (1.0 + bar_rets) / denom

        # 3. 8-hour perpetual funding settlement (dynamic crowding or constant rate)
        funding_ret = 0.0
        if fund_mask[t]:
            if cfg.dynamic_funding:
                funding_ret = float(-np.sum(prev_w * dyn_fund[t - 1]))
            else:
                net_exposure = float(np.sum(prev_w))
                funding_ret = -net_exposure * cfg.funding_rate_8h
            total_funding_pnl += funding_ret

        # 4. Rebalance turnover cost (fee + vol-scaled tiered slippage + execution delay)
        dw = np.abs(w[t] - drifted)
        turnover = float(np.sum(dw))
        eff_slip = base_slip * (1.0 + cfg.vol_slippage_k * (vol_mult[t] - 1.0)) + delay_slip
        fee_ret = turnover * cfg.taker_fee
        slip_ret = float(np.sum(dw * eff_slip))
        cost_ret = fee_ret + slip_ret
        total_turnover += turnover
        total_fee_drag += fee_ret
        total_slippage_drag += slip_ret
        total_cost_drag += cost_ret

        eq_next = equities[t - 1] * (1.0 + port_ret + funding_ret - cost_ret)
        if eq_next <= 0.0:
            liquidated = True
            equities[t] = 0.0
        else:
            equities[t] = eq_next

    equity_curve = pd.Series(equities, index=idx, name="futures_equity")
    weights_capped = pd.DataFrame(w, index=idx, columns=symbols)

    # Resample to daily UTC close equity for true daily return stats
    daily_eq = equity_curve.resample("1D").last().dropna()
    daily_rets = daily_eq.pct_change().replace([np.inf, -np.inf], np.nan).dropna()

    days = max(1.0, (idx[-1] - idx[0]).total_seconds() / 86400.0)
    final_eq = float(equity_curve.iloc[-1])
    total_return = (final_eq / cfg.initial_capital) - 1.0

    if final_eq > 0.0 and days > 0:
        geom_daily = (final_eq / cfg.initial_capital) ** (1.0 / days) - 1.0
    else:
        geom_daily = -1.0

    mean_daily = float(daily_rets.mean()) if not daily_rets.empty else 0.0
    med_daily = float(daily_rets.median()) if not daily_rets.empty else 0.0
    pct_pos = float((daily_rets > 0).mean()) if not daily_rets.empty else 0.0
    pct_gt_2 = float((daily_rets >= 0.02).mean()) if not daily_rets.empty else 0.0

    std_daily = float(daily_rets.std(ddof=1)) if len(daily_rets) > 1 else 0.0
    sharpe = (mean_daily / std_daily) * np.sqrt(365.0) if std_daily > 1e-12 else 0.0

    down = daily_rets[daily_rets < 0.0]
    down_std = float(np.sqrt(np.mean(down**2))) if not down.empty else 0.0
    sortino = (mean_daily / down_std) * np.sqrt(365.0) if down_std > 1e-12 else 0.0

    running_max = equity_curve.cummax()
    dd = (equity_curve - running_max) / running_max.replace(0.0, np.nan)
    max_dd = float(abs(dd.min())) if not dd.empty else 0.0
    ann_ret = (1.0 + geom_daily) ** 365.0 - 1.0 if geom_daily > -1.0 else -1.0
    calmar = ann_ret / max_dd if max_dd > 1e-12 else 0.0
    avg_gross = float(np.mean(np.sum(np.abs(w), axis=1)))

    metrics = FuturesMetrics(
        days=round(days, 1),
        total_return=total_return,
        geom_daily_return=geom_daily,
        mean_daily_return=mean_daily,
        median_daily_return=med_daily,
        pct_days_positive=pct_pos,
        pct_days_gt_2pct=pct_gt_2,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        max_drawdown=max_dd,
        calmar_ratio=calmar,
        avg_gross_leverage=avg_gross,
        total_turnover=total_turnover,
        total_cost_drag=total_cost_drag,
        total_fee_drag=total_fee_drag,
        total_slippage_drag=total_slippage_drag,
        total_funding_pnl=total_funding_pnl,
        liquidated=liquidated,
        final_equity=final_eq,
    )
    return FuturesBacktestResult(
        equity_curve=equity_curve,
        daily_returns=daily_rets,
        weights=weights_capped,
        metrics=metrics,
    )


def verify_zero_lookahead(
    signal_fn: Callable[[dict[str, pd.DataFrame]], pd.DataFrame],
    ohlcv_map: dict[str, pd.DataFrame],
    cutoff_ratio: float = 0.65,
) -> bool:
    """Verify that mutating all future bars after `cutoff` has ZERO effect on `<= cutoff`."""
    w_orig = signal_fn(ohlcv_map)
    n = len(w_orig)
    cutoff = max(10, int(n * cutoff_ratio))
    cutoff_ts = w_orig.index[cutoff]

    mut_map: dict[str, pd.DataFrame] = {}
    for idx_i, (sym, df) in enumerate(ohlcv_map.items()):
        m = df.copy()
        mask = m.index > cutoff_ts
        mult = 2.6 if idx_i % 2 == 0 else 0.35
        for col in ("open", "high", "low", "close"):
            if col in m.columns:
                m.loc[mask, col] = m.loc[mask, col] * mult
        if "volume" in m.columns:
            m.loc[mask, "volume"] = m.loc[mask, "volume"] * 4.5
        mut_map[sym] = m

    w_mut = signal_fn(mut_map)
    pd.testing.assert_frame_equal(
        w_orig.iloc[: cutoff + 1],
        w_mut.iloc[: cutoff + 1],
        check_exact=False,
        rtol=1e-10,
        atol=1e-10,
    )
    return True


def verify_extension_invariance(
    signal_fn: Callable[[dict[str, pd.DataFrame]], pd.DataFrame],
    ohlcv_map: dict[str, pd.DataFrame],
    cut_fracs: tuple[float, ...] = (0.5, 0.75, 0.9),
) -> bool:
    """Verify signals are invariant to appending future bars (no end-anchored state).

    Catches window truncations / rolling recomputations anchored to the END of the
    dataset, which make historical signals repaint as new data arrives and silently
    zero out path-dependent factors early in a long backtest. `verify_zero_lookahead`
    cannot catch these because it mutates future values without changing length.
    """
    w_full = signal_fn(ohlcv_map)
    n = len(w_full)
    for frac in cut_fracs:
        cut = max(10, int(n * frac))
        if cut >= n - 2:
            continue
        cut_ts = w_full.index[cut]
        trunc_map = {sym: df[df.index <= cut_ts] for sym, df in ohlcv_map.items()}
        w_trunc = signal_fn(trunc_map)
        pd.testing.assert_frame_equal(
            w_full.iloc[: cut + 1],
            w_trunc,
            check_exact=False,
            rtol=1e-9,
            atol=1e-12,
        )
    return True
