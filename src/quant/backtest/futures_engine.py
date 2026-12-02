"""Strict zero-lookahead multi-asset USDT-M Perpetual Futures backtest & audit engine."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


class FuturesSymbolConstraints(BaseModel):
    """Per-symbol Binance USDT-M listing constraints applied to EXECUTED weights."""

    min_notional: float = Field(
        default=5.0, ge=0.0, description="MIN_NOTIONAL: orders below are rejected"
    )
    step_size: float | None = Field(
        default=None, gt=0.0, description="LOT_SIZE step in BASE quantity (None = continuous)"
    )
    max_leverage: float = Field(default=20.0, gt=0.0, le=125.0)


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
    stop_cooldown_bars: int = Field(
        default=0,
        ge=0,
        description="After an intrabar stop fills, force that symbol FLAT for this many "
        "bars before it may re-enter (freqtrade-Protections-style anti-churn; 0=off)",
    )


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
    total_stop_exits: int = 0
    total_cooldown_skips: int = 0
    liquidated: bool
    final_equity: float


@dataclass
class FuturesTrade:
    """One completed round trip of a single symbol leg, for trade-sequence MC audits."""

    symbol: str
    side: str  # "long" | "short"
    entry_ts: pd.Timestamp
    exit_ts: pd.Timestamp
    bars_held: int
    entry_weight: float
    gross_ret: float  # signed price return per unit of notional, entry fill -> exit fill
    net_contrib: float  # accumulated contribution to portfolio return (incl fees/funding)
    closed: bool  # False if still open at the end of the sample (marked at last close)


@dataclass
class FuturesBacktestResult:
    equity_curve: pd.Series
    daily_returns: pd.Series
    weights: pd.DataFrame
    metrics: FuturesMetrics
    trades: list[FuturesTrade] = field(default_factory=list)


def _constrained_weight(
    target: float,
    equity: float,
    price: float,
    c: FuturesSymbolConstraints,
) -> float:
    """Round/reject a target weight as the exchange would: lev cap, lot step, min notional."""
    if (
        not np.isfinite(price)
        or price <= 0.0
        or not np.isfinite(equity)
        or equity <= 0.0
        or not np.isfinite(target)
    ):
        return 0.0
    w = min(max(target, -c.max_leverage), c.max_leverage)
    if w == 0.0:
        return 0.0
    qty = abs(w) * equity / price
    if c.step_size is not None:
        qty = math.floor(qty / c.step_size + 1e-9) * c.step_size
    notional = qty * price
    if notional < c.min_notional:
        return 0.0
    return math.copysign(notional / equity, target)


def run_futures_portfolio_backtest(
    ohlcv_map: dict[str, pd.DataFrame],
    target_weights: pd.DataFrame,
    config: FuturesBacktestConfig | None = None,
    funding_map: dict[str, pd.Series] | None = None,
    stop_levels: dict[str, pd.DataFrame] | None = None,
    constraints: dict[str, FuturesSymbolConstraints] | None = None,
) -> FuturesBacktestResult:
    """Run a strictly causal multi-asset futures backtest with intrabar liquidation checks.

    Causality contract:
    - `target_weights.iloc[t]` is decided using ONLY data available up to bar `t` close.
    - It is executed at bar `t` close (paying `taker_fee + slippage` on turnover) and
      earns the return over `(t -> t + 1)`.

    Exchange-fidelity options (all optional; omitting them reproduces the classic model):
    - `funding_map`: per-symbol realized 8h funding rate series (decimal, index = UTC
      fundingTime). Applied at settlement bars for EACH symbol, overriding the
      trend-correlation proxy / constant rate.
    - `stop_levels`: per-symbol DataFrame with `long` / `short` columns giving the
      protective stop price in force DURING each bar (computed from data up to the
      previous bar). A long leg exits when the bar low touches its stop, a short when
      the bar high touches its stop; the fill pays adverse slippage and the turnover
      charge covers exit + re-entry (stop-and-reenter churn, like the live engine).
    - `constraints`: per-symbol listing constraints (leverage cap, LOT_SIZE step,
      MIN_NOTIONAL) applied to executed weights, so dust orders are rejected and
      quantities are rounded exactly as the exchange would.

    The result also carries a per-leg `trades` ledger (entry/exit, signed gross
    return, net portfolio contribution) for Monte-Carlo bootstrap audits
    (see `quant.backtest.monte_carlo`). Re-entry after a stop can be blocked for
    `config.stop_cooldown_bars` bars to model freqtrade-Protections-style cooldowns.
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
    n_sym = len(symbols)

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

    funding_every = max(1, cfg.bars_per_day // 3)  # Bars per 8-hour funding window

    # Realized per-symbol funding aligned to bar-open timestamps (settlement instants).
    real_fund = None
    if funding_map:
        aligned_cols: dict[str, pd.Series] = {}
        ffill_lim = max(12, funding_every)
        for s in symbols:
            ser = funding_map.get(s)
            if ser is None or ser.empty:
                continue
            ser = ser.sort_index()
            ser = ser.loc[~ser.index.duplicated(keep="last")]
            if isinstance(idx, pd.DatetimeIndex) and isinstance(ser.index, pd.DatetimeIndex):
                aligned_cols[s] = ser.reindex(
                    idx, method="nearest", tolerance=pd.Timedelta("5min")
                ).ffill(limit=ffill_lim)
            else:
                aligned_cols[s] = ser.reindex(idx).ffill(limit=ffill_lim)
        if aligned_cols:
            fr = pd.DataFrame(aligned_cols).reindex(columns=symbols)
            real_fund = fr.fillna(cfg.funding_rate_8h).to_numpy(dtype=float)

    stop_long = stop_short = None
    if stop_levels:
        stop_long = np.full((n, n_sym), np.nan)
        stop_short = np.full((n, n_sym), np.nan)
        for j, s in enumerate(symbols):
            sdf = stop_levels.get(s)
            if sdf is None or sdf.empty:
                continue
            if "long" in sdf.columns:
                stop_long[:, j] = sdf["long"].reindex(idx).to_numpy(dtype=float)
            if "short" in sdf.columns:
                stop_short[:, j] = sdf["short"].reindex(idx).to_numpy(dtype=float)

    cvec = [constraints.get(s) if constraints else None for s in symbols]
    has_constraints = any(c is not None for c in cvec)

    equities = np.empty(n, dtype=float)
    equities[0] = cfg.initial_capital

    # Prefer the exchange's UTC funding clock (00/08/16) over an index-count cadence,
    # so settlements do not drift when the sample starts mid-day.
    fund_interval_hours = 24.0 * funding_every / cfg.bars_per_day
    if isinstance(idx, pd.DatetimeIndex) and abs(fund_interval_hours - 8.0) < 1e-9:
        fund_mask = np.asarray(
            (idx.hour % 8 == 0) & (idx.minute == 0) & (idx.second == 0), dtype=bool
        )
    else:
        fund_mask = (np.arange(n) % funding_every == 0)

    total_turnover = 0.0
    total_cost_drag = 0.0
    total_fee_drag = 0.0
    total_slippage_drag = 0.0
    total_funding_pnl = 0.0
    total_stop_exits = 0
    total_cooldown_skips = 0
    liquidated = False

    # Executed weight state: what the account actually holds after each bar close.
    w_exec = np.zeros((n, n_sym), dtype=float)
    # Re-entry cooldown bookkeeping (bar index until which a stopped symbol stays flat).
    cool_until = np.full(n_sym, -1, dtype=np.int64)
    # Per-leg trade ledger, used by Monte-Carlo bootstrap audits.
    tr_active = np.zeros(n_sym, dtype=bool)
    tr_entry_px = np.zeros(n_sym)
    tr_entry_bar = np.zeros(n_sym, dtype=np.int64)
    tr_entry_w = np.zeros(n_sym)
    tr_contrib = np.zeros(n_sym)
    trades: list[FuturesTrade] = []

    slip0 = base_slip * (1.0 + cfg.vol_slippage_k * (vol_mult[0] - 1.0)) + delay_slip
    # Initial entry at t=0 (exchange-constrained), if non-zero
    tgt0 = w[0]
    if has_constraints and equities[0] > 0.0:
        tgt0 = np.array(
            [
                _constrained_weight(v, equities[0], closes[0][j], c) if c is not None else v
                for j, (v, c) in enumerate(zip(tgt0, cvec, strict=True))
            ],
            dtype=float,
        )
    w_exec[0] = tgt0
    init_dw = np.abs(tgt0)
    init_to = float(np.sum(init_dw))
    if init_to > 0:
        init_slip_vec = slip0
        init_fee = init_to * cfg.taker_fee
        init_slip = float(np.sum(init_dw * init_slip_vec))
        init_cost = init_fee + init_slip
        equities[0] *= max(0.0, 1.0 - init_cost)
        total_turnover += init_to
        total_fee_drag += init_fee
        total_slippage_drag += init_slip
        total_cost_drag += init_cost
    for j in range(n_sym):
        if abs(w_exec[0][j]) > 1e-12 and closes[0][j] > 0.0:
            tr_active[j] = True
            tr_entry_px[j] = closes[0][j]
            tr_entry_bar[j] = 0
            tr_entry_w[j] = float(w_exec[0][j])
            tr_contrib[j] = -abs(w_exec[0][j]) * (cfg.taker_fee + slip0[j])

    for t in range(1, n):
        if liquidated or equities[t - 1] <= 0.0:
            equities[t] = 0.0
            continue

        prev_w = w_exec[t - 1]
        prev_c = closes[t - 1]
        valid = prev_c > 0
        safe_c = np.where(valid, prev_c, 1.0)

        eff_slip = base_slip * (1.0 + cfg.vol_slippage_k * (vol_mult[t] - 1.0)) + delay_slip

        # 1. Worst-case intrabar adverse excursion for realistic liquidation check
        # Clamp excursions to active protective stops when triggered.
        eff_low = lows[t]
        eff_high = highs[t]
        hit_l = np.zeros(n_sym, dtype=bool)
        hit_s = np.zeros(n_sym, dtype=bool)
        if stop_long is not None:
            hit_l = (
                (prev_w > 0)
                & valid
                & np.isfinite(stop_long[t])
                & (lows[t] <= stop_long[t])
            )
            eff_low = np.where(hit_l, stop_long[t] * (1.0 - eff_slip), lows[t])
        if stop_short is not None:
            hit_s = (
                (prev_w < 0)
                & valid
                & np.isfinite(stop_short[t])
                & (highs[t] >= stop_short[t])
            )
            eff_high = np.where(hit_s, stop_short[t] * (1.0 + eff_slip), highs[t])

        long_w = np.maximum(prev_w, 0.0)
        short_w = np.minimum(prev_w, 0.0)
        worst_ret = 0.0
        if np.any(valid):
            low_ret = np.where(valid, (eff_low / safe_c) - 1.0, 0.0)
            high_ret = np.where(valid, (eff_high / safe_c) - 1.0, 0.0)
            worst_ret = float(np.sum(long_w * low_ret + short_w * high_ret))

        prev_gross = float(np.sum(np.abs(prev_w)))
        maint_floor = prev_gross * cfg.maintenance_margin_rate
        if prev_gross > 0 and (1.0 + worst_ret) <= maint_floor:
            for j in range(n_sym):
                if tr_active[j]:
                    sign = 1.0 if tr_entry_w[j] > 0.0 else -1.0
                    px_out = eff_low[j] if prev_w[j] > 0 else eff_high[j]
                    if not np.isfinite(px_out) or px_out <= 0.0:
                        px_out = tr_entry_px[j]
                    if valid[j]:
                        tr_contrib[j] += prev_w[j] * ((px_out / safe_c[j]) - 1.0)
                    trades.append(
                        FuturesTrade(
                            symbol=symbols[j],
                            side="long" if sign > 0.0 else "short",
                            entry_ts=idx[int(tr_entry_bar[j])],
                            exit_ts=idx[t],
                            bars_held=int(t - tr_entry_bar[j]),
                            entry_weight=float(tr_entry_w[j]),
                            gross_ret=float(sign * (px_out / tr_entry_px[j] - 1.0)),
                            net_contrib=float(tr_contrib[j]),
                            closed=True,
                        )
                    )
                    tr_active[j] = False
            liquidated = True
            equities[t] = 0.0
            continue

        # 2. Close-to-close realized bar return
        bar_rets = np.where(valid, (closes[t] / safe_c) - 1.0, 0.0)

        # 2a. Intrabar protective-stop touch: exits fill at the stop level with
        # adverse slippage instead of at the bar close.
        rets_leg = bar_rets
        trig = hit_l | hit_s
        stop_fill_px = np.full(n_sym, np.nan)
        if trig.any():
            fills = np.where(hit_l, eff_low, eff_high)
            stop_fill_px = fills
            rets_leg = np.where(trig, fills / safe_c - 1.0, bar_rets)
            total_stop_exits += int(np.count_nonzero(trig))
            if cfg.stop_cooldown_bars > 0:
                cool_until = np.where(trig, t + cfg.stop_cooldown_bars, cool_until)

        port_ret = float(np.sum(prev_w * rets_leg))

        # 2b. Held weights at bar end: executed weights drifted by relative
        # performance (stopped legs sit as cash, which the same formula captures).
        denom = max(1e-9, 1.0 + port_ret)
        drifted = prev_w * (1.0 + rets_leg) / denom

        # 3. 8-hour perpetual funding settlement (realized per-symbol > dynamic proxy)
        funding_ret = 0.0
        f_row = None
        if fund_mask[t]:
            if real_fund is not None:
                f_row = real_fund[t]
            elif cfg.dynamic_funding:
                f_row = dyn_fund[t - 1]
            else:
                f_row = np.full(n_sym, cfg.funding_rate_8h)
            funding_ret = float(-np.sum(prev_w * f_row))
            total_funding_pnl += funding_ret

        # 4. Rebalance at close to the (exchange-constrained) target weight.
        eq_mid = equities[t - 1] * (1.0 + port_ret + funding_ret)
        tgt = w[t]
        if has_constraints and eq_mid > 0.0:
            tgt = np.array(
                [
                    _constrained_weight(v, eq_mid, closes[t][j], c) if c is not None else v
                    for j, (v, c) in enumerate(zip(tgt, cvec, strict=True))
                ],
                dtype=float,
            )
        # Re-entry cooldown: a symbol stopped in the last N bars stays flat.
        if cfg.stop_cooldown_bars > 0:
            in_cool = t <= cool_until
            if in_cool.any():
                total_cooldown_skips += int(
                    np.count_nonzero(in_cool & (np.abs(tgt) > 1e-12))
                )
                tgt = np.where(in_cool, 0.0, tgt)
        # A stop-out pays full exit turnover plus re-entry back to target; its
        # exit leg already embedded eff_slip in stop_fill_px, so only re-entry pays slip.
        dw = np.where(trig, np.abs(drifted) + np.abs(tgt), np.abs(tgt - drifted))
        dw_slip = np.where(trig, np.abs(tgt), np.abs(tgt - drifted))
        turnover = float(np.sum(dw))
        fee_ret = turnover * cfg.taker_fee
        slip_ret = float(np.sum(dw_slip * eff_slip))
        cost_ret = fee_ret + slip_ret
        total_turnover += turnover
        total_fee_drag += fee_ret
        total_slippage_drag += slip_ret
        total_cost_drag += cost_ret

        eq_next = eq_mid * (1.0 - cost_ret)
        is_liq_close = eq_next <= 0.0
        tgt_eff = np.zeros(n_sym, dtype=float) if is_liq_close else tgt

        # -- per-leg trade ledger (Monte-Carlo bootstrap audit input) --
        for j in range(n_sym):
            if tr_active[j]:
                tr_contrib[j] += prev_w[j] * rets_leg[j]
                if f_row is not None:
                    tr_contrib[j] -= prev_w[j] * f_row[j]
                flipped = (prev_w[j] * tgt_eff[j]) < -1e-12
                if bool(trig[j]) or abs(tgt_eff[j]) <= 1e-12 or flipped:
                    if bool(trig[j]):
                        tr_contrib[j] -= (
                            abs(drifted[j]) * cfg.taker_fee
                            + abs(tgt_eff[j]) * (cfg.taker_fee + eff_slip[j])
                        )
                    else:
                        tr_contrib[j] -= abs(drifted[j]) * (cfg.taker_fee + eff_slip[j])
                    sign = 1.0 if tr_entry_w[j] > 0.0 else -1.0
                    px_out = (
                        stop_fill_px[j]
                        if bool(trig[j]) and np.isfinite(stop_fill_px[j])
                        else closes[t][j]
                    )
                    if not np.isfinite(px_out) or px_out <= 0.0:
                        px_out = tr_entry_px[j]
                    trades.append(
                        FuturesTrade(
                            symbol=symbols[j],
                            side="long" if sign > 0.0 else "short",
                            entry_ts=idx[int(tr_entry_bar[j])],
                            exit_ts=idx[t],
                            bars_held=int(t - tr_entry_bar[j]),
                            entry_weight=float(tr_entry_w[j]),
                            gross_ret=float(sign * (px_out / tr_entry_px[j] - 1.0)),
                            net_contrib=float(tr_contrib[j]),
                            closed=True,
                        )
                    )
                    tr_active[j] = False
                else:
                    tr_contrib[j] -= abs(tgt_eff[j] - drifted[j]) * (
                        cfg.taker_fee + eff_slip[j]
                    )
            if (not tr_active[j]) and abs(tgt_eff[j]) > 1e-12 and closes[t][j] > 0.0:
                # Re-entry on the stop bar: its cost was already charged to the
                # exiting trade's ledger above.
                tr_active[j] = True
                tr_entry_px[j] = closes[t][j]
                tr_entry_bar[j] = t
                tr_entry_w[j] = float(tgt_eff[j])
                tr_contrib[j] = (
                    0.0
                    if bool(trig[j])
                    else -abs(tgt_eff[j]) * (cfg.taker_fee + eff_slip[j])
                )

        if is_liq_close:
            liquidated = True
            equities[t] = 0.0
        else:
            equities[t] = eq_next
            w_exec[t] = tgt

    # Legs still open at the end of the sample: mark them at the last close.
    last_t = n - 1
    slip_last = base_slip * (1.0 + cfg.vol_slippage_k * (vol_mult[last_t] - 1.0)) + delay_slip
    for j in range(n_sym):
        if tr_active[j]:
            sign = 1.0 if tr_entry_w[j] > 0.0 else -1.0
            px_out = closes[last_t][j]
            if not np.isfinite(px_out) or px_out <= 0.0:
                px_out = tr_entry_px[j]
            tr_contrib[j] -= abs(w_exec[last_t][j]) * (cfg.taker_fee + slip_last[j])
            trades.append(
                FuturesTrade(
                    symbol=symbols[j],
                    side="long" if sign > 0.0 else "short",
                    entry_ts=idx[int(tr_entry_bar[j])],
                    exit_ts=idx[last_t],
                    bars_held=int(last_t - tr_entry_bar[j]),
                    entry_weight=float(tr_entry_w[j]),
                    gross_ret=float(sign * (px_out / tr_entry_px[j] - 1.0)),
                    net_contrib=float(tr_contrib[j]),
                    closed=False,
                )
            )

    equity_curve = pd.Series(equities, index=idx, name="futures_equity")
    weights_capped = pd.DataFrame(w_exec, index=idx, columns=symbols)

    # Resample to daily UTC close equity (including Day 0 vs initial_capital)
    daily_eq = equity_curve.resample("1D").last().dropna()
    if not daily_eq.empty:
        prev_eq = daily_eq.shift(1).fillna(cfg.initial_capital)
        daily_rets = ((daily_eq / prev_eq) - 1.0).replace([np.inf, -np.inf], np.nan).dropna()
    else:
        daily_rets = pd.Series(dtype=float)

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
    avg_gross = float(np.mean(np.sum(np.abs(w_exec), axis=1)))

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
        total_stop_exits=total_stop_exits,
        total_cooldown_skips=total_cooldown_skips,
        liquidated=liquidated,
        final_equity=final_eq,
    )
    return FuturesBacktestResult(
        equity_curve=equity_curve,
        daily_returns=daily_rets,
        weights=weights_capped,
        metrics=metrics,
        trades=trades,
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
