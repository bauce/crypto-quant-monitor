"""Strictly causal multi-asset USDT-M Perpetual Futures alpha strategies."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _aligned_panel(
    ohlcv_map: dict[str, pd.DataFrame],
    col: str = "close",
) -> pd.DataFrame:
    df = pd.DataFrame({sym: data[col] for sym, data in ohlcv_map.items()})
    return df.sort_index().ffill().dropna(how="all")


def _causal_vol(returns: pd.DataFrame, span: int = 48) -> pd.DataFrame:
    """Strictly causal EWMA volatility per bar."""
    vol = returns.ewm(span=span, min_periods=max(5, span // 2), adjust=False).std()
    return vol.replace(0.0, np.nan)


def _normalize_gross(weights: pd.DataFrame, target_gross: float) -> pd.DataFrame:
    gross = weights.abs().sum(axis=1)
    scale = np.where(gross > 1e-12, target_gross / gross, 0.0)
    return weights.mul(scale, axis=0)


def alpha_tsmom_breakout(
    ohlcv_map: dict[str, pd.DataFrame],
    fast_span: int = 12,
    slow_span: int = 48,
    channel_window: int = 36,
    vol_span: int = 48,
    target_gross_leverage: float = 3.0,
    rebalance_every: int = 4,
    allow_short: bool = True,
) -> pd.DataFrame:
    """Multi-asset volatility-scaled Time-Series Momentum + Donchian Breakout (causal)."""
    closes = _aligned_panel(ohlcv_map, "close")
    highs = _aligned_panel(ohlcv_map, "high")
    lows = _aligned_panel(ohlcv_map, "low")
    rets = closes.pct_change()
    vol = _causal_vol(rets, span=vol_span)

    ema_fast = closes.ewm(span=fast_span, adjust=False).mean()
    ema_slow = closes.ewm(span=slow_span, adjust=False).mean()
    trend_sig = np.sign(ema_fast - ema_slow)

    # Prior-bar Donchian channel (strictly causal: shift(1))
    prior_hi = highs.shift(1).rolling(channel_window, min_periods=channel_window).max()
    prior_lo = lows.shift(1).rolling(channel_window, min_periods=channel_window).min()

    # Breakout state: +1 on upper breakout, -1 on lower breakout, held via causal ffill
    raw_brk = pd.DataFrame(np.nan, index=closes.index, columns=closes.columns)
    raw_brk[closes > prior_hi] = 1.0
    raw_brk[closes < prior_lo] = -1.0
    brk_state = raw_brk.ffill().fillna(0.0)

    # Combine trend + breakout confirmation (strongest when both agree)
    combined = 0.5 * trend_sig + 0.5 * brk_state
    if not allow_short:
        combined = combined.clip(lower=0.0)

    # Zero out weak/unconfirmed signals to reduce turnover & fee bleed
    combined = combined.where(combined.abs() >= 0.75, 0.0)

    # Inverse-volatility sizing
    inv_vol = 1.0 / vol.clip(lower=1e-4)
    raw_w = combined * inv_vol
    raw_w = raw_w.fillna(0.0)

    # Rebalance only every `rebalance_every` bars to control fee drag (strictly causal)
    if rebalance_every > 1:
        mask = pd.Series(np.arange(len(raw_w)) % rebalance_every == 0, index=raw_w.index)
        raw_w = raw_w.where(mask, np.nan).ffill().fillna(0.0)

    # Zero warmup period
    warmup = max(slow_span, channel_window, vol_span)
    raw_w.iloc[:warmup] = 0.0
    return _normalize_gross(raw_w, target_gross_leverage)


def alpha_xsec_momentum(
    ohlcv_map: dict[str, pd.DataFrame],
    lookback_fast: int = 24,
    lookback_slow: int = 96,
    vol_span: int = 48,
    top_k: int = 2,
    bottom_k: int = 2,
    target_gross_leverage: float = 3.0,
    rebalance_every: int = 8,
    neutral: bool = True,
) -> pd.DataFrame:
    """Cross-sectional risk-adjusted Long Top-K / Short Bottom-K Futures momentum (causal)."""
    closes = _aligned_panel(ohlcv_map, "close")
    rets = closes.pct_change()
    vol = _causal_vol(rets, span=vol_span)

    ret_fast = closes.pct_change(lookback_fast)
    ret_slow = closes.pct_change(lookback_slow)
    # Risk-adjusted composite momentum score (Sharpe-like)
    score = (0.55 * ret_fast + 0.45 * ret_slow) / (vol * np.sqrt(lookback_fast)).clip(lower=1e-4)

    n_rows, n_cols = score.shape
    s_mat = score.to_numpy(dtype=float)
    v_mat = vol.to_numpy(dtype=float)
    w_mat = np.zeros((n_rows, n_cols), dtype=float)

    warmup = max(lookback_slow, vol_span) + 1
    last_w = np.zeros(n_cols, dtype=float)

    for t in range(warmup, n_rows):
        if (t - warmup) % rebalance_every != 0:
            w_mat[t] = last_w
            continue

        row_s = s_mat[t]
        row_v = v_mat[t]
        valid_idx = np.where(~np.isnan(row_s) & ~np.isnan(row_v) & (row_v > 1e-6))[0]
        if len(valid_idx) < (top_k + bottom_k):
            w_mat[t] = 0.0
            last_w = np.zeros(n_cols, dtype=float)
            continue

        order = valid_idx[np.argsort(row_s[valid_idx])]
        shorts = order[:bottom_k]
        longs = order[-top_k:]

        cur_w = np.zeros(n_cols, dtype=float)
        # Inverse-volatility weight each leg
        if top_k > 0:
            inv_l = 1.0 / row_v[longs]
            if neutral:
                cur_w[longs] = 0.5 * (inv_l / np.sum(inv_l))
            else:
                # Only go long if momentum score is actually positive
                pos_mask = row_s[longs] > 0.0
                if np.any(pos_mask):
                    inv_l = np.where(pos_mask, inv_l, 0.0)
                    cur_w[longs] = 0.5 * (inv_l / np.sum(inv_l))

        if bottom_k > 0:
            inv_s = 1.0 / row_v[shorts]
            if neutral:
                cur_w[shorts] = -0.5 * (inv_s / np.sum(inv_s))
            else:
                neg_mask = row_s[shorts] < 0.0
                if np.any(neg_mask):
                    inv_s = np.where(neg_mask, inv_s, 0.0)
                    cur_w[shorts] = -0.5 * (inv_s / np.sum(inv_s))

        gross = float(np.sum(np.abs(cur_w)))
        if gross > 1e-12:
            cur_w = cur_w * (target_gross_leverage / gross)
        w_mat[t] = cur_w
        last_w = cur_w

    return pd.DataFrame(w_mat, index=closes.index, columns=closes.columns)


def alpha_regime_ema_ribbon(
    ohlcv_map: dict[str, pd.DataFrame],
    fast_span: int = 8,
    mid_span: int = 21,
    slow_span: int = 55,
    er_window: int = 24,
    min_er: float = 0.25,
    vol_span: int = 48,
    target_gross_leverage: float = 3.0,
    rebalance_every: int = 4,
) -> pd.DataFrame:
    """EMA Ribbon + Kaufman Efficiency Ratio (trend quality) bi-directional Futures alpha."""
    closes = _aligned_panel(ohlcv_map, "close")
    rets = closes.pct_change()
    vol = _causal_vol(rets, span=vol_span)

    ema_f = closes.ewm(span=fast_span, adjust=False).mean()
    ema_m = closes.ewm(span=mid_span, adjust=False).mean()
    ema_s = closes.ewm(span=slow_span, adjust=False).mean()

    # Causal Kaufman Efficiency Ratio: |net price change| / sum(|bar-to-bar changes|)
    net_change = closes.diff(er_window).abs()
    path_len = closes.diff().abs().rolling(er_window, min_periods=er_window).sum()
    er = (net_change / path_len.replace(0.0, np.nan)).fillna(0.0)

    bull = (ema_f > ema_m) & (ema_m > ema_s) & (er >= min_er)
    bear = (ema_f < ema_m) & (ema_m < ema_s) & (er >= min_er)

    sig = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    sig[bull] = 1.0
    sig[bear] = -1.0

    # Weight by efficiency ratio * inverse volatility
    raw_w = sig * er / vol.clip(lower=1e-4)
    raw_w = raw_w.fillna(0.0)

    if rebalance_every > 1:
        mask = pd.Series(np.arange(len(raw_w)) % rebalance_every == 0, index=raw_w.index)
        raw_w = raw_w.where(mask, np.nan).ffill().fillna(0.0)

    warmup = max(slow_span, er_window, vol_span)
    raw_w.iloc[:warmup] = 0.0
    return _normalize_gross(raw_w, target_gross_leverage)


def alpha_short_term_reversal(
    ohlcv_map: dict[str, pd.DataFrame],
    window: int = 24,
    entry_z: float = 2.0,
    vol_span: int = 48,
    target_gross_leverage: float = 2.0,
) -> pd.DataFrame:
    """Cross-sectional + time-series short-term mean reversion (fading extreme spikes)."""
    closes = _aligned_panel(ohlcv_map, "close")
    rets = closes.pct_change()
    vol = _causal_vol(rets, span=vol_span)

    ma = closes.rolling(window, min_periods=window).mean()
    std = closes.rolling(window, min_periods=window).std(ddof=1)
    z = (closes - ma) / std.replace(0.0, np.nan)

    # Trend filter: don't fade strong macro trend
    slow_ema = closes.ewm(span=96, adjust=False).mean()
    sig = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    sig[(z <= -entry_z) & (closes >= slow_ema * 0.96)] = 1.0
    sig[(z >= entry_z) & (closes <= slow_ema * 1.04)] = -1.0

    raw_w = (sig / vol.clip(lower=1e-4)).fillna(0.0)
    raw_w.iloc[: max(window, 96, vol_span)] = 0.0
    return _normalize_gross(raw_w, target_gross_leverage)


def alpha_adaptive_ensemble(
    ohlcv_map: dict[str, pd.DataFrame],
    w_tsmom: float = 0.40,
    w_xsec: float = 0.35,
    w_ribbon: float = 0.25,
    target_gross_leverage: float = 4.0,
    rebalance_every: int = 4,
    vol_target_daily: float | None = None,
    max_gross_cap: float = 8.0,
) -> pd.DataFrame:
    """Orthogonal multi-alpha Futures ensemble with optional causal volatility targeting."""
    w1 = alpha_tsmom_breakout(
        ohlcv_map,
        fast_span=12,
        slow_span=48,
        channel_window=36,
        target_gross_leverage=1.0,
        rebalance_every=rebalance_every,
    )
    w2 = alpha_xsec_momentum(
        ohlcv_map,
        lookback_fast=24,
        lookback_slow=96,
        top_k=2,
        bottom_k=2,
        target_gross_leverage=1.0,
        rebalance_every=max(rebalance_every, 8),
        neutral=True,
    )
    w3 = alpha_regime_ema_ribbon(
        ohlcv_map,
        fast_span=8,
        mid_span=21,
        slow_span=55,
        min_er=0.25,
        target_gross_leverage=1.0,
        rebalance_every=rebalance_every,
    )

    blended = w_tsmom * w1 + w_xsec * w2 + w_ribbon * w3

    if vol_target_daily is not None:
        # Causal portfolio volatility targeting: scale gross leverage by realized 1x port vol
        closes = _aligned_panel(ohlcv_map, "close")
        rets = closes.pct_change().fillna(0.0)
        # 1x realized bar return of the blended portfolio (strictly causal: shifted weights)
        raw_port_ret = (blended.shift(1).fillna(0.0) * rets).sum(axis=1)
        realized_daily_vol = (
            raw_port_ret.ewm(span=72, min_periods=24, adjust=False).std() * np.sqrt(24.0)
        )
        vol_scale = (vol_target_daily / realized_daily_vol.clip(lower=0.005)).clip(
            lower=0.5, upper=max_gross_cap
        )
        scaled = blended.mul(vol_scale, axis=0)
        # Cap total gross leverage at max_gross_cap
        gross = scaled.abs().sum(axis=1)
        cap_mult = np.where(gross > max_gross_cap, max_gross_cap / np.maximum(gross, 1e-12), 1.0)
        return scaled.mul(cap_mult, axis=0)

    return _normalize_gross(blended, target_gross_leverage)
