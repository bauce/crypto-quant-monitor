"""Strict zero-lookahead empirical audit of two signal-processing proposals:

1. Signal Quality Gate (Causal 100-bar Hurst + Kalman SNR Filter):
   Blocks new entries during random-walk / low-SNR regimes while never blocking
   stops, exits, or de-risking.
2. Adaptive Kalman Filter (Slope + Residual Z-score) replacing traditional EMA
   crossovers, AND evaluated as features in a purged walk-forward OOS
   Meta-labeling model (López de Prado style).

Tested across TWO regimes:
- Part A (Short-Term Scalpers): 12-month 15m panel (BTC/ETH/SOL/BNB/XRP,
  35,040 bars/coin, 2025-12..2026-11) + 36-month 1h panel (BTC + 5 majors).
- Part B (Production FuturesPro V5): 36-month continuous 1h panel (18 coins,
  26,304 bars/coin, 2023-12..2026-11).

All `src/` files remain untouched.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from quant.backtest.futures_engine import (
    FuturesBacktestConfig,
    run_futures_portfolio_backtest,
    verify_extension_invariance,
    verify_zero_lookahead,
)
from quant.strategies.futures_pro import (
    FuturesProConfig,
    _apply_btc_regime_filter,
    _chandelier_direction_with_stops,
    _chandelier_donchian_weights,
    _portfolio_corr_factor,
    _supertrend_tf_weights,
    apply_oversold_short_filter,
    compute_causal_rsi,
    generate_futures_pro_weights,
)

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from audit_cs_factor_weights_2yr import annual_cagr_calmar, stitch_two_years  # noqa: E402
from audit_cs_multifactor_50 import block_bootstrap_sharpe_ci  # noqa: E402
from audit_cs_purified_50 import slice_metrics  # noqa: E402
from audit_derivatives_alpha import COINS_18, make_cost_configs  # noqa: E402
from audit_market_neutral_alphas import eval_mn  # noqa: E402
from verify_cs_neutral_2025_oos import load_constraints_map, load_vision_dir  # noqa: E402

DIR_2024 = Path("data/raw/binance_vision_2024")
DIR_2025 = Path("data/raw/binance_vision_2025")
DIR_2026 = Path("data/raw/binance_vision")

MAJORS_5 = ("BTC", "ETH", "SOL", "BNB", "XRP")
WARMUP_15M = 160
WARMUP_1H = 504


# =============================================================================
# 1. Strictly Causal Signal-Processing Primitives
# =============================================================================


def causal_hurst_msd(
    close: np.ndarray,
    window: int = 100,
    lags: tuple[int, ...] = (2, 4, 8, 16, 32),
) -> np.ndarray:
    """Strictly causal rolling Hurst exponent via log-price MSD diffusion scaling.

    For fractional Brownian motion, E[(log P_t - log P_{t-tau})^2] ~ tau^(2H).
    Using uncentered mean-squared displacement inside [t - window + 1, t] avoids
    small-sample mean-subtraction bias on a random walk (E[H_hat] ~= 0.500).
    """
    n = len(close)
    out = np.full(n, np.nan, dtype=float)
    if n < window:
        return out
    lp = np.log(np.maximum(np.asarray(close, dtype=float), 1e-12))
    x = np.log(np.array(lags, dtype=float))
    xc = x - x.mean()
    denom = float(np.sum(xc * xc))

    log_msd = np.empty((len(lags), n), dtype=float)
    for idx_l, tau in enumerate(lags):
        diff = np.empty(n, dtype=float)
        diff[:tau] = np.nan
        diff[tau:] = lp[tau:] - lp[:-tau]
        sq = diff * diff
        cnt = window - tau
        # Cumulative sum for exact O(N) rolling mean over [t - cnt + 1, t]
        cs = np.zeros(n + 1, dtype=float)
        valid = np.where(np.isfinite(sq), sq, 0.0)
        np.cumsum(valid, out=cs[1:])
        msd = np.full(n, np.nan, dtype=float)
        start = window - 1
        msd[start:] = (cs[start + 1 :] - cs[start + 1 - cnt : n + 1 - cnt]) / float(cnt)
        log_msd[idx_l] = 0.5 * np.log(np.maximum(msd, 1e-18))

    # OLS slope across lags at each bar t >= window - 1
    h_vals = np.tensordot(xc, log_msd, axes=([0], [0])) / denom
    out[window - 1 :] = np.clip(h_vals[window - 1 :], 0.0, 1.0)
    return out


def causal_hurst_rs(
    close: np.ndarray,
    window: int = 100,
    sub_sizes: tuple[int, ...] = (10, 20, 25, 50, 100),
) -> np.ndarray:
    """Strictly causal rolling classic R/S Hurst exponent over `window` returns."""
    n = len(close)
    out = np.full(n, np.nan, dtype=float)
    if n < window + 1:
        return out
    lp = np.log(np.maximum(np.asarray(close, dtype=float), 1e-12))
    rets = np.diff(lp)  # length n - 1; rets[t-1] = lp[t] - lp[t-1]

    x = np.log(np.array(sub_sizes, dtype=float))
    xc = x - x.mean()
    denom = float(np.sum(xc * xc))

    # Precompute R/S for each block length m at every ending index using vectorized chunks
    # For each sub-size m dividing window, window contains k = window // m disjoint blocks.
    m_len = len(rets)
    log_rs_mat = np.full((len(sub_sizes), m_len), np.nan, dtype=float)

    for idx_m, m in enumerate(sub_sizes):
        k = window // m
        # Compute single-block R/S ending at every position j >= m - 1
        win_view = np.lib.stride_tricks.sliding_window_view(rets, m)  # (m_len - m + 1, m)
        means = win_view.mean(axis=1, keepdims=True)
        dev = win_view - means
        cum = np.cumsum(dev, axis=1)
        rng = np.maximum(cum.max(axis=1), 0.0) - np.minimum(cum.min(axis=1), 0.0)
        std = dev.std(axis=1, ddof=1)
        rs_block = np.where(std > 1e-12, rng / np.maximum(std, 1e-12), np.nan)
        # Pad front so rs_full[j] is block ending at rets[j]
        rs_full = np.full(m_len, np.nan, dtype=float)
        rs_full[m - 1 :] = rs_block

        # Average the k disjoint blocks inside [j - window + 1, j]
        # Disjoint block end indices: j, j - m, j - 2m, ..., j - (k-1)m
        acc = np.zeros(m_len - window + 1, dtype=float)
        cnt = np.zeros(m_len - window + 1, dtype=float)
        for b in range(k):
            end_hi = m_len - b * m
            end_lo = window - 1 - b * m
            sl = rs_full[end_lo:end_hi]
            ok = np.isfinite(sl)
            acc += np.where(ok, sl, 0.0)
            cnt += ok.astype(float)
        avg_rs = np.where(cnt > 0, acc / np.maximum(cnt, 1.0), np.nan)
        log_rs_mat[idx_m, window - 1 :] = np.log(np.maximum(avg_rs, 1e-12))

    h_vals = np.tensordot(xc, log_rs_mat, axes=([0], [0])) / denom
    # rets[t - 1] ends at close[t], so align index +1
    out[window:] = np.clip(h_vals[window - 1 :], 0.0, 1.0)
    return out


@dataclass(frozen=True)
class KalmanOutputs:
    level: np.ndarray  # filtered log price mu_t
    slope: np.ndarray  # filtered per-bar drift v_t
    slope_z: np.ndarray  # Bayesian trend SNR: v_t / sqrt(P_{t,11})
    slope_norm: np.ndarray  # v_t / sigma_{t-1}
    res_z: np.ndarray  # post-update residual Z-score: (y_t - mu_t) / sigma_{t-1}
    innov_z: np.ndarray  # 1-step innovation Z-score: e_t / sqrt(S_t)
    power_snr: np.ndarray  # rolling 100-bar std(diff(mu)) / std(y - mu)
    slope_accel: np.ndarray  # slope_z[t] - slope_z[t-4]


def adaptive_kalman_logprice(
    close: np.ndarray,
    *,
    q_vel: float = 5e-4,
    q_lvl: float = 0.05,
    vol_span: int = 48,
    adaptive_innov: bool = False,
    snr_window: int = 100,
) -> KalmanOutputs:
    """Strictly causal volatility-adaptive constant-velocity Kalman filter on log-price.

    Measurement noise R_t is scaled by strictly lagged EWMA return variance
    sigma_{t-1}^2 so parameters (q_lvl, q_vel) are dimensionless and scale-invariant
    across coins and volatility regimes.
    """
    c = np.maximum(np.asarray(close, dtype=float), 1e-12)
    y = np.log(c)
    n = len(y)

    level = np.zeros(n, dtype=float)
    slope = np.zeros(n, dtype=float)
    slope_z = np.zeros(n, dtype=float)
    slope_norm = np.zeros(n, dtype=float)
    res_z = np.zeros(n, dtype=float)
    innov_z = np.zeros(n, dtype=float)

    if n == 0:
        return KalmanOutputs(level, slope, slope_z, slope_norm, res_z, innov_z, level, level)

    alpha = 2.0 / (float(vol_span) + 1.0)
    ewma_var = 1e-4  # neutral initial per-bar variance (~1% bar vol)

    # State x = [level, velocity], covariance P (2x2)
    x0 = y[0]
    x1 = 0.0
    p00 = ewma_var
    p01 = 0.0
    p11 = ewma_var * 0.1

    level[0] = x0
    for t in range(1, n):
        # Lagged volatility variance sets R_t and Q_t BEFORE observing y[t]
        r_t = max(ewma_var, 1e-10)
        sig_prev = math.sqrt(r_t)
        q0 = q_lvl * r_t
        q1 = q_vel * r_t

        # Predict: F = [[1, 1], [0, 1]]
        px0 = x0 + x1
        px1 = x1
        pp00 = p00 + 2.0 * p01 + p11 + q0
        pp01 = p01 + p11
        pp11 = p11 + q1

        # Innovation
        innov = y[t] - px0
        s_t = pp00 + r_t
        iz = innov / math.sqrt(max(s_t, 1e-18))

        # Optional Sage-Husa / fading-memory innovation adaptation (strictly causal)
        if adaptive_innov and abs(iz) > 1.5:
            inflate = min(10.0, 1.0 + 0.5 * (iz * iz - 2.25))
            pp00 += q0 * (inflate - 1.0)
            pp11 += q1 * (inflate - 1.0)
            s_t = pp00 + r_t

        # Kalman gain K = P_pred * H^T / S
        k0 = pp00 / s_t
        k1 = pp01 / s_t

        # State update
        x0 = px0 + k0 * innov
        x1 = px1 + k1 * innov

        # Joseph-form covariance update for numerical PSD stability
        omk0 = 1.0 - k0
        np00 = omk0 * omk0 * pp00 + k0 * k0 * r_t
        np01 = omk0 * (pp01 - k1 * pp00) + k0 * k1 * r_t
        np11 = pp11 - 2.0 * k1 * pp01 + k1 * k1 * pp00 + k1 * k1 * r_t
        p00 = max(np00, 1e-18)
        p01 = np01
        p11 = max(np11, 1e-18)

        level[t] = x0
        slope[t] = x1
        slope_z[t] = x1 / math.sqrt(p11)
        slope_norm[t] = x1 / sig_prev
        res_z[t] = (y[t] - x0) / sig_prev
        innov_z[t] = iz

        # Causal EWMA variance update AFTER using lagged r_t
        ret = y[t] - y[t - 1]
        ewma_var = (1.0 - alpha) * ewma_var + alpha * (ret * ret)

    # Rolling 100-bar Power SNR = std(delta_level) / std(y - level)
    d_lvl = pd.Series(np.diff(level, prepend=level[0]))
    resid = pd.Series(y - level)
    sig_std = d_lvl.rolling(snr_window, min_periods=20).std()
    noi_std = resid.rolling(snr_window, min_periods=20).std().clip(lower=1e-9)
    power_snr = (sig_std / noi_std).fillna(0.0).to_numpy(dtype=float)

    slope_accel = np.zeros(n, dtype=float)
    if n > 4:
        slope_accel[4:] = slope_z[4:] - slope_z[:-4]

    return KalmanOutputs(
        level=level,
        slope=slope,
        slope_z=slope_z,
        slope_norm=slope_norm,
        res_z=res_z,
        innov_z=innov_z,
        power_snr=power_snr,
        slope_accel=slope_accel,
    )


def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()


def _wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    diff = close.diff()
    gain = diff.clip(lower=0.0)
    loss = (-diff).clip(lower=0.0)
    avg_g = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_l = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_g / avg_l.replace(0.0, np.nan)
    return (100.0 - 100.0 / (1.0 + rs)).fillna(50.0)


def _atr_pct(df: pd.DataFrame, period: int = 14) -> pd.Series:
    hi = df["high"].astype(float)
    lo = df["low"].astype(float)
    pc = df["close"].astype(float).shift(1)
    tr = pd.concat([hi - lo, (hi - pc).abs(), (lo - pc).abs()], axis=1).max(axis=1)
    return (tr.ewm(alpha=1.0 / period, adjust=False).mean() / df["close"].astype(float)).fillna(0.0)


# =============================================================================
# 2. Short-Term Scalper Signal Builders (EMA-Cross, Breakout, Kalman)
# =============================================================================


@dataclass(frozen=True)
class ScalperSpec:
    kind: str  # "cross" | "breakout" | "kalman"
    lev: float = 2.85
    # cross
    sep_min: float = 0.0010
    sep_exit: float = 0.0025
    stop_pct: float = 0.012
    confirm_bars: int = 1
    # breakout
    window: int = 24
    roc_lag: int = 10
    roc_min: float = 0.0030
    trail_pct: float = 0.0055
    width_min: float = 0.0020
    cooldown_bars: int = 1
    # kalman
    q_vel: float = 5e-4
    q_lvl: float = 0.05
    adaptive_innov: bool = False
    kf_enter_z: float = 1.25
    kf_flip_z: float = 1.75
    kf_res_max: float = 0.0  # >0: skip entry if |res_z| > kf_res_max (overextended)


def build_ema_cross_weights(
    df: pd.DataFrame,
    coin: str,
    spec: ScalperSpec,
    *,
    entry_gate: np.ndarray | None = None,
    warmup: int = WARMUP_15M,
    intrabar: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Mirror of live `ema-cross` with optional strictly causal entry-only gate."""
    closes = df["close"]
    n = len(df)
    e7 = _ema(closes, 7)
    e25 = _ema(closes, 25)
    macd = _ema(closes, 12) - _ema(closes, 26)
    hist = macd - _ema(macd, 9)
    sep = ((e7 - e25).abs() / closes).to_numpy(dtype=float)
    hv = hist.to_numpy(dtype=float)
    up = (e7 > e25).to_numpy()
    dn = (e7 < e25).to_numpy()
    bull = up & (hv > 0) & (sep >= spec.sep_min)
    bear = dn & (hv < 0) & (sep >= spec.sep_min)

    cl = closes.to_numpy(dtype=float)
    lo = df["low"].to_numpy(dtype=float)
    hi = df["high"].to_numpy(dtype=float)
    gate = np.ones(n, dtype=bool) if entry_gate is None else np.asarray(entry_gate, dtype=bool)

    w = np.zeros(n)
    sl = np.full(n + 1, np.nan)
    ss = np.full(n + 1, np.nan)
    pos, entry = 0, 0.0
    state, run, fired = 0, 0, False
    blocked_until = -1
    events: list[dict] = []

    for t in range(n):
        raw_t = 1 if bull[t] else -1 if bear[t] else 0
        if raw_t != state:
            state, run, fired = raw_t, 1 if raw_t != 0 else 0, False
        elif raw_t != 0:
            run += 1

        if t >= warmup:
            stopped = (
                pos > 0 and np.isfinite(sl[t]) and (lo[t] <= sl[t] if intrabar else cl[t] <= sl[t])
            ) or (
                pos < 0 and np.isfinite(ss[t]) and (hi[t] >= ss[t] if intrabar else cl[t] >= ss[t])
            )
            event = state != 0 and not fired and run > spec.confirm_bars
            flip_side = -pos if sep[t] >= spec.sep_exit else 0
            if stopped:
                pos, entry = 0, 0.0
                blocked_until = t + spec.cooldown_bars
            elif pos != 0 and flip_side == state:
                # Never block exiting the old position; only gate opening the new opposite side
                if event and t >= blocked_until and gate[t]:
                    pos, entry = state, cl[t]
                    fired = True
                    events.append({"idx": t, "side": state, "entry_px": cl[t]})
                else:
                    pos, entry = 0, 0.0
            elif pos == 0 and event and t >= blocked_until:
                if gate[t]:
                    pos, entry = state, cl[t]
                    fired = True
                    events.append({"idx": t, "side": state, "entry_px": cl[t]})
                else:
                    fired = True  # consume rejected event so we don't spam every bar
        w[t] = pos * spec.lev
        if pos > 0:
            sl[t + 1] = entry * (1.0 - spec.stop_pct)
        elif pos < 0:
            ss[t + 1] = entry * (1.0 + spec.stop_pct)

    weights = pd.DataFrame(w, index=df.index, columns=[coin])
    stops = pd.DataFrame({"long": sl[:n], "short": ss[:n]}, index=df.index)
    return weights, stops, events


def build_breakout_weights(
    df: pd.DataFrame,
    coin: str,
    spec: ScalperSpec,
    *,
    entry_gate: np.ndarray | None = None,
    warmup: int = WARMUP_15M,
    intrabar: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Mirror of live `breakout` with optional strictly causal entry-only gate."""
    closes = df["close"]
    n = len(df)
    hi_prior = closes.shift(1).rolling(spec.window).max()
    lo_prior = closes.shift(1).rolling(spec.window).min()
    roc = closes / closes.shift(spec.roc_lag) - 1.0
    width = (hi_prior - lo_prior) / closes
    vol_ready = (width >= spec.width_min) | (roc.abs() >= spec.roc_min * 1.2)

    cl = closes.to_numpy(dtype=float)
    lo = df["low"].to_numpy(dtype=float)
    hi = df["high"].to_numpy(dtype=float)
    hp = hi_prior.to_numpy(dtype=float)
    lp = lo_prior.to_numpy(dtype=float)
    rc = roc.to_numpy(dtype=float)
    vr = vol_ready.to_numpy()
    gate = np.ones(n, dtype=bool) if entry_gate is None else np.asarray(entry_gate, dtype=bool)

    w = np.zeros(n)
    sl = np.full(n + 1, np.nan)
    ss = np.full(n + 1, np.nan)
    pos, peak = 0, 0.0
    blocked_until = -1
    events: list[dict] = []

    for t in range(1, n):
        stopped = (
            pos > 0 and np.isfinite(sl[t]) and (lo[t] <= sl[t] if intrabar else cl[t] <= sl[t])
        ) or (pos < 0 and np.isfinite(ss[t]) and (hi[t] >= ss[t] if intrabar else cl[t] >= ss[t]))
        if stopped:
            pos, peak = 0, 0.0
            blocked_until = t + spec.cooldown_bars
        elif pos > 0:
            if cl[t] <= peak * (1.0 - spec.trail_pct):
                pos, peak = 0, 0.0
                blocked_until = t + spec.cooldown_bars
            else:
                peak = max(peak, hi[t])
        elif pos < 0:
            if cl[t] >= peak * (1.0 + spec.trail_pct):
                pos, peak = 0, 0.0
                blocked_until = t + spec.cooldown_bars
            else:
                peak = min(peak, lo[t])

        if pos == 0 and t >= warmup and t >= blocked_until and vr[t] and gate[t]:
            if np.isfinite(hp[t]) and cl[t] > hp[t] and rc[t] >= spec.roc_min:
                pos, peak = 1, cl[t]
                events.append({"idx": t, "side": 1, "entry_px": cl[t]})
            elif np.isfinite(lp[t]) and cl[t] < lp[t] and rc[t] <= -spec.roc_min:
                pos, peak = -1, cl[t]
                events.append({"idx": t, "side": -1, "entry_px": cl[t]})

        w[t] = pos * spec.lev
        if pos > 0:
            sl[t + 1] = peak * (1.0 - spec.trail_pct)
        elif pos < 0:
            ss[t + 1] = peak * (1.0 + spec.trail_pct)

    weights = pd.DataFrame(w, index=df.index, columns=[coin])
    stops = pd.DataFrame({"long": sl[:n], "short": ss[:n]}, index=df.index)
    return weights, stops, events


def build_kalman_scalper_weights(
    df: pd.DataFrame,
    coin: str,
    spec: ScalperSpec,
    *,
    kf: KalmanOutputs | None = None,
    entry_gate: np.ndarray | None = None,
    warmup: int = WARMUP_15M,
    intrabar: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Adaptive Kalman Filter trend scalper replacing EMA7/25+MACD crossover.

    Uses the exact same event-driven debounce, stop-loss (1.2%), flip hysteresis,
    and cooldown mechanics as `ema-cross` for an apples-to-apples comparison.
    """
    cl = df["close"].to_numpy(dtype=float)
    lo = df["low"].to_numpy(dtype=float)
    hi = df["high"].to_numpy(dtype=float)
    n = len(df)

    if kf is None:
        kf = adaptive_kalman_logprice(
            cl, q_vel=spec.q_vel, q_lvl=spec.q_lvl, adaptive_innov=spec.adaptive_innov
        )
    sz = kf.slope_z
    rz = kf.res_z

    bull = sz >= spec.kf_enter_z
    bear = sz <= -spec.kf_enter_z
    if spec.kf_res_max > 0.0:
        # Avoid chasing extreme residual spikes against the filtered mean
        bull = bull & (rz <= spec.kf_res_max) & (rz >= -spec.kf_res_max * 0.5)
        bear = bear & (rz >= -spec.kf_res_max) & (rz <= spec.kf_res_max * 0.5)

    gate = np.ones(n, dtype=bool) if entry_gate is None else np.asarray(entry_gate, dtype=bool)

    w = np.zeros(n)
    sl = np.full(n + 1, np.nan)
    ss = np.full(n + 1, np.nan)
    pos, entry = 0, 0.0
    state, run, fired = 0, 0, False
    blocked_until = -1
    events: list[dict] = []

    for t in range(n):
        raw_t = 1 if bull[t] else -1 if bear[t] else 0
        if raw_t != state:
            state, run, fired = raw_t, 1 if raw_t != 0 else 0, False
        elif raw_t != 0:
            run += 1

        if t >= warmup:
            stopped = (
                pos > 0 and np.isfinite(sl[t]) and (lo[t] <= sl[t] if intrabar else cl[t] <= sl[t])
            ) or (
                pos < 0 and np.isfinite(ss[t]) and (hi[t] >= ss[t] if intrabar else cl[t] >= ss[t])
            )
            event = state != 0 and not fired and run > spec.confirm_bars
            flip_side = -pos if (pos * sz[t] <= -spec.kf_flip_z) else 0
            if stopped:
                pos, entry = 0, 0.0
                blocked_until = t + spec.cooldown_bars
            elif pos != 0 and flip_side == state:
                if event and t >= blocked_until and gate[t]:
                    pos, entry = state, cl[t]
                    fired = True
                    events.append({"idx": t, "side": state, "entry_px": cl[t]})
                else:
                    pos, entry = 0, 0.0
            elif pos == 0 and event and t >= blocked_until:
                if gate[t]:
                    pos, entry = state, cl[t]
                    fired = True
                    events.append({"idx": t, "side": state, "entry_px": cl[t]})
                else:
                    fired = True

        w[t] = pos * spec.lev
        if pos > 0:
            sl[t + 1] = entry * (1.0 - spec.stop_pct)
        elif pos < 0:
            ss[t + 1] = entry * (1.0 + spec.stop_pct)

    weights = pd.DataFrame(w, index=df.index, columns=[coin])
    stops = pd.DataFrame({"long": sl[:n], "short": ss[:n]}, index=df.index)
    return weights, stops, events


def _trade_metrics(res) -> tuple[int, float, float, float]:
    """Return (n_trades, win_rate, profit_factor, total_fee_pct_of_init)."""
    w = res.weights.to_numpy(dtype=float)
    eq = res.equity_curve.to_numpy(dtype=float)
    n_rows, n_cols = w.shape
    rets: list[float] = []
    if n_cols == 1:
        wc = w[:, 0]
        i = 0
        while i < n_rows:
            if abs(wc[i]) > 1e-12:
                e = i
                sgn = np.sign(wc[i])
                j = i + 1
                while j < n_rows and abs(wc[j]) > 1e-12 and np.sign(wc[j]) == sgn:
                    j += 1
                x = min(j, n_rows - 1)
                rets.append(eq[x] / max(eq[e], 1e-9) - 1.0)
                i = j
            else:
                i += 1
    n_tr = len(rets) if n_cols == 1 else len(res.trades)
    if rets:
        arr = np.array(rets)
        wins = arr[arr > 0.0]
        losses = arr[arr <= 0.0]
        wr = float(len(wins)) / float(len(arr))
        pf = (
            float(wins.sum()) / float(abs(losses.sum()))
            if len(losses) and losses.sum() != 0
            else 9.99
        )
    else:
        wr, pf = 0.0, 0.0
    fee_pct = (
        float(res.metrics.total_fees_paid) / 10_000.0
        if hasattr(res.metrics, "total_fees_paid")
        else 0.0
    )
    return n_tr, wr, pf, fee_pct


# =============================================================================
# 3. Walk-Forward OOS Meta-Labeling (Pure SciPy L2 Logistic Regression)
# =============================================================================


def fit_l2_logreg(
    x_tr: np.ndarray, y_tr: np.ndarray, c_reg: float = 1.0
) -> tuple[np.ndarray, float]:
    """Strictly causal L2-regularized logistic regression via L-BFGS-B."""
    n, d = x_tr.shape
    lam = 1.0 / max(c_reg * n, 1e-6)

    def _loss_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[:d]
        b = theta[d]
        z = np.clip(x_tr @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        # Numerically stable binary cross-entropy
        loss = float(np.mean(np.logaddexp(0.0, z) - y_tr * z)) + 0.5 * lam * float(np.dot(w, w))
        diff = (p - y_tr) / float(n)
        gw = x_tr.T @ diff + lam * w
        gb = float(np.sum(diff))
        return loss, np.append(gw, gb)

    res = minimize(_loss_grad, np.zeros(d + 1, dtype=float), jac=True, method="L-BFGS-B")
    return res.x[:d], float(res.x[d])


def predict_proba_logreg(x: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    z = np.clip(x @ w + b, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def roc_auc_score_exact(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC without sklearn."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    pos = y == 1
    n_pos = int(np.sum(pos))
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(s) + 1, dtype=float)
    # Handle ties with average rank
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        rank_sums = np.bincount(inv, weights=ranks)
        avg_ranks = rank_sums / counts
        ranks = avg_ranks[inv]
    u = float(np.sum(ranks[pos])) - n_pos * (n_pos + 1) / 2.0
    return u / float(n_pos * n_neg)


def triple_barrier_directional_outcome(
    df: pd.DataFrame,
    entry_idx: int,
    side: int,
    atr_pct_arr: np.ndarray,
    *,
    k_atr: float = 1.5,
    horizon: int = 16,
    fee_rt: float = 0.0006,
) -> tuple[int, float]:
    """Causal forward triple-barrier label for a primary event at `entry_idx`.

    Returns (y_meta in {0, 1}, realized_net_ret_1x).
    y_meta = 1 iff directional trade finishes profitable AFTER `fee_rt`.
    """
    n = len(df)
    if entry_idx + 1 >= n:
        return 0, 0.0
    cl = df["close"].to_numpy(dtype=float)
    hi = df["high"].to_numpy(dtype=float)
    lo = df["low"].to_numpy(dtype=float)
    px0 = cl[entry_idx]
    width = max(k_atr * float(atr_pct_arr[entry_idx]), 0.0025)
    tp = px0 * (1.0 + width) if side > 0 else px0 * (1.0 - width)
    sl = px0 * (1.0 - width) if side > 0 else px0 * (1.0 + width)

    end_j = min(n - 1, entry_idx + horizon)
    gross_ret = side * (cl[end_j] / px0 - 1.0)
    for j in range(entry_idx + 1, end_j + 1):
        hit_tp = hi[j] >= tp if side > 0 else lo[j] <= tp
        hit_sl = lo[j] <= sl if side > 0 else hi[j] >= sl
        if hit_tp and hit_sl:
            gross_ret = -width  # conservative tie-break
            break
        if hit_sl:
            gross_ret = -width
            break
        if hit_tp:
            gross_ret = width
            break
    net_ret = gross_ret - fee_rt
    return (1 if net_ret > 0.0 else 0), float(net_ret)


def build_feature_table_for_coin(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal TA + Hurst + Kalman features for a single coin."""
    cl = df["close"].astype(float)
    cl_np = cl.to_numpy(dtype=float)
    e7 = _ema(cl, 7)
    e25 = _ema(cl, 25)
    macd = _ema(cl, 12) - _ema(cl, 26)
    hist = macd - _ema(macd, 9)
    atr_p = _atr_pct(df, 14)
    rsi14 = _wilder_rsi(cl, 14)
    vol = df["volume"].astype(float)
    vol_ratio = (vol / vol.rolling(48, min_periods=12).mean().clip(lower=1e-9)).clip(0.0, 10.0)
    ret4 = cl.pct_change(4).fillna(0.0)
    ret16 = cl.pct_change(16).fillna(0.0)

    h_msd = causal_hurst_msd(cl_np, window=100)
    h_rs = causal_hurst_rs(cl_np, window=100)
    kf_med = adaptive_kalman_logprice(cl_np, q_vel=5e-4, q_lvl=0.05, adaptive_innov=True)
    kf_fast = adaptive_kalman_logprice(cl_np, q_vel=2e-3, q_lvl=0.05, adaptive_innov=False)

    return pd.DataFrame(
        {
            "ema_sep": ((e7 - e25) / cl).fillna(0.0),
            "macd_hist_norm": (hist / (cl * atr_p.clip(lower=1e-4))).clip(-5.0, 5.0).fillna(0.0),
            "rsi14_c": ((rsi14 - 50.0) / 25.0).fillna(0.0),
            "atr_pct": atr_p.fillna(0.0),
            "vol_ratio": np.log1p(vol_ratio.fillna(1.0)),
            "ret4_norm": (ret4 / atr_p.clip(lower=1e-4)).clip(-5.0, 5.0).fillna(0.0),
            "ret16_norm": (ret16 / atr_p.clip(lower=1e-4)).clip(-5.0, 5.0).fillna(0.0),
            "hurst_msd": pd.Series(h_msd, index=df.index).fillna(0.5),
            "hurst_rs": pd.Series(h_rs, index=df.index).fillna(0.5),
            "kf_slope_z": pd.Series(kf_med.slope_z, index=df.index).clip(-6.0, 6.0),
            "kf_slope_abs": pd.Series(np.abs(kf_med.slope_z), index=df.index).clip(0.0, 6.0),
            "kf_slope_norm": pd.Series(kf_med.slope_norm, index=df.index).clip(-3.0, 3.0),
            "kf_res_z": pd.Series(kf_med.res_z, index=df.index).clip(-5.0, 5.0),
            "kf_res_abs": pd.Series(np.abs(kf_med.res_z), index=df.index).clip(0.0, 5.0),
            "kf_innov_z": pd.Series(kf_med.innov_z, index=df.index).clip(-5.0, 5.0),
            "kf_power_snr": pd.Series(kf_med.power_snr, index=df.index).clip(0.0, 3.0),
            "kf_accel": pd.Series(kf_med.slope_accel, index=df.index).clip(-5.0, 5.0),
            "kf_fast_slope_z": pd.Series(kf_fast.slope_z, index=df.index).clip(-6.0, 6.0),
        },
        index=df.index,
    )


def run_walkforward_meta_audit(
    title: str,
    records: pd.DataFrame,
    feature_sets: dict[str, list[str]],
    *,
    purge_td: pd.Timedelta,
    min_train_months: int = 3,
    c_reg: float = 0.5,
) -> None:
    """Purged expanding walk-forward OOS Meta-labeling evaluation."""
    df = records.sort_values("ts").reset_index(drop=True)
    months_ser = df["ts"].dt.tz_localize(None).dt.to_period("M")
    months = sorted(months_ser.unique())
    if len(months) <= min_train_months:
        print(f"  [SKIP] {title}: insufficient months ({len(months)})")
        return

    oos_mask = months_ser >= months[min_train_months]
    base_oos = df[oos_mask]
    base_wr = float(base_oos["y"].mean())
    base_bps = float(base_oos["net_ret"].mean() * 1e4)
    base_sum = float(base_oos["net_ret"].sum() * 100.0)
    print(f"\n=== Purged Walk-Forward OOS Meta-Labeling: {title} ===")
    print(
        f"  OOS Unfiltered Baseline ({len(base_oos)} events, {len(months) - min_train_months}m): "
        f"WR={base_wr:.1%}, AvgNet={base_bps:+.1f} bps/tr, Sum1xRet={base_sum:+.1f}%"
    )
    print(
        f"  {'FeatureSet':<22} | {'AUC':>5} {'Brier':>6} | "
        f"{'Pass@0.5':>8} {'WR@0.5':>6} {'Bps@0.5':>8} {'Sum@0.5':>8} | "
        f"{'Pass@Q50':>8} {'WR@Q50':>6} {'Bps@Q50':>8} {'Sum@Q50':>8}"
    )
    print("  " + "-" * 108)

    for fs_name, cols in feature_sets.items():
        oof_probs = np.full(len(df), np.nan, dtype=float)
        oof_q50_pass = np.zeros(len(df), dtype=bool)
        for m_idx in range(min_train_months, len(months)):
            test_m = months[m_idx]
            test_mask = (months_ser == test_m).to_numpy()
            if not np.any(test_mask):
                continue
            test_start = df.loc[test_mask, "ts"].min()
            train_mask = (df["ts"] < (test_start - purge_td)).to_numpy()
            if int(np.sum(train_mask)) < 80:
                continue

            x_tr_raw = df.loc[train_mask, cols].to_numpy(dtype=float)
            y_tr = df.loc[train_mask, "y"].to_numpy(dtype=float)
            x_te_raw = df.loc[test_mask, cols].to_numpy(dtype=float)

            mu = np.nanmean(x_tr_raw, axis=0)
            sd = np.nanstd(x_tr_raw, axis=0)
            sd = np.where(sd > 1e-8, sd, 1.0)
            x_tr = np.clip(np.nan_to_num((x_tr_raw - mu) / sd, 0.0), -5.0, 5.0)
            x_te = np.clip(np.nan_to_num((x_te_raw - mu) / sd, 0.0), -5.0, 5.0)

            w, b = fit_l2_logreg(x_tr, y_tr, c_reg=c_reg)
            p_tr = predict_proba_logreg(x_tr, w, b)
            p_te = predict_proba_logreg(x_te, w, b)
            # Causal median threshold on training fold -> top 50% predicted quality
            thr_q50 = float(np.median(p_tr))
            oof_probs[test_mask] = p_te
            oof_q50_pass[test_mask] = p_te >= thr_q50

        valid = np.isfinite(oof_probs) & oos_mask.to_numpy()
        y_v = df.loc[valid, "y"].to_numpy(dtype=int)
        r_v = df.loc[valid, "net_ret"].to_numpy(dtype=float)
        p_v = oof_probs[valid]
        q_v = oof_q50_pass[valid]

        auc = roc_auc_score_exact(y_v, p_v)
        brier = float(np.mean((p_v - y_v) ** 2))

        m50 = p_v >= 0.50
        p50_rate = float(np.mean(m50))
        wr50 = float(np.mean(y_v[m50])) if np.any(m50) else 0.0
        bps50 = float(np.mean(r_v[m50]) * 1e4) if np.any(m50) else 0.0
        sum50 = float(np.sum(r_v[m50]) * 100.0) if np.any(m50) else 0.0

        pq_rate = float(np.mean(q_v))
        wrq = float(np.mean(y_v[q_v])) if np.any(q_v) else 0.0
        bpsq = float(np.mean(r_v[q_v]) * 1e4) if np.any(q_v) else 0.0
        sumq = float(np.sum(r_v[q_v]) * 100.0) if np.any(q_v) else 0.0

        print(
            f"  {fs_name:<22} | {auc:5.3f} {brier:6.4f} | "
            f"{p50_rate:7.1%} {wr50:6.1%} {bps50:+7.1f} {sum50:+7.1f}% | "
            f"{pq_rate:7.1%} {wrq:6.1%} {bpsq:+7.1f} {sumq:+7.1f}%"
        )


# =============================================================================
# 4. Production FuturesPro V5 Signal-Processing Variants (36m 1h Panel)
# =============================================================================


def apply_entry_only_quality_gate(
    weights: pd.DataFrame,
    gate_df: pd.DataFrame,
) -> pd.DataFrame:
    """Strictly causal entry-only gate on a portfolio weight matrix.

    When gate_df[t, c] is False:
    - Existing positions can be held, shrunk, or exited to 0.
    - NEW opens (prev==0 -> tgt!=0), flips (sign change -> go flat instead), and
      adds (|tgt| > |prev| same sign -> hold prev) are blocked.
    Never blocks stops, exits, or de-risking.
    """
    w_in = weights.to_numpy(dtype=float)
    g = gate_df.reindex(index=weights.index, columns=weights.columns, fill_value=True).to_numpy(
        dtype=bool
    )
    n_rows, n_cols = w_in.shape
    out = np.zeros_like(w_in)
    cur = np.zeros(n_cols, dtype=float)
    for t in range(n_rows):
        tgt = w_in[t]
        gt = g[t]
        for j in range(n_cols):
            if gt[j]:
                cur[j] = tgt[j]
            else:
                prev = cur[j]
                want = tgt[j]
                if want == 0.0:
                    cur[j] = 0.0
                elif prev == 0.0:
                    cur[j] = 0.0  # block new entry
                elif (prev > 0.0 and want < 0.0) or (prev < 0.0 and want > 0.0):
                    cur[j] = 0.0  # allow exiting old side, block opening opposite side
                elif abs(want) < abs(prev):
                    cur[j] = want  # allow reduce-only shrink
                else:
                    cur[j] = prev  # block add while gated
        out[t] = cur
    return pd.DataFrame(out, index=weights.index, columns=weights.columns)


def generate_v5_kalman_variant(
    ohlcv_map: dict[str, pd.DataFrame],
    cfg: FuturesProConfig,
    *,
    replace_tsmom_ema: bool = False,
    replace_btc_regime_ema: bool = False,
    res_z_dampen: float = 0.0,
    q_vel_tsmom: float = 2e-4,
    q_vel_btc: float = 5e-5,
) -> pd.DataFrame:
    """V5 variant replacing EMA36/144 (TSMOM) and/or EMA72/288 (BTC regime) with Adaptive Kalman."""
    closes = pd.DataFrame({k: v["close"] for k, v in ohlcv_map.items()}).sort_index().ffill()
    rets = closes.pct_change()
    bar_vol = rets.ewm(span=cfg.vol_span, min_periods=24, adjust=False).std().clip(lower=1e-4)
    daily_vol = bar_vol * np.sqrt(float(cfg.bars_per_day))

    # --- TSMOM sleeve (with optional Kalman slope replacing EMA36/144) ---
    slow_score = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    for h in cfg.slow_horizons:
        mom_z = closes.pct_change(h) / (bar_vol * np.sqrt(float(h)))
        slow_score += np.tanh(mom_z * cfg.tsmom_tanh_scale) / len(cfg.slow_horizons)

    if replace_tsmom_ema:
        fast_dir = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
        res_z_df = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
        for c in closes.columns:
            kf = adaptive_kalman_logprice(
                closes[c].to_numpy(dtype=float),
                q_vel=q_vel_tsmom,
                q_lvl=0.05,
                vol_span=cfg.vol_span,
                adaptive_innov=True,
            )
            fast_dir[c] = np.sign(kf.slope)
            res_z_df[c] = kf.res_z
    else:
        ema_fast = closes.ewm(span=cfg.fast_confirm_span, adjust=False).mean()
        ema_mid = closes.ewm(span=cfg.mid_confirm_span, adjust=False).mean()
        fast_dir = np.sign(ema_fast - ema_mid)
        res_z_df = None

    disagree = (np.sign(slow_score) != fast_dir) | (slow_score.abs() < cfg.tsmom_min_score)
    sig = slow_score.where(~disagree, 0.0)
    if res_z_dampen > 0.0 and res_z_df is not None:
        # Attenuate TSMOM when price is severely overextended in trade direction (res_z * side > 2)
        overext = (res_z_df * np.sign(sig) - 2.0).clip(lower=0.0, upper=3.0) / 3.0
        sig = sig * (1.0 - res_z_dampen * overext)

    n_coins = max(1, closes.shape[1])
    corr_factor = _portfolio_corr_factor(n_coins, cfg)
    per_coin_tvol = cfg.target_daily_vol / max(1.0, corr_factor)
    raw_w = (sig * (per_coin_tvol / daily_vol)).fillna(0.0)

    mkt_vol = daily_vol.mean(axis=1)
    med_vol = (
        mkt_vol.rolling(cfg.bars_per_day * 30, min_periods=cfg.bars_per_day * 4)
        .median()
        .fillna(0.03)
        .clip(lower=0.01)
    )
    vol_ratio = (mkt_vol / med_vol).clip(lower=1.0)
    brake = np.where(vol_ratio > cfg.vol_brake_threshold, cfg.vol_brake_threshold / vol_ratio, 1.0)
    raw_w = raw_w.mul(brake, axis=0).clip(lower=-cfg.max_single_weight, upper=cfg.max_single_weight)
    gross = raw_w.abs().sum(axis=1)
    cap_mult = np.where(
        gross > cfg.max_gross_leverage, cfg.max_gross_leverage / np.maximum(gross, 1e-12), 1.0
    )
    raw_w = raw_w.mul(cap_mult, axis=0)
    warmup = max(max(cfg.slow_horizons), cfg.mid_confirm_span, cfg.vol_span)
    raw_w.iloc[:warmup] = 0.0

    epoch = pd.Timestamp("1970-01-01", tz=closes.index.tz)
    epoch_hours = ((closes.index - epoch) // pd.Timedelta(hours=1)).to_numpy(dtype=np.int64)
    w_arr = raw_w.to_numpy(dtype=float)
    out = np.zeros_like(w_arr)
    cur = np.zeros(w_arr.shape[1], dtype=float)
    for t in range(warmup, len(w_arr)):
        tgt = w_arr[t]
        exit_mask = (tgt == 0.0) & (cur != 0.0)
        if np.any(exit_mask):
            cur = np.where(exit_mask, 0.0, cur)
        if cfg.fast_reduce_every > 0 and int(epoch_hours[t]) % cfg.fast_reduce_every == 0:
            same_sign = (np.sign(tgt) == np.sign(cur)) & (cur != 0.0)
            shrink = same_sign & ((np.abs(cur) - np.abs(tgt)) >= cfg.turnover_buffer)
            if np.any(shrink):
                cur = np.where(shrink, tgt, cur)
        if int(epoch_hours[t]) % cfg.rebalance_every == 0:
            diff = np.abs(tgt - cur)
            flip = np.sign(tgt) != np.sign(cur)
            cur = np.where((diff >= cfg.turnover_buffer) | flip, tgt, cur)
        out[t] = cur
    w_ts = pd.DataFrame(out, index=closes.index, columns=closes.columns)

    # Other 3 sleeves identical to production V5
    w_ch = _chandelier_donchian_weights(ohlcv_map, cfg)
    slow_blend = cfg.w_tsmom * w_ts + cfg.w_chandelier * w_ch

    # BTC macro regime filter applied to slow_blend (exact match to production V5)
    if cfg.use_btc_regime_filter and replace_btc_regime_ema:
        btc_c = closes["BTC"] if "BTC" in closes.columns else closes.mean(axis=1)
        kf_btc = adaptive_kalman_logprice(
            btc_c.to_numpy(dtype=float),
            q_vel=q_vel_btc,
            q_lvl=0.05,
            vol_span=cfg.vol_span,
            adaptive_innov=True,
        )
        btc_dir = pd.Series(np.sign(kf_btc.slope), index=closes.index)
        # Strength saturates at |slope_z| = 2.0 (analogous to 2% EMA gap)
        btc_strength = pd.Series(
            np.clip(np.abs(kf_btc.slope_z) / 2.0, 0.0, 1.0), index=closes.index
        )
        out_b = slow_blend.copy()
        for col in out_b.columns:
            oppose = (
                (np.sign(out_b[col]) != 0.0) & (np.sign(out_b[col]) != btc_dir) & (btc_dir != 0.0)
            )
            scale = (1.0 - cfg.btc_filter_decay * btc_strength).clip(lower=0.0, upper=1.0)
            out_b[col] = out_b[col].mul(scale.where(oppose, 1.0))
        slow_blend = out_b
    elif cfg.use_btc_regime_filter:
        slow_blend = _apply_btc_regime_filter(slow_blend, closes, cfg)

    blended = slow_blend
    if cfg.w_supertrend_6h > 0.0:
        w_s6 = _supertrend_tf_weights(ohlcv_map, cfg, hours=6, mult=cfg.st_6h_mult)
        blended = blended + cfg.w_supertrend_6h * w_s6
    if cfg.w_supertrend_8h > 0.0:
        w_s8 = _supertrend_tf_weights(ohlcv_map, cfg, hours=8, mult=cfg.st_8h_mult)
        blended = blended + cfg.w_supertrend_8h * w_s8

    gross_b = blended.abs().sum(axis=1)
    cap_b = np.where(
        gross_b > cfg.max_gross_leverage,
        cfg.max_gross_leverage / np.maximum(gross_b, 1e-12),
        1.0,
    )
    blended = blended.mul(cap_b, axis=0)
    if cfg.oversold_short_rsi_thr > 0.0 and not blended.empty:
        rsi_df = compute_causal_rsi(
            ohlcv_map,
            blended.index,
            hours=cfg.oversold_short_rsi_hours,
            period=cfg.oversold_short_rsi_period,
        )
        blended, _ = apply_oversold_short_filter(blended, rsi_df, cfg)
    return blended


# =============================================================================
# 5. Main Empirical Audit Driver
# =============================================================================


def run_null_calibration_and_causality(btc_15m: pd.DataFrame) -> None:
    print("=" * 96)
    print("SECTION 0: NULL CALIBRATION (Synthetic Random Walk H=0.50) & CAUSALITY CHECKS")
    print("=" * 96)
    rng = np.random.default_rng(42)
    rw_lp = np.cumsum(rng.normal(0.0, 0.005, size=10_000))
    rw_px = 100.0 * np.exp(rw_lp)
    h_msd = causal_hurst_msd(rw_px, window=100)
    h_rs = causal_hurst_rs(rw_px, window=100)
    kf = adaptive_kalman_logprice(rw_px, q_vel=5e-4, q_lvl=0.05, adaptive_innov=True)
    hm = h_msd[np.isfinite(h_msd)]
    hr = h_rs[np.isfinite(h_rs)]
    sz = np.abs(kf.slope_z[200:])
    ps = kf.power_snr[200:]
    print(
        f"  Random Walk (N=10,000, W=100) | Hurst_MSD: mean={hm.mean():.3f} std={hm.std():.3f} "
        f"P(>0.55)={(hm > 0.55).mean():.1%} P(>0.60)={(hm > 0.60).mean():.1%}"
    )
    print(
        f"  Random Walk (N=10,000, W=100) | Hurst_RS : mean={hr.mean():.3f} std={hr.std():.3f} "
        f"P(>0.55)={(hr > 0.55).mean():.1%} P(>0.60)={(hr > 0.60).mean():.1%}"
    )
    print(
        f"  Random Walk (N=10,000, W=100) | |KF_SlZ| : mean={sz.mean():.3f} std={sz.std():.3f} "
        f"P(>1.0)={(sz > 1.0).mean():.1%} P(>1.5)={(sz > 1.5).mean():.1%} | "
        f"PowerSNR mean={ps.mean():.3f}"
    )

    # Strict causality & extension invariance on real BTC 15m data
    sub = btc_15m.iloc[:1200]
    spec_cross = ScalperSpec("cross")
    spec_kf = ScalperSpec("kalman", q_vel=5e-4, adaptive_innov=True)

    def _gated_cross(d: dict[str, pd.DataFrame]) -> pd.DataFrame:
        df_c = d["BTC"]
        c_np = df_c["close"].to_numpy(dtype=float)
        h = causal_hurst_msd(c_np, window=100)
        kf_c = adaptive_kalman_logprice(c_np, q_vel=5e-4, adaptive_innov=True)
        g = (h > 0.52) & (np.abs(kf_c.slope_z) > 1.0)
        w, _, _ = build_ema_cross_weights(df_c, "BTC", spec_cross, entry_gate=g)
        return w

    def _kf_scalper(d: dict[str, pd.DataFrame]) -> pd.DataFrame:
        w, _, _ = build_kalman_scalper_weights(d["BTC"], "BTC", spec_kf)
        return w

    assert verify_zero_lookahead(_gated_cross, {"BTC": sub})
    assert verify_extension_invariance(_gated_cross, {"BTC": sub})
    assert verify_zero_lookahead(_kf_scalper, {"BTC": sub})
    assert verify_extension_invariance(_kf_scalper, {"BTC": sub})
    print(
        "  Causality Audits: verify_zero_lookahead=PASS, verify_extension_invariance=PASS (<1e-12)"
    )


def run_part_a_15m_scalpers() -> None:
    print("\n" + "=" * 96)
    print(
        "PART A: 15-MINUTE SHORT-TERM SCALPERS (12 Months: 2025-12..2026-11, 5 Majors, 35,040 bars)"
    )
    print("=" * 96)

    bars_15m: dict[str, pd.DataFrame] = {}
    fund_15m: dict[str, pd.Series] = {}
    feats_15m: dict[str, pd.DataFrame] = {}
    h_msd_map: dict[str, np.ndarray] = {}
    h_rs_map: dict[str, np.ndarray] = {}
    kf_med_map: dict[str, KalmanOutputs] = {}

    for c in MAJORS_5:
        df = pd.read_parquet(DIR_2026 / f"{c}_15m_merged.parquet").sort_index()
        df.index = pd.to_datetime(df.index, utc=True)
        bars_15m[c] = df[["open", "high", "low", "close", "volume"]].copy()
        fp = DIR_2026 / f"{c}_funding.parquet"
        if fp.exists():
            fs = pd.read_parquet(fp)["rate"].sort_index()
            fs.index = pd.to_datetime(fs.index, utc=True).floor("15min")
            fund_15m[c] = fs.groupby(level=0).mean()
        cl_np = bars_15m[c]["close"].to_numpy(dtype=float)
        h_msd_map[c] = causal_hurst_msd(cl_np, window=100)
        h_rs_map[c] = causal_hurst_rs(cl_np, window=100)
        kf_med_map[c] = adaptive_kalman_logprice(cl_np, q_vel=5e-4, q_lvl=0.05, adaptive_innov=True)
        feats_15m[c] = build_feature_table_for_coin(bars_15m[c])

    cons = load_constraints_map(list(MAJORS_5))
    costs_15m = make_cost_configs(96)
    bt_zero = FuturesBacktestConfig(
        initial_capital=10_000.0,
        taker_fee=0.0,
        slippage=0.0,
        alt_slippage_mult=1.0,
        vol_slippage_k=0.0,
        execution_delay_bps=0.0,
        funding_rate_8h=0.0,
        dynamic_funding=False,
        bars_per_day=96,
    )
    bt_maker = costs_15m["Maker"]
    bt_taker = costs_15m["Taker"]

    # Empirical distribution of Hurst & SNR on real BTC 15m
    hm_btc = h_msd_map["BTC"][WARMUP_15M:]
    hr_btc = h_rs_map["BTC"][WARMUP_15M:]
    sz_btc = np.abs(kf_med_map["BTC"].slope_z[WARMUP_15M:])
    ps_btc = kf_med_map["BTC"].power_snr[WARMUP_15M:]
    print(
        f"  Real BTC 15m (12m) Dist | Hurst_MSD: mean={np.nanmean(hm_btc):.3f} "
        f"P(>0.52)={(hm_btc > 0.52).mean():.1%} P(>0.55)={(hm_btc > 0.55).mean():.1%} | "
        f"Hurst_RS: mean={np.nanmean(hr_btc):.3f} P(>0.55)={(hr_btc > 0.55).mean():.1%}"
    )
    print(
        f"  Real BTC 15m (12m) Dist | |KF_SlZ|: mean={sz_btc.mean():.3f} "
        f"P(>1.0)={(sz_btc > 1.0).mean():.1%} P(>1.5)={(sz_btc > 1.5).mean():.1%} | "
        f"PowerSNR: mean={ps_btc.mean():.3f} P(>0.55)={(ps_btc > 0.55).mean():.1%}"
    )

    def _gate_dict(c: str) -> dict[str, np.ndarray | None]:
        hm = h_msd_map[c]
        hr = h_rs_map[c]
        sz = np.abs(kf_med_map[c].slope_z)
        ps = kf_med_map[c].power_snr
        return {
            "G0_Base (NoGate)": None,
            "G1_HurstMSD>0.52": hm > 0.52,
            "G2_HurstMSD>0.55": hm > 0.55,
            "G3_HurstRS>0.55": hr > 0.55,
            "G4_KF_SNR>1.0": sz > 1.0,
            "G5_KF_SNR>1.5": sz > 1.5,
            "G6_PowSNR>0.55": ps > 0.55,
            "G7_Combo_Soft(H52&S1)": (hm > 0.52) & (sz > 1.0),
            "G8_Combo_Str(H55&S1.5)": (hm > 0.55) & (sz > 1.5),
            "G9_AntiHurst(H<0.48)": hm < 0.48,
        }

    # --- A1: Proposal 1 Gate on EMA-Cross & Breakout (5-Major Avg + BTC detail) ---
    for strat_name, spec, builder in (
        ("EMA7/25+MACD Cross (15m)", ScalperSpec("cross", lev=1.0), build_ema_cross_weights),
        ("Donchian24+ROC Breakout (15m)", ScalperSpec("breakout", lev=1.0), build_breakout_weights),
    ):
        print(
            f"\n--- A1 (Proposal 1 Gate): {strat_name} [5-Major Equal-Weight Portfolio, 1x Lev] ---"
        )
        print(
            f"  {'Variant':<24} | {'ZeroRet':>8} {'ZSh':>5} | "
            f"{'MakRet':>8} {'MSh':>5} {'MDD':>5} | "
            f"{'TakRet':>8} {'TSh':>5} | {'Trades':>6} {'TO':>6} {'FeeCut':>7}"
        )
        print("  " + "-" * 102)
        base_to = None
        for gname in _gate_dict("BTC").keys():
            w_cols = {}
            s_map = {}
            tot_ev = 0
            for c in MAJORS_5:
                g_arr = _gate_dict(c)[gname]
                wc, sc, ev = builder(bars_15m[c], c, spec, entry_gate=g_arr)
                w_cols[c] = wc[c] / float(len(MAJORS_5))
                s_map[c] = sc
                tot_ev += len(ev)
            w_port = pd.DataFrame(w_cols)
            r0 = run_futures_portfolio_backtest(bars_15m, w_port, bt_zero, stop_levels=s_map)
            rm = run_futures_portfolio_backtest(
                bars_15m,
                w_port,
                bt_maker,
                funding_map=fund_15m,
                stop_levels=s_map,
                constraints=cons,
            )
            rt = run_futures_portfolio_backtest(
                bars_15m,
                w_port,
                bt_taker,
                funding_map=fund_15m,
                stop_levels=s_map,
                constraints=cons,
            )
            to_val = float(rm.metrics.total_turnover)
            if base_to is None:
                base_to = max(to_val, 1e-9)
            fee_cut = 1.0 - to_val / base_to
            print(
                f"  {gname:<24} | {r0.metrics.total_return:+7.1%} {r0.metrics.sharpe_ratio:5.2f} | "
                f"{rm.metrics.total_return:+7.1%} {rm.metrics.sharpe_ratio:5.2f} "
                f"{rm.metrics.max_drawdown:5.1%} | "
                f"{rt.metrics.total_return:+7.1%} {rt.metrics.sharpe_ratio:5.2f} | "
                f"{tot_ev:6d} {to_val:5.1f}x {fee_cut:+6.1%}"
            )

    # --- A2: Proposal 2a — Replace EMA7/25+MACD with Adaptive Kalman Slope & ResZ ---
    print(
        "\n--- A2 (Proposal 2a): Adaptive Kalman Filter vs EMA7/25+MACD [5-Major 15m, 1x Lev] ---"
    )
    print(
        f"  {'Variant':<28} | {'ZeroRet':>8} {'ZSh':>5} | "
        f"{'MakRet':>8} {'MSh':>5} {'MDD':>5} | "
        f"{'TakRet':>8} {'TSh':>5} | {'Trades':>6} {'TO':>6}"
    )
    print("  " + "-" * 98)

    a2_specs: list[tuple[str, str, ScalperSpec, bool]] = [
        ("EMA7/25+MACD (Baseline)", "cross", ScalperSpec("cross", lev=1.0), False),
        (
            "KF_Fast (q=2e-3, z=1.25)",
            "kalman",
            ScalperSpec("kalman", lev=1.0, q_vel=2e-3, kf_enter_z=1.25, kf_flip_z=1.75),
            False,
        ),
        (
            "KF_Med  (q=5e-4, z=1.25)",
            "kalman",
            ScalperSpec("kalman", lev=1.0, q_vel=5e-4, kf_enter_z=1.25, kf_flip_z=1.75),
            False,
        ),
        (
            "KF_Slow (q=1e-4, z=1.25)",
            "kalman",
            ScalperSpec("kalman", lev=1.0, q_vel=1e-4, kf_enter_z=1.25, kf_flip_z=1.75),
            False,
        ),
        (
            "KF_Adapt(q=5e-4, z=1.25)",
            "kalman",
            ScalperSpec(
                "kalman", lev=1.0, q_vel=5e-4, adaptive_innov=True, kf_enter_z=1.25, kf_flip_z=1.75
            ),
            False,
        ),
        (
            "KF_Adapt+ResZ(|rz|<1.5)",
            "kalman",
            ScalperSpec(
                "kalman",
                lev=1.0,
                q_vel=5e-4,
                adaptive_innov=True,
                kf_enter_z=1.25,
                kf_flip_z=1.75,
                kf_res_max=1.5,
            ),
            False,
        ),
        (
            "KF_Adapt+Gate(H52&S1.5)",
            "kalman",
            ScalperSpec(
                "kalman", lev=1.0, q_vel=5e-4, adaptive_innov=True, kf_enter_z=1.50, kf_flip_z=2.0
            ),
            True,
        ),
        (
            "KF_Slow+Gate(H55)",
            "kalman",
            ScalperSpec(
                "kalman", lev=1.0, q_vel=1e-4, adaptive_innov=True, kf_enter_z=1.50, kf_flip_z=2.0
            ),
            True,
        ),
    ]
    for label, kind, sp, use_h_gate in a2_specs:
        w_cols = {}
        s_map = {}
        tot_ev = 0
        for c in MAJORS_5:
            g_arr = (h_msd_map[c] > (0.55 if "H55" in label else 0.52)) if use_h_gate else None
            if kind == "cross":
                wc, sc, ev = build_ema_cross_weights(bars_15m[c], c, sp, entry_gate=g_arr)
            else:
                wc, sc, ev = build_kalman_scalper_weights(bars_15m[c], c, sp, entry_gate=g_arr)
            w_cols[c] = wc[c] / float(len(MAJORS_5))
            s_map[c] = sc
            tot_ev += len(ev)
        w_port = pd.DataFrame(w_cols)
        r0 = run_futures_portfolio_backtest(bars_15m, w_port, bt_zero, stop_levels=s_map)
        rm = run_futures_portfolio_backtest(
            bars_15m, w_port, bt_maker, funding_map=fund_15m, stop_levels=s_map, constraints=cons
        )
        rt = run_futures_portfolio_backtest(
            bars_15m, w_port, bt_taker, funding_map=fund_15m, stop_levels=s_map, constraints=cons
        )
        print(
            f"  {label:<28} | {r0.metrics.total_return:+7.1%} {r0.metrics.sharpe_ratio:5.2f} | "
            f"{rm.metrics.total_return:+7.1%} {rm.metrics.sharpe_ratio:5.2f} "
            f"{rm.metrics.max_drawdown:5.1%} | "
            f"{rt.metrics.total_return:+7.1%} {rt.metrics.sharpe_ratio:5.2f} | "
            f"{tot_ev:6d} {rm.metrics.total_turnover:5.1f}x"
        )

    # --- A3: Proposal 2b — Walk-Forward OOS Meta-Labeling on 15m Primary Events ---
    feature_sets_15m = {
        "F0_Trad_TA": [
            "dir_ema_sep",
            "dir_macd",
            "dir_rsi",
            "atr_pct",
            "vol_ratio",
            "dir_ret4",
            "dir_ret16",
        ],
        "F1_TA+Hurst_SNR": [
            "dir_ema_sep",
            "dir_macd",
            "dir_rsi",
            "atr_pct",
            "vol_ratio",
            "dir_ret4",
            "dir_ret16",
            "hurst_msd",
            "hurst_rs",
            "kf_slope_abs",
            "kf_power_snr",
        ],
        "F2_Kalman_Only": [
            "dir_kf_slope_z",
            "dir_kf_slope_norm",
            "dir_kf_res_z",
            "kf_res_abs",
            "dir_kf_innov_z",
            "dir_kf_accel",
            "dir_kf_fast_z",
            "kf_power_snr",
            "dir_rsi",
            "atr_pct",
            "vol_ratio",
        ],
        "F3_Full_SigProc": [
            "dir_ema_sep",
            "dir_macd",
            "dir_rsi",
            "atr_pct",
            "vol_ratio",
            "dir_ret4",
            "dir_ret16",
            "hurst_msd",
            "hurst_rs",
            "dir_kf_slope_z",
            "kf_slope_abs",
            "dir_kf_slope_norm",
            "dir_kf_res_z",
            "kf_res_abs",
            "dir_kf_innov_z",
            "dir_kf_accel",
            "dir_kf_fast_z",
            "kf_power_snr",
        ],
    }

    for prim_name, sp, builder in (
        ("EMA7/25+MACD 15m (5 Majors)", ScalperSpec("cross", lev=1.0), build_ema_cross_weights),
        ("Breakout24 15m (5 Majors)", ScalperSpec("breakout", lev=1.0), build_breakout_weights),
        (
            "Kalman_Adapt 15m (5 Majors)",
            ScalperSpec("kalman", lev=1.0, q_vel=5e-4, adaptive_innov=True),
            build_kalman_scalper_weights,
        ),
    ):
        rows: list[dict] = []
        for c in MAJORS_5:
            df_c = bars_15m[c]
            ft = feats_15m[c]
            atr_arr = ft["atr_pct"].to_numpy(dtype=float)
            _, _, evs = builder(df_c, c, sp)
            for ev in evs:
                t = ev["idx"]
                side = float(ev["side"])
                y, net_r = triple_barrier_directional_outcome(
                    df_c, t, ev["side"], atr_arr, k_atr=1.5, horizon=16, fee_rt=0.0006
                )
                r = ft.iloc[t]
                rows.append(
                    {
                        "ts": df_c.index[t],
                        "coin": c,
                        "side": side,
                        "y": y,
                        "net_ret": net_r,
                        "dir_ema_sep": side * float(r["ema_sep"]),
                        "dir_macd": side * float(r["macd_hist_norm"]),
                        "dir_rsi": side * float(r["rsi14_c"]),
                        "atr_pct": float(r["atr_pct"]),
                        "vol_ratio": float(r["vol_ratio"]),
                        "dir_ret4": side * float(r["ret4_norm"]),
                        "dir_ret16": side * float(r["ret16_norm"]),
                        "hurst_msd": float(r["hurst_msd"]),
                        "hurst_rs": float(r["hurst_rs"]),
                        "dir_kf_slope_z": side * float(r["kf_slope_z"]),
                        "kf_slope_abs": float(r["kf_slope_abs"]),
                        "dir_kf_slope_norm": side * float(r["kf_slope_norm"]),
                        "dir_kf_res_z": side * float(r["kf_res_z"]),
                        "kf_res_abs": float(r["kf_res_abs"]),
                        "dir_kf_innov_z": side * float(r["kf_innov_z"]),
                        "dir_kf_accel": side * float(r["kf_accel"]),
                        "dir_kf_fast_z": side * float(r["kf_fast_slope_z"]),
                        "kf_power_snr": float(r["kf_power_snr"]),
                    }
                )
        run_walkforward_meta_audit(
            prim_name,
            pd.DataFrame(rows),
            feature_sets_15m,
            purge_td=pd.Timedelta(hours=6),
            min_train_months=3,
        )


def run_part_b_v5_36m() -> None:
    print("\n" + "=" * 96)
    print("PART B: PRODUCTION FUTURESPRO V5 (36 Continuous Months: 2023-12..2026-11, 18 Coins, 1h)")
    print("=" * 96)

    c0, _, v0, f0 = load_vision_dir(DIR_2024)
    c1, _, v1, f1 = load_vision_dir(DIR_2025)
    c2, _, v2, f2 = load_vision_dir(DIR_2026)
    coins_all = sorted(set(c0) & set(c1) & set(c2))
    coins_18 = [c for c in COINS_18 if c in coins_all]

    n0 = len(v0[coins_18[0]])
    n1 = len(v1[coins_18[0]])
    v36, f36 = stitch_two_years(v0, f0, v1, f1, coins_18)
    v36, f36 = stitch_two_years(v36, f36, v2, f2, coins_18)
    idx = v36[coins_18[0]].index
    mid_y0, mid_y1 = n0, n0 + n1
    ohlcv_18 = {c: v36[c][["open", "high", "low", "close", "volume"]].copy() for c in coins_18}
    cons = load_constraints_map(coins_18)
    costs = make_cost_configs(24)
    bt_maker = costs["Maker"]
    bt_taker = costs["Taker"]

    print(f"  36m Panel: {len(coins_18)} coins x {len(idx)} bars [{idx[0]} -> {idx[-1]}]")

    cfg_v5 = FuturesProConfig(crowding_scope="off")
    _, stops_v5 = _chandelier_direction_with_stops(ohlcv_18, cfg_v5)
    w_base = generate_futures_pro_weights(ohlcv_18, cfg_v5)

    # Precompute causal Hurst + Adaptive Kalman for all 18 coins on 1h bars
    h_msd_1h = pd.DataFrame(index=idx, columns=coins_18, dtype=float)
    h_rs_1h = pd.DataFrame(index=idx, columns=coins_18, dtype=float)
    kf_sz_1h = pd.DataFrame(index=idx, columns=coins_18, dtype=float)
    kf_ps_1h = pd.DataFrame(index=idx, columns=coins_18, dtype=float)
    feats_1h: dict[str, pd.DataFrame] = {}

    for c in coins_18:
        cl_np = ohlcv_18[c]["close"].to_numpy(dtype=float)
        h_msd_1h[c] = causal_hurst_msd(cl_np, window=100)
        h_rs_1h[c] = causal_hurst_rs(cl_np, window=100)
        kf_c = adaptive_kalman_logprice(
            cl_np, q_vel=5e-4, q_lvl=0.05, vol_span=48, adaptive_innov=True
        )
        kf_sz_1h[c] = np.abs(kf_c.slope_z)
        kf_ps_1h[c] = kf_c.power_snr
        feats_1h[c] = build_feature_table_for_coin(ohlcv_18[c])

    # Bit-for-bit parity check: variant with both flags False MUST equal w_base
    w_parity = generate_v5_kalman_variant(
        ohlcv_18, cfg_v5, replace_tsmom_ema=False, replace_btc_regime_ema=False
    )
    parity_diff = float((w_parity - w_base).abs().max().max())
    assert parity_diff < 1e-12, f"V5 parity mismatch: {parity_diff}"
    print(f"  V5 Parity Check (flags=False vs prod): max_diff={parity_diff:.2e} PASS")

    # Causality audit on V5 Kalman replacement + entry gate (subset 1200 bars x 4 coins)
    sub_4 = {c: ohlcv_18[c].iloc[:1200] for c in coins_18[:4]}
    assert verify_zero_lookahead(
        lambda d: generate_v5_kalman_variant(
            d, cfg_v5, replace_tsmom_ema=True, replace_btc_regime_ema=True, res_z_dampen=0.4
        ),
        sub_4,
    )
    assert verify_extension_invariance(
        lambda d: generate_v5_kalman_variant(
            d, cfg_v5, replace_tsmom_ema=True, replace_btc_regime_ema=True, res_z_dampen=0.4
        ),
        sub_4,
    )
    print("  V5 Kalman Variant Causality: zero_lookahead=PASS, extension_invariance=PASS (<1e-12)")

    # Build candidate weight matrices
    btc_h_gate = pd.DataFrame(
        np.repeat((h_msd_1h["BTC"].to_numpy() > 0.52)[:, None], len(coins_18), axis=1),
        index=idx,
        columns=coins_18,
    )
    btc_combo_gate = pd.DataFrame(
        np.repeat(
            ((h_msd_1h["BTC"].to_numpy() > 0.52) & (kf_sz_1h["BTC"].to_numpy() > 1.0))[:, None],
            len(coins_18),
            axis=1,
        ),
        index=idx,
        columns=coins_18,
    )

    variants: dict[str, pd.DataFrame] = {
        "V5_Base (Prod)": w_base,
        # Proposal 1: Signal Quality Gates (Entry-Only)
        "P1_Coin_H>0.52": apply_entry_only_quality_gate(w_base, h_msd_1h > 0.52),
        "P1_Coin_H>0.55": apply_entry_only_quality_gate(w_base, h_msd_1h > 0.55),
        "P1_Coin_SNR>1.0": apply_entry_only_quality_gate(w_base, kf_sz_1h > 1.0),
        "P1_Coin_H52&SNR1": apply_entry_only_quality_gate(
            w_base, (h_msd_1h > 0.52) & (kf_sz_1h > 1.0)
        ),
        "P1_Coin_H55&SNR1.5": apply_entry_only_quality_gate(
            w_base, (h_msd_1h > 0.55) & (kf_sz_1h > 1.5)
        ),
        "P1_BTC_H>0.52": apply_entry_only_quality_gate(w_base, btc_h_gate),
        "P1_BTC_H52&SNR1": apply_entry_only_quality_gate(w_base, btc_combo_gate),
        # Proposal 2a: Kalman replacing EMA crossovers
        "P2_KF_TSMOM": generate_v5_kalman_variant(
            ohlcv_18, cfg_v5, replace_tsmom_ema=True, replace_btc_regime_ema=False
        ),
        "P2_KF_BTCRegime": generate_v5_kalman_variant(
            ohlcv_18, cfg_v5, replace_tsmom_ema=False, replace_btc_regime_ema=True
        ),
        "P2_KF_Both": generate_v5_kalman_variant(
            ohlcv_18, cfg_v5, replace_tsmom_ema=True, replace_btc_regime_ema=True
        ),
        "P2_KF_Both+ResDamp": generate_v5_kalman_variant(
            ohlcv_18, cfg_v5, replace_tsmom_ema=True, replace_btc_regime_ema=True, res_z_dampen=0.4
        ),
    }

    for clbl, bt_c in (("Maker", bt_maker), ("Taker", bt_taker)):
        print(f"\n--- Part B Results [{clbl}] (36m Continuous: Y0=23-24, Y1=24-25, Y2=25-26) ---")
        print(
            f"  {'Variant':<20} | {'Y0(23-24)':>13} | {'Y1(24-25)':>13} | {'Y2(25-26)':>13} | "
            f"{'36mRet':>8} {'CAGR':>6} {'Sh':>5} {'DD':>5} {'TO':>6} {'FeeCut':>7} {'p(>B)':>6}"
        )
        print("  " + "-" * 124)

        base_eq = None
        base_to = None
        for vname, w_mat in variants.items():
            st, res = eval_mn(vname, ohlcv_18, w_mat, bt_c, f36, cons, stop_levels=stops_v5)
            eq = res.equity_curve
            y0 = slice_metrics(eq, WARMUP_1H, mid_y0, "Y0")
            y1 = slice_metrics(eq, mid_y0, mid_y1, "Y1")
            y2 = slice_metrics(eq, mid_y1, None, "Y2")
            cagr, _ = annual_cagr_calmar(eq, st, warmup=WARMUP_1H)
            to_v = float(res.metrics.total_turnover)
            if base_eq is None:
                base_eq = eq
                base_to = max(to_v, 1e-9)
                p_str = "  ref "
            else:
                bt_d = block_bootstrap_sharpe_ci(eq, ref_eq=base_eq, warmup=WARMUP_1H)
                p_str = f"{bt_d['p_diff_le_zero']:6.3f}"
            fee_cut = 1.0 - to_v / base_to
            print(
                f"  {vname:<20} | "
                f"{y0.ret_pct:+6.1f}%/S{y0.sharpe:4.2f} | "
                f"{y1.ret_pct:+6.1f}%/S{y1.sharpe:4.2f} | "
                f"{y2.ret_pct:+6.1f}%/S{y2.sharpe:4.2f} | "
                f"{st.ret:+7.1f}% {cagr:+5.1f}% {st.sharpe:5.2f} {st.max_dd:5.1f}% "
                f"{to_v:5.1f}x {fee_cut:+6.1%} {p_str}"
            )

    # --- B3: Walk-Forward OOS Meta-Labeling on V5 New Entries (36m, 18 Coins) ---
    # Collect every bar where V5 initiates or flips a coin position
    v5_rows: list[dict] = []
    w_np = w_base.to_numpy(dtype=float)
    for j, c in enumerate(coins_18):
        df_c = ohlcv_18[c]
        ft = feats_1h[c]
        atr_arr = ft["atr_pct"].to_numpy(dtype=float)
        col_w = w_np[:, j]
        for t in range(WARMUP_1H, len(col_w) - 48):
            prev = col_w[t - 1]
            cur = col_w[t]
            if abs(cur) < 1e-6:
                continue
            is_new = abs(prev) < 1e-6 or (np.sign(prev) != np.sign(cur))
            if not is_new:
                continue
            side = 1 if cur > 0 else -1
            y, net_r = triple_barrier_directional_outcome(
                df_c, t, side, atr_arr, k_atr=2.0, horizon=48, fee_rt=0.0006
            )
            r = ft.iloc[t]
            v5_rows.append(
                {
                    "ts": df_c.index[t],
                    "coin": c,
                    "side": float(side),
                    "y": y,
                    "net_ret": net_r,
                    "dir_ema_sep": side * float(r["ema_sep"]),
                    "dir_macd": side * float(r["macd_hist_norm"]),
                    "dir_rsi": side * float(r["rsi14_c"]),
                    "atr_pct": float(r["atr_pct"]),
                    "vol_ratio": float(r["vol_ratio"]),
                    "dir_ret4": side * float(r["ret4_norm"]),
                    "dir_ret16": side * float(r["ret16_norm"]),
                    "hurst_msd": float(r["hurst_msd"]),
                    "hurst_rs": float(r["hurst_rs"]),
                    "dir_kf_slope_z": side * float(r["kf_slope_z"]),
                    "kf_slope_abs": float(r["kf_slope_abs"]),
                    "dir_kf_slope_norm": side * float(r["kf_slope_norm"]),
                    "dir_kf_res_z": side * float(r["kf_res_z"]),
                    "kf_res_abs": float(r["kf_res_abs"]),
                    "dir_kf_innov_z": side * float(r["kf_innov_z"]),
                    "dir_kf_accel": side * float(r["kf_accel"]),
                    "dir_kf_fast_z": side * float(r["kf_fast_slope_z"]),
                    "kf_power_snr": float(r["kf_power_snr"]),
                }
            )

    feature_sets_v5 = {
        "F0_Trad_TA": [
            "dir_ema_sep",
            "dir_macd",
            "dir_rsi",
            "atr_pct",
            "vol_ratio",
            "dir_ret4",
            "dir_ret16",
        ],
        "F1_TA+Hurst_SNR": [
            "dir_ema_sep",
            "dir_macd",
            "dir_rsi",
            "atr_pct",
            "vol_ratio",
            "dir_ret4",
            "dir_ret16",
            "hurst_msd",
            "hurst_rs",
            "kf_slope_abs",
            "kf_power_snr",
        ],
        "F2_Kalman_Only": [
            "dir_kf_slope_z",
            "dir_kf_slope_norm",
            "dir_kf_res_z",
            "kf_res_abs",
            "dir_kf_innov_z",
            "dir_kf_accel",
            "dir_kf_fast_z",
            "kf_power_snr",
            "dir_rsi",
            "atr_pct",
            "vol_ratio",
        ],
        "F3_Full_SigProc": [
            "dir_ema_sep",
            "dir_macd",
            "dir_rsi",
            "atr_pct",
            "vol_ratio",
            "dir_ret4",
            "dir_ret16",
            "hurst_msd",
            "hurst_rs",
            "dir_kf_slope_z",
            "kf_slope_abs",
            "dir_kf_slope_norm",
            "dir_kf_res_z",
            "kf_res_abs",
            "dir_kf_innov_z",
            "dir_kf_accel",
            "dir_kf_fast_z",
            "kf_power_snr",
        ],
    }
    run_walkforward_meta_audit(
        "FuturesPro V5 New Entries (1h, 18 Coins, 48h ±2ATR Triple-Barrier)",
        pd.DataFrame(v5_rows),
        feature_sets_v5,
        purge_td=pd.Timedelta(hours=72),
        min_train_months=12,  # Train on Y0+, evaluate strictly OOS on Y1+Y2 (24 months!)
    )

    # --- Also test EMA-Cross vs Adaptive Kalman on 1h (36m, 5 Majors) ---
    print("\n--- Part B4: 1h Medium-Term EMA7/25 vs Adaptive Kalman (36m, 5 Majors, 1x Lev) ---")
    print(
        f"  {'Variant':<28} | {'MakRet':>8} {'MSh':>5} {'MDD':>5} | "
        f"{'TakRet':>8} {'TSh':>5} | {'Trades':>6} {'TO':>6}"
    )
    print("  " + "-" * 84)
    ohlcv_5 = {c: ohlcv_18[c] for c in MAJORS_5 if c in ohlcv_18}
    f_5 = {c: f36[c] for c in ohlcv_5}
    cons_5 = {c: cons[c] for c in ohlcv_5 if c in cons}
    for label, kind, sp, use_g in (
        ("EMA7/25+MACD 1h (Base)", "cross", ScalperSpec("cross", lev=1.0, stop_pct=0.025), False),
        ("EMA7/25+MACD 1h + H52&S1", "cross", ScalperSpec("cross", lev=1.0, stop_pct=0.025), True),
        (
            "KF_Med 1h (q=5e-4)",
            "kalman",
            ScalperSpec("kalman", lev=1.0, q_vel=5e-4, adaptive_innov=True, stop_pct=0.025),
            False,
        ),
        (
            "KF_Slow 1h (q=1e-4)",
            "kalman",
            ScalperSpec("kalman", lev=1.0, q_vel=1e-4, adaptive_innov=True, stop_pct=0.025),
            False,
        ),
        (
            "KF_Slow 1h + H52&S1",
            "kalman",
            ScalperSpec("kalman", lev=1.0, q_vel=1e-4, adaptive_innov=True, stop_pct=0.025),
            True,
        ),
    ):
        w_cols = {}
        s_map = {}
        tot_ev = 0
        for c in ohlcv_5:
            g_arr = (
                ((h_msd_1h[c].to_numpy() > 0.52) & (kf_sz_1h[c].to_numpy() > 1.0))
                if use_g
                else None
            )
            if kind == "cross":
                wc, sc, ev = build_ema_cross_weights(
                    ohlcv_5[c], c, sp, entry_gate=g_arr, warmup=WARMUP_1H
                )
            else:
                wc, sc, ev = build_kalman_scalper_weights(
                    ohlcv_5[c], c, sp, entry_gate=g_arr, warmup=WARMUP_1H
                )
            w_cols[c] = wc[c] / float(len(ohlcv_5))
            s_map[c] = sc
            tot_ev += len(ev)
        w_p = pd.DataFrame(w_cols)
        rm = run_futures_portfolio_backtest(
            ohlcv_5, w_p, bt_maker, funding_map=f_5, stop_levels=s_map, constraints=cons_5
        )
        rt = run_futures_portfolio_backtest(
            ohlcv_5, w_p, bt_taker, funding_map=f_5, stop_levels=s_map, constraints=cons_5
        )
        print(
            f"  {label:<28} | {rm.metrics.total_return:+7.1%} {rm.metrics.sharpe_ratio:5.2f} "
            f"{rm.metrics.max_drawdown:5.1%} | "
            f"{rt.metrics.total_return:+7.1%} {rt.metrics.sharpe_ratio:5.2f} | "
            f"{tot_ev:6d} {rm.metrics.total_turnover:5.1f}x"
        )


def main() -> None:
    btc_15m = pd.read_parquet(DIR_2026 / "BTC_15m_merged.parquet").sort_index()
    btc_15m.index = pd.to_datetime(btc_15m.index, utc=True)
    run_null_calibration_and_causality(btc_15m)
    run_part_a_15m_scalpers()
    run_part_b_v5_36m()


if __name__ == "__main__":
    main()
