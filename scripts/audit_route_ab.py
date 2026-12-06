"""Strict zero-lookahead offline audit: Route A (Kalman Pairs) vs Route B (Meta-Labeling).

Evaluates both routes on real cached Binance USDT-M Perpetual Futures data
(`BTC`, `ETH`, `SOL`) across 1h (367d) and 15m (94d) timeframes, using realized 8h
funding rates, exchange symbol constraints, realistic Taker & Maker cost tiers, and
zero-lookahead / extension-invariance audits.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from quant.backtest.futures_engine import (
    FuturesBacktestConfig,
    FuturesBacktestResult,
    FuturesSymbolConstraints,
    run_futures_portfolio_backtest,
    verify_extension_invariance,
    verify_zero_lookahead,
)
from quant.strategies.denoise import kalman_filter
from quant.strategies.futures_pro import FuturesProConfig, generate_futures_pro_weights

DATA_DIR = Path("data/raw/futures")
COINS_3 = ["BTC", "ETH", "SOL"]
COINS_18 = [
    "BTC", "ETH", "SOL", "BNB", "DOGE", "XRP", "AVAX", "ARB",
    "LINK", "SUI", "AAVE", "NEAR", "UNI", "LTC", "ADA", "APT", "OP", "DOT",
]
PAIRS: tuple[tuple[str, str], ...] = (("ETH", "BTC"), ("SOL", "ETH"), ("SOL", "BTC"))


@dataclass(frozen=True)
class RouteAConfig:
    name: str
    z_window: int
    entry_z: float
    exit_z: float
    stop_z: float
    max_hold_bars: int
    cooldown_bars: int
    delta_alpha: float = 2e-5
    delta_beta: float = 1e-4
    pair_gross_cap: float = 0.50
    require_turning: bool = False
    use_funding_guard: bool = False
    use_clv_exhaustion: bool = False


@dataclass(frozen=True)
class RouteBRuleConfig:
    name: str
    kind: str  # "breakout" | "pullback"
    break_win: int
    vol_win: int
    atr_win: int
    tp_atr: float
    sl_atr: float
    horizon_bars: int
    base_weight: float = 0.45
    max_gross: float = 1.50


def load_universe(coins: list[str], timeframe: str) -> dict[str, pd.DataFrame]:
    raw: dict[str, pd.DataFrame] = {}
    for coin in coins:
        path = DATA_DIR / f"binance_{coin}_USDT_USDT_{timeframe}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        df.index = pd.to_datetime(df.index, utc=True)
        raw[coin] = df.sort_index()
    if not raw:
        return {}
    start_ts = max(df.index[0] for df in raw.values())
    end_ts = min(df.index[-1] for df in raw.values())
    return {
        c: df[(df.index >= start_ts) & (df.index <= end_ts)].copy()
        for c, df in raw.items()
    }


def load_funding_and_constraints(
    coins: list[str],
) -> tuple[dict[str, pd.Series], dict[str, FuturesSymbolConstraints]]:
    funding_map: dict[str, pd.Series] = {}
    for coin in coins:
        fpath = DATA_DIR / f"binance_{coin}_USDT_USDT_funding.parquet"
        if fpath.exists():
            fdf = pd.read_parquet(fpath)
            fdf.index = pd.to_datetime(fdf.index, utc=True)
            funding_map[coin] = fdf["rate"].sort_index()

    constraints: dict[str, FuturesSymbolConstraints] = {}
    cpath = DATA_DIR / "binance_usdtm_constraints.json"
    if cpath.exists():
        raw_c = json.loads(cpath.read_text(encoding="utf-8"))
        for coin in coins:
            item = raw_c.get(coin)
            if isinstance(item, dict):
                constraints[coin] = FuturesSymbolConstraints(**item)
    return funding_map, constraints


def align_causal_funding(
    funding_map: dict[str, pd.Series],
    coins: list[str],
    idx: pd.DatetimeIndex,
    default_rate: float = 0.0001,
) -> dict[str, pd.Series]:
    """Align settled 8h funding rates onto `idx` strictly without future peeking."""
    out: dict[str, pd.Series] = {}
    for coin in coins:
        ser = funding_map.get(coin)
        if ser is None or ser.empty:
            out[coin] = pd.Series(default_rate, index=idx, dtype=float)
            continue
        s = ser.copy()
        s.index = pd.to_datetime(s.index, utc=True).floor("1min")
        s = s.loc[~s.index.duplicated(keep="last")].sort_index()
        aligned = s.reindex(idx.union(s.index)).sort_index().ffill().reindex(idx)
        out[coin] = aligned.fillna(default_rate).astype(float)
    return out


def make_cost_configs(bars_per_day: int) -> dict[str, FuturesBacktestConfig]:
    return {
        "Taker": FuturesBacktestConfig(
            initial_capital=10_000.0,
            taker_fee=0.0005,
            slippage=0.00025,
            alt_slippage_mult=1.2,
            vol_slippage_k=0.5,
            execution_delay_bps=1.0,
            dynamic_funding=False,
            max_gross_leverage=5.0,
            bars_per_day=bars_per_day,
        ),
        "Maker": FuturesBacktestConfig(
            initial_capital=10_000.0,
            taker_fee=0.0002,
            slippage=0.0001,
            alt_slippage_mult=1.1,
            vol_slippage_k=0.25,
            execution_delay_bps=0.5,
            dynamic_funding=False,
            max_gross_leverage=5.0,
            bars_per_day=bars_per_day,
        ),
    }


def _bar_clv(df: pd.DataFrame) -> np.ndarray:
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    rng = np.maximum(high - low, 1e-12)
    return ((close - low) - (high - close)) / rng


def _causal_kalman_regression(
    log_y: np.ndarray,
    log_x: np.ndarray,
    delta_alpha: float,
    delta_beta: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal 2D Kalman regression log_y[t] = alpha[t] + beta[t] * log_x[t] + e[t]."""
    n = len(log_y)
    alphas = np.zeros(n, dtype=float)
    betas = np.ones(n, dtype=float)
    spreads = np.zeros(n, dtype=float)

    theta = np.array([log_y[0] - log_x[0], 1.0], dtype=float)
    p = np.diag([0.5, 0.5])
    q_mat = np.diag([delta_alpha, delta_beta])
    r_ewma = 1e-4

    for t in range(n):
        p_pred = p + q_mat
        h = np.array([1.0, log_x[t]], dtype=float)
        pred_y = float(h @ theta)
        err = float(log_y[t] - pred_y)
        r_ewma = 0.96 * r_ewma + 0.04 * min(0.05, err * err)
        r_obs = max(1e-6, r_ewma)
        s_var = float(h @ p_pred @ h) + r_obs
        gain = (p_pred @ h) / max(1e-12, s_var)
        theta = theta + gain * err
        p = (np.eye(2) - np.outer(gain, h)) @ p_pred

        alphas[t] = theta[0]
        betas[t] = theta[1]
        spreads[t] = float(log_y[t] - (theta[0] + theta[1] * log_x[t]))

    return alphas, betas, spreads


def generate_route_a_weights(
    ohlcv_map: dict[str, pd.DataFrame],
    cfg: RouteAConfig,
    funding_aligned: dict[str, pd.Series] | None = None,
    pairs: tuple[tuple[str, str], ...] = PAIRS,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """Generate strictly causal dynamic Kalman cross-coin spread weights + trade stats."""
    coins = [c for c in COINS_3 if c in ohlcv_map]
    ref_idx = ohlcv_map[coins[0]].index
    n = len(ref_idx)
    weights = pd.DataFrame(0.0, index=ref_idx, columns=coins, dtype=float)
    pair_trades: list[dict[str, object]] = []

    clv_map = {c: _bar_clv(ohlcv_map[c]) for c in coins}

    for coin_y, coin_x in pairs:
        if coin_y not in ohlcv_map or coin_x not in ohlcv_map:
            continue
        log_y = np.log(np.maximum(ohlcv_map[coin_y]["close"].to_numpy(dtype=float), 1e-12))
        log_x = np.log(np.maximum(ohlcv_map[coin_x]["close"].to_numpy(dtype=float), 1e-12))
        _, betas, spreads = _causal_kalman_regression(
            log_y, log_x, cfg.delta_alpha, cfg.delta_beta
        )
        sp_ser = pd.Series(spreads, index=ref_idx)
        sp_mean = sp_ser.rolling(cfg.z_window, min_periods=max(12, cfg.z_window // 2)).mean()
        sp_std = (
            sp_ser.rolling(cfg.z_window, min_periods=max(12, cfg.z_window // 2))
            .std(ddof=1)
            .clip(lower=1e-6)
        )
        z_arr = ((sp_ser - sp_mean) / sp_std).to_numpy(dtype=float)

        fund_y = (
            funding_aligned[coin_y].to_numpy(dtype=float)
            if funding_aligned and coin_y in funding_aligned
            else np.zeros(n, dtype=float)
        )
        fund_x = (
            funding_aligned[coin_x].to_numpy(dtype=float)
            if funding_aligned and coin_x in funding_aligned
            else np.zeros(n, dtype=float)
        )
        clv_diff = clv_map[coin_y] - clv_map[coin_x]

        side = 0  # +1 = long spread (+Y, -beta*X), -1 = short spread (-Y, +beta*X)
        entry_bar = -1
        entry_wy = 0.0
        entry_wx = 0.0
        entry_py = 0.0
        entry_px = 0.0
        cooldown_until = -1
        warmup = max(cfg.z_window, 48)

        wy_arr = np.zeros(n, dtype=float)
        wx_arr = np.zeros(n, dtype=float)

        for t in range(warmup, n):
            z_t = z_arr[t]
            z_prev = z_arr[t - 1]
            beta_t = betas[t]
            if not (np.isfinite(z_t) and np.isfinite(beta_t)):
                continue

            if side != 0:
                held = t - entry_bar
                hit_exit = (side == 1 and z_t >= -cfg.exit_z) or (
                    side == -1 and z_t <= cfg.exit_z
                )
                hit_stop = abs(z_t) >= cfg.stop_z
                hit_time = held >= cfg.max_hold_bars
                if hit_exit or hit_stop or hit_time:
                    py = float(ohlcv_map[coin_y]["close"].iloc[t])
                    px = float(ohlcv_map[coin_x]["close"].iloc[t])
                    gross = entry_wy * (py / entry_py - 1.0) + entry_wx * (px / entry_px - 1.0)
                    pair_trades.append(
                        {
                            "pair": f"{coin_y}/{coin_x}",
                            "bars": held,
                            "gross_ret": gross,
                            "reason": "stop" if hit_stop else ("time" if hit_time else "tp"),
                        }
                    )
                    side = 0
                    if hit_stop:
                        cooldown_until = t + cfg.cooldown_bars

            if side == 0 and t > cooldown_until and 0.25 <= beta_t <= 3.0:
                cand_side = 0
                if z_t >= cfg.entry_z:
                    cand_side = -1
                elif z_t <= -cfg.entry_z:
                    cand_side = 1

                if cand_side != 0:
                    ok = True
                    if cfg.require_turning and np.isfinite(z_prev):
                        if cand_side == -1 and not (z_t < z_prev):
                            ok = False
                        elif cand_side == 1 and not (z_t > z_prev):
                            ok = False
                    if ok and cfg.use_clv_exhaustion:
                        # Short spread requires relative buying exhaustion not accelerating up
                        if cand_side == -1 and clv_diff[t] > 0.65:
                            ok = False
                        elif cand_side == 1 and clv_diff[t] < -0.65:
                            ok = False
                    if ok and cfg.use_funding_guard:
                        denom_b = 1.0 + beta_t
                        wy_unit = cand_side / denom_b
                        wx_unit = -cand_side * beta_t / denom_b
                        net_fund_8h = -(wy_unit * fund_y[t] + wx_unit * fund_x[t])
                        if net_fund_8h < -0.00015:
                            ok = False
                    if ok:
                        side = cand_side
                        entry_bar = t
                        denom_b = 1.0 + beta_t
                        entry_wy = side * cfg.pair_gross_cap / denom_b
                        entry_wx = -side * cfg.pair_gross_cap * beta_t / denom_b
                        entry_py = float(ohlcv_map[coin_y]["close"].iloc[t])
                        entry_px = float(ohlcv_map[coin_x]["close"].iloc[t])

            if side != 0:
                wy_arr[t] = entry_wy
                wx_arr[t] = entry_wx

        weights[coin_y] = weights[coin_y] + wy_arr
        weights[coin_x] = weights[coin_x] + wx_arr

    return weights, pair_trades


# ---------------------------------------------------------------------------
# Route B: Strictly Causal Stationary Features + Triple-Barrier + Purged WFO
# ---------------------------------------------------------------------------

FEATURE_NAMES = (
    "kalman_vel_z",
    "kalman_accel_z",
    "kalman_resid_z",
    "log_vol_ratio",
    "bar_flow_z",
    "atr_pct_rank",
    "ret_4_z",
    "ret_24_z",
    "dir_funding_z",
    "dir_btc_vel_z",
    "dir_btc_ret3",
    "dir_rel_btc_12",
)


def _rolling_pct_rank(arr: np.ndarray, window: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, 0.5, dtype=float)
    for t in range(window - 1, n):
        win = arr[t - window + 1 : t + 1]
        cur = arr[t]
        if np.isfinite(cur):
            out[t] = float(np.mean(win <= cur))
    return out


def _causal_atr_pct(df: pd.DataFrame, atr_win: int) -> np.ndarray:
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    prev_c = np.roll(close, 1)
    prev_c[0] = close[0]
    tr = np.maximum(
        high - low,
        np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)),
    )
    atr = pd.Series(tr, index=df.index).ewm(alpha=1.0 / atr_win, min_periods=atr_win).mean()
    return (atr.to_numpy(dtype=float) / np.maximum(close, 1e-12))


def compute_causal_coin_state(
    ohlcv_map: dict[str, pd.DataFrame],
    rule: RouteBRuleConfig,
    funding_aligned: dict[str, pd.Series] | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute strictly causal features, ATR%, and primary candidates per coin."""
    btc_df = ohlcv_map["BTC"]
    btc_logp = np.log(np.maximum(btc_df["close"].to_numpy(dtype=float), 1e-12))
    _, btc_vel = kalman_filter(btc_logp, q=1e-4, r=1e-3)
    btc_vel_s = pd.Series(btc_vel, index=btc_df.index)
    btc_vel_z = (
        (btc_vel_s - btc_vel_s.rolling(96, min_periods=24).mean())
        / btc_vel_s.rolling(96, min_periods=24).std(ddof=1).clip(lower=1e-6)
    ).fillna(0.0).to_numpy(dtype=float)
    btc_ret3 = pd.Series(btc_logp, index=btc_df.index).diff(3).fillna(0.0).to_numpy(dtype=float)
    btc_ret12 = pd.Series(btc_logp, index=btc_df.index).diff(12).fillna(0.0).to_numpy(dtype=float)

    states: dict[str, dict[str, np.ndarray]] = {}
    for coin in COINS_3:
        df = ohlcv_map[coin]
        close = df["close"].to_numpy(dtype=float)
        high = df["high"].to_numpy(dtype=float)
        low = df["low"].to_numpy(dtype=float)
        vol = df["volume"].to_numpy(dtype=float)
        logp = np.log(np.maximum(close, 1e-12))

        level, vel = kalman_filter(logp, q=1e-4, r=1e-3)
        vel_s = pd.Series(vel, index=df.index)
        vel_z = (
            (vel_s - vel_s.rolling(96, min_periods=24).mean())
            / vel_s.rolling(96, min_periods=24).std(ddof=1).clip(lower=1e-6)
        ).fillna(0.0).to_numpy(dtype=float)

        accel_s = vel_s.diff(3)
        accel_z = (
            (accel_s - accel_s.rolling(96, min_periods=24).mean())
            / accel_s.rolling(96, min_periods=24).std(ddof=1).clip(lower=1e-6)
        ).fillna(0.0).to_numpy(dtype=float)

        resid_s = pd.Series(logp - level, index=df.index)
        resid_z = (
            (resid_s - resid_s.rolling(72, min_periods=24).mean())
            / resid_s.rolling(72, min_periods=24).std(ddof=1).clip(lower=1e-6)
        ).fillna(0.0).to_numpy(dtype=float)

        vol_s = pd.Series(vol, index=df.index)
        vol_ma = vol_s.rolling(rule.vol_win, min_periods=12).mean().clip(lower=1e-9)
        vol_ratio = (vol_s / vol_ma).fillna(1.0).to_numpy(dtype=float)
        log_vol_ratio = np.log1p(np.clip(vol_ratio, 0.0, 20.0))

        clv = _bar_clv(df)
        flow_s = pd.Series(clv * vol_ratio, index=df.index)
        bar_flow_z = (
            (flow_s - flow_s.rolling(48, min_periods=12).mean())
            / flow_s.rolling(48, min_periods=12).std(ddof=1).clip(lower=1e-6)
        ).fillna(0.0).to_numpy(dtype=float)

        atr_pct = _causal_atr_pct(df, rule.atr_win)
        atr_pct_rank = _rolling_pct_rank(atr_pct, 168)

        logp_s = pd.Series(logp, index=df.index)
        r4 = logp_s.diff(4)
        ret_4_z = (
            (r4 - r4.rolling(96, min_periods=24).mean())
            / r4.rolling(96, min_periods=24).std(ddof=1).clip(lower=1e-6)
        ).fillna(0.0).to_numpy(dtype=float)
        r24 = logp_s.diff(24)
        ret_24_z = (
            (r24 - r24.rolling(168, min_periods=36).mean())
            / r24.rolling(168, min_periods=36).std(ddof=1).clip(lower=1e-6)
        ).fillna(0.0).to_numpy(dtype=float)

        if funding_aligned and coin in funding_aligned:
            f_s = funding_aligned[coin]
        else:
            f_s = pd.Series(0.0001, index=df.index)
        funding_z = (
            (f_s - f_s.rolling(240, min_periods=48).mean())
            / f_s.rolling(240, min_periods=48).std(ddof=1).clip(lower=1e-6)
        ).fillna(0.0).to_numpy(dtype=float)

        rel_btc_12 = logp_s.diff(12).fillna(0.0).to_numpy(dtype=float) - btc_ret12

        # Primary candidate directions (strictly causal)
        n = len(df)
        cand_dir = np.zeros(n, dtype=int)
        prev_hi = pd.Series(high, index=df.index).shift(1).rolling(rule.break_win).max()
        prev_lo = pd.Series(low, index=df.index).shift(1).rolling(rule.break_win).min()
        prev_hi_arr = prev_hi.to_numpy(dtype=float)
        prev_lo_arr = prev_lo.to_numpy(dtype=float)

        warmup = max(200, rule.break_win + 10)
        for t in range(warmup, n):
            if not np.isfinite(atr_pct[t]) or atr_pct[t] <= 0.0:
                continue
            if rule.kind == "breakout":
                if vel_z[t] > 0.8 and close[t] > prev_hi_arr[t] and vol_ratio[t] > 1.15:
                    cand_dir[t] = 1
                elif vel_z[t] < -0.8 and close[t] < prev_lo_arr[t] and vol_ratio[t] > 1.15:
                    cand_dir[t] = -1
            else:  # pullback
                if vel_z[t] > 0.55 and ret_24_z[t] > 0.4 and resid_z[t] < -0.5:
                    cand_dir[t] = 1
                elif vel_z[t] < -0.55 and ret_24_z[t] < -0.4 and resid_z[t] > 0.5:
                    cand_dir[t] = -1

        # Directional feature matrix so sign aligns with candidate trade direction
        sign = np.where(cand_dir == 0, 1.0, cand_dir.astype(float))
        feats = np.column_stack(
            [
                sign * vel_z,
                sign * accel_z,
                sign * resid_z,
                log_vol_ratio,
                sign * bar_flow_z,
                atr_pct_rank,
                sign * ret_4_z,
                sign * ret_24_z,
                sign * funding_z,
                sign * btc_vel_z,
                sign * btc_ret3 * 100.0,
                sign * rel_btc_12 * 100.0,
            ]
        )
        states[coin] = {
            "close": close,
            "high": high,
            "low": low,
            "atr_pct": atr_pct,
            "cand_dir": cand_dir,
            "feats": np.nan_to_num(feats, nan=0.0, posinf=5.0, neginf=-5.0),
        }
    return states


def build_triple_barrier_dataset(
    states: dict[str, dict[str, np.ndarray]],
    rule: RouteBRuleConfig,
    min_tp_cost_floor: float = 0.0016,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate Triple-Barrier labeled events sorted strictly by decision bar `t`."""
    rows_x: list[np.ndarray] = []
    rows_y: list[int] = []
    rows_t: list[int] = []
    rows_end: list[int] = []
    rows_coin: list[str] = []
    rows_dir: list[int] = []
    rows_ret: list[float] = []

    for coin in COINS_3:
        st = states[coin]
        close = st["close"]
        high = st["high"]
        low = st["low"]
        atr_pct = st["atr_pct"]
        cand_dir = st["cand_dir"]
        feats = st["feats"]
        n = len(close)

        for t in range(n - 2):
            d = int(cand_dir[t])
            if d == 0:
                continue
            tp_pct = rule.tp_atr * float(atr_pct[t])
            sl_pct = rule.sl_atr * float(atr_pct[t])
            entry_p = float(close[t])
            if entry_p <= 0.0 or tp_pct <= 0.0 or sl_pct <= 0.0:
                continue

            tp_px = entry_p * (1.0 + d * tp_pct)
            sl_px = entry_p * (1.0 - d * sl_pct)
            end_limit = min(n - 1, t + rule.horizon_bars)

            label = 0
            end_bar = end_limit
            raw_ret = d * (close[end_limit] / entry_p - 1.0)

            for k in range(t + 1, end_limit + 1):
                if d == 1:
                    hit_sl = low[k] <= sl_px
                    hit_tp = high[k] >= tp_px
                else:
                    hit_sl = high[k] >= sl_px
                    hit_tp = low[k] <= tp_px

                # Conservative tie-break: if both barriers touched on same bar, SL hit first.
                if hit_sl:
                    label = 0
                    end_bar = k
                    raw_ret = -sl_pct
                    break
                if hit_tp:
                    label = 1 if tp_pct > min_tp_cost_floor else 0
                    end_bar = k
                    raw_ret = tp_pct
                    break

            rows_x.append(feats[t])
            rows_y.append(label)
            rows_t.append(t)
            rows_end.append(end_bar)
            rows_coin.append(coin)
            rows_dir.append(d)
            rows_ret.append(raw_ret)

    order = np.argsort(np.array(rows_t), kind="mergesort")
    return (
        np.array(rows_x, dtype=float)[order],
        np.array(rows_y, dtype=int)[order],
        np.array(rows_t, dtype=int)[order],
        np.array(rows_end, dtype=int)[order],
        np.array(rows_coin, dtype=object)[order],
        np.array(rows_dir, dtype=int)[order],
        np.array(rows_ret, dtype=float)[order],
    )


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-zc))


def fit_predict_logreg(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    l2_reg: float = 5.0,
) -> np.ndarray:
    d = x_tr.shape[1]
    y_f = y_tr.astype(float)

    def loss_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:-1]
        b = params[-1]
        logits = x_tr @ w + b
        probs = _sigmoid(logits)
        eps = 1e-12
        n_tr = float(len(y_f))
        nll = -np.mean(y_f * np.log(probs + eps) + (1.0 - y_f) * np.log(1.0 - probs + eps))
        reg = 0.5 * (l2_reg / n_tr) * float(np.sum(w * w))
        diff = (probs - y_f) / n_tr
        gw = x_tr.T @ diff + (l2_reg / n_tr) * w
        gb = float(np.sum(diff))
        return float(nll + reg), np.append(gw, gb)

    res = minimize(loss_grad, np.zeros(d + 1), jac=True, method="L-BFGS-B")
    w_fit, b_fit = res.x[:-1], res.x[-1]
    return _sigmoid(x_te @ w_fit + b_fit)


class _TreeNode:
    __slots__ = ("feat", "thresh", "left", "right", "val")

    def __init__(
        self,
        feat: int = -1,
        thresh: float = 0.0,
        left: _TreeNode | None = None,
        right: _TreeNode | None = None,
        val: float = 0.0,
    ) -> None:
        self.feat = feat
        self.thresh = thresh
        self.left = left
        self.right = right
        self.val = val


class ShallowGBDT:
    """Zero-dependency regularized shallow GBDT classifier with Newton leaf steps."""

    def __init__(
        self,
        n_estimators: int = 40,
        max_depth: int = 3,
        lr: float = 0.05,
        l2_reg: float = 5.0,
        min_samples_leaf: int = 20,
        max_bins: int = 20,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.lr = lr
        self.l2_reg = l2_reg
        self.min_samples_leaf = min_samples_leaf
        self.max_bins = max_bins
        self.base_logit = 0.0
        self.trees: list[_TreeNode] = []
        self.platt_a = 1.0
        self.platt_b = 0.0

    def _fit_tree(
        self,
        x: np.ndarray,
        g: np.ndarray,
        h: np.ndarray,
        thresholds: list[np.ndarray],
        depth: int,
    ) -> _TreeNode:
        n = len(g)
        sum_g = float(np.sum(g))
        sum_h = float(np.sum(h))
        leaf_val = -sum_g / (sum_h + self.l2_reg)

        if depth >= self.max_depth or n < 2 * self.min_samples_leaf:
            return _TreeNode(val=leaf_val)

        parent_score = (sum_g * sum_g) / (sum_h + self.l2_reg)
        best_gain = 1e-6
        best_feat = -1
        best_thresh = 0.0
        best_left_mask: np.ndarray | None = None

        for j, th_list in enumerate(thresholds):
            col = x[:, j]
            for th in th_list:
                left_mask = col <= th
                nl = int(np.count_nonzero(left_mask))
                nr = n - nl
                if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
                    continue
                gl = float(np.sum(g[left_mask]))
                hl = float(np.sum(h[left_mask]))
                gr = sum_g - gl
                hr = sum_h - hl
                gain = (
                    (gl * gl) / (hl + self.l2_reg)
                    + (gr * gr) / (hr + self.l2_reg)
                    - parent_score
                )
                if gain > best_gain:
                    best_gain = gain
                    best_feat = j
                    best_thresh = float(th)
                    best_left_mask = left_mask

        if best_feat < 0 or best_left_mask is None:
            return _TreeNode(val=leaf_val)

        right_mask = ~best_left_mask
        return _TreeNode(
            feat=best_feat,
            thresh=best_thresh,
            left=self._fit_tree(
                x[best_left_mask], g[best_left_mask], h[best_left_mask], thresholds, depth + 1
            ),
            right=self._fit_tree(
                x[right_mask], g[right_mask], h[right_mask], thresholds, depth + 1
            ),
        )

    @staticmethod
    def _pred_tree(node: _TreeNode, x: np.ndarray) -> np.ndarray:
        if node.feat < 0 or node.left is None or node.right is None:
            return np.full(len(x), node.val, dtype=float)
        mask = x[:, node.feat] <= node.thresh
        out = np.empty(len(x), dtype=float)
        if np.any(mask):
            out[mask] = ShallowGBDT._pred_tree(node.left, x[mask])
        if np.any(~mask):
            out[~mask] = ShallowGBDT._pred_tree(node.right, x[~mask])
        return out

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        # Use final 20% of training samples purely for causal Platt scaling
        n = len(y)
        cal_split = max(30, int(n * 0.8)) if n >= 80 else n
        x_core, y_core = x[:cal_split], y[:cal_split].astype(float)
        p_pos = float(np.clip(np.mean(y_core), 0.05, 0.95))
        self.base_logit = math.log(p_pos / (1.0 - p_pos))
        self.trees = []

        qs = np.linspace(0.05, 0.95, self.max_bins)
        thresholds = [np.unique(np.quantile(x_core[:, j], qs)) for j in range(x_core.shape[1])]

        raw = np.full(len(y_core), self.base_logit, dtype=float)
        for _ in range(self.n_estimators):
            p = _sigmoid(raw)
            g = p - y_core
            h = np.maximum(p * (1.0 - p), 1e-4)
            tree = self._fit_tree(x_core, g, h, thresholds, 0)
            self.trees.append(tree)
            raw += self.lr * self._pred_tree(tree, x_core)

        self.platt_a = 1.0
        self.platt_b = 0.0
        if cal_split < n - 15 and len(np.unique(y[cal_split:])) > 1:
            cal_raw = self._raw_margin(x[cal_split:])
            y_cal = y[cal_split:].astype(float)

            def platt_loss(params: np.ndarray) -> float:
                a, b = params
                pr = _sigmoid(a * cal_raw + b)
                eps = 1e-12
                nll = -np.mean(y_cal * np.log(pr + eps) + (1.0 - y_cal) * np.log(1.0 - pr + eps))
                reg = 0.05 * ((a - 1.0) ** 2 + b * b)
                return float(nll + reg)

            res = minimize(platt_loss, np.array([1.0, 0.0]), method="BFGS")
            self.platt_a = float(np.clip(res.x[0], 0.2, 3.0))
            self.platt_b = float(np.clip(res.x[1], -2.0, 2.0))

    def _raw_margin(self, x: np.ndarray) -> np.ndarray:
        raw = np.full(len(x), self.base_logit, dtype=float)
        for tree in self.trees:
            raw += self.lr * self._pred_tree(tree, x)
        return raw

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return _sigmoid(self.platt_a * self._raw_margin(x) + self.platt_b)


def compute_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(np.count_nonzero(pos))
    n_neg = int(np.count_nonzero(neg))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = pd.Series(y_prob).rank(method="average").to_numpy(dtype=float)
    auc = (np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def build_oos_weights_and_stops(
    ohlcv_map: dict[str, pd.DataFrame],
    states: dict[str, dict[str, np.ndarray]],
    rule: RouteBRuleConfig,
    ev_t: np.ndarray,
    ev_coin: np.ndarray,
    ev_dir: np.ndarray,
    ev_prob: np.ndarray,
    ev_fold: np.ndarray,
    oos_start_bar: int,
    p_thresh: float,
    prob_scale: bool,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, object]]:
    """Convert OOS ML-filtered events into causal non-overlapping weights & intrabar SL levels."""
    ref_idx = ohlcv_map[COINS_3[0]].index
    n = len(ref_idx)

    # Index accepted events by (coin, bar_t)
    accepted: dict[tuple[str, int], tuple[int, float, int]] = {}
    for t_val, c_val, d_val, p_val, f_val in zip(
        ev_t, ev_coin, ev_dir, ev_prob, ev_fold, strict=True
    ):
        if p_val >= p_thresh:
            accepted[(str(c_val), int(t_val))] = (int(d_val), float(p_val), int(f_val))

    w_df = pd.DataFrame(0.0, index=ref_idx[oos_start_bar:], columns=COINS_3, dtype=float)
    stop_dfs: dict[str, pd.DataFrame] = {
        c: pd.DataFrame(np.nan, index=ref_idx[oos_start_bar:], columns=["long", "short"])
        for c in COINS_3
    }

    trade_stats: list[tuple[int, float]] = []  # (fold_id, approx_gross_ret)

    for coin in COINS_3:
        st = states[coin]
        close = st["close"]
        high = st["high"]
        low = st["low"]
        atr_pct = st["atr_pct"]

        active_dir = 0
        active_w = 0.0
        entry_bar = -1
        entry_fold = -1
        entry_p = 0.0
        tp_px = 0.0
        sl_px = 0.0

        for t in range(oos_start_bar, n):
            oos_i = t - oos_start_bar

            # Check active position exit on bar t using entry-set causal TP/SL levels
            if active_dir != 0:
                # Active protective SL in force DURING bar t (determined at <= t-1)
                if active_dir == 1:
                    stop_dfs[coin].iloc[oos_i, 0] = sl_px
                    hit_sl = low[t] <= sl_px
                    hit_tp = high[t] >= tp_px
                else:
                    stop_dfs[coin].iloc[oos_i, 1] = sl_px
                    hit_sl = high[t] >= sl_px
                    hit_tp = low[t] <= tp_px

                hit_time = (t - entry_bar) >= rule.horizon_bars
                if hit_sl:
                    trade_stats.append((entry_fold, (sl_px / entry_p - 1.0) * active_dir))
                    active_dir = 0
                    active_w = 0.0
                elif hit_tp:
                    # Target hit intrabar; exit at bar close cleanly (zero future knowledge)
                    trade_stats.append((entry_fold, (close[t] / entry_p - 1.0) * active_dir))
                    active_dir = 0
                    active_w = 0.0
                elif hit_time:
                    trade_stats.append((entry_fold, (close[t] / entry_p - 1.0) * active_dir))
                    active_dir = 0
                    active_w = 0.0

            # Enter at bar t close if flat and ML filter passes
            if active_dir == 0 and (coin, t) in accepted and t < n - 1:
                d_val, p_val, f_val = accepted[(coin, t)]
                tp_pct = rule.tp_atr * float(atr_pct[t])
                sl_pct = rule.sl_atr * float(atr_pct[t])
                raw_scale = 0.75 + (p_val - p_thresh) / max(0.05, 1.0 - p_thresh) * 0.5
                scale = float(np.clip(raw_scale, 0.75, 1.25)) if prob_scale else 1.0
                active_dir = d_val
                active_w = d_val * rule.base_weight * scale
                entry_bar = t
                entry_fold = f_val
                entry_p = float(close[t])
                tp_px = entry_p * (1.0 + d_val * tp_pct)
                sl_px = entry_p * (1.0 - d_val * sl_pct)

            w_df.iloc[oos_i, w_df.columns.get_loc(coin)] = active_w

    # Cap total gross leverage across the 3 coins causally row-by-row
    gross = w_df.abs().sum(axis=1)
    excess = gross > rule.max_gross
    if excess.any():
        w_df.loc[excess] = w_df.loc[excess].div(gross.loc[excess], axis=0) * rule.max_gross

    # Compute trade summary
    wins = sum(1 for _, r in trade_stats if r > 0.0)
    pos_sum = sum(r for _, r in trade_stats if r > 0.0)
    neg_sum = abs(sum(r for _, r in trade_stats if r < 0.0))
    pf = pos_sum / neg_sum if neg_sum > 1e-12 else (9.99 if pos_sum > 0 else 0.0)

    info = {
        "n_trades": len(trade_stats),
        "win_rate": wins / len(trade_stats) if trade_stats else 0.0,
        "profit_factor": pf,
    }
    return w_df, stop_dfs, info


def evaluate_5fold_slices(
    ohlcv_sub: dict[str, pd.DataFrame],
    weights: pd.DataFrame,
    bt_cfg: FuturesBacktestConfig,
    funding_map: dict[str, pd.Series],
    constraints: dict[str, FuturesSymbolConstraints],
    stop_levels: dict[str, pd.DataFrame] | None = None,
    fold_bounds: list[tuple[pd.Timestamp, pd.Timestamp]] | None = None,
) -> tuple[int, list[float]]:
    if fold_bounds is None:
        idx = weights.index
        n = len(idx)
        step = n // 5
        fold_bounds = [
            (idx[f * step], idx[n - 1 if f == 4 else (f + 1) * step - 1]) for f in range(5)
        ]

    rets: list[float] = []
    for start_ts, end_ts in fold_bounds:
        w_slice = weights[(weights.index >= start_ts) & (weights.index <= end_ts)]
        if len(w_slice) < 10:
            rets.append(0.0)
            continue
        sub_slice = {
            c: df[(df.index >= start_ts) & (df.index <= end_ts)] for c, df in ohlcv_sub.items()
        }
        st_slice = (
            {
                c: sdf[(sdf.index >= start_ts) & (sdf.index <= end_ts)]
                for c, sdf in stop_levels.items()
            }
            if stop_levels
            else None
        )
        res = run_futures_portfolio_backtest(
            sub_slice,
            w_slice,
            bt_cfg,
            funding_map=funding_map,
            stop_levels=st_slice,
            constraints=constraints,
        )
        rets.append(res.metrics.total_return)
    return sum(1 for r in rets if r > 0.0), rets


def daily_corr(res_a: FuturesBacktestResult, bench_daily: pd.Series | None) -> float:
    if bench_daily is None or res_a.daily_returns.empty or bench_daily.empty:
        return float("nan")
    joined = pd.concat([res_a.daily_returns, bench_daily], axis=1, join="inner").dropna()
    if len(joined) < 10 or joined.iloc[:, 0].std() < 1e-12 or joined.iloc[:, 1].std() < 1e-12:
        return float("nan")
    return float(joined.iloc[:, 0].corr(joined.iloc[:, 1]))


def run_route_a_suite(
    tf: str,
    ohlcv_3: dict[str, pd.DataFrame],
    funding_raw: dict[str, pd.Series],
    constraints: dict[str, FuturesSymbolConstraints],
    v5_daily: pd.Series | None,
) -> None:
    bars_per_day = 24 if tf == "1h" else 96
    costs = make_cost_configs(bars_per_day)
    ref_idx = ohlcv_3[COINS_3[0]].index
    funding_aligned = align_causal_funding(funding_raw, COINS_3, ref_idx)

    if tf == "1h":
        cfgs = [
            RouteAConfig(
                "A1_Std_1h",
                z_window=72,
                entry_z=2.0,
                exit_z=0.4,
                stop_z=4.0,
                max_hold_bars=48,
                cooldown_bars=6,
            ),
            RouteAConfig(
                "A2_Turn_1h",
                z_window=72,
                entry_z=2.3,
                exit_z=0.25,
                stop_z=4.2,
                max_hold_bars=48,
                cooldown_bars=8,
                require_turning=True,
            ),
            RouteAConfig(
                "A3_FundFlow_1h",
                z_window=72,
                entry_z=2.2,
                exit_z=0.3,
                stop_z=4.2,
                max_hold_bars=48,
                cooldown_bars=8,
                require_turning=True,
                use_funding_guard=True,
                use_clv_exhaustion=True,
            ),
            RouteAConfig(
                "A4_Slow120_1h",
                z_window=120,
                entry_z=2.2,
                exit_z=0.3,
                stop_z=4.2,
                max_hold_bars=72,
                cooldown_bars=8,
                require_turning=True,
                use_funding_guard=True,
            ),
        ]
    else:
        cfgs = [
            RouteAConfig(
                "A1_Std_15m",
                z_window=144,
                entry_z=2.0,
                exit_z=0.4,
                stop_z=4.0,
                max_hold_bars=96,
                cooldown_bars=12,
            ),
            RouteAConfig(
                "A2_Turn_15m",
                z_window=144,
                entry_z=2.4,
                exit_z=0.25,
                stop_z=4.2,
                max_hold_bars=96,
                cooldown_bars=16,
                require_turning=True,
            ),
            RouteAConfig(
                "A3_FundFlow_15m",
                z_window=144,
                entry_z=2.2,
                exit_z=0.3,
                stop_z=4.2,
                max_hold_bars=96,
                cooldown_bars=16,
                require_turning=True,
                use_funding_guard=True,
                use_clv_exhaustion=True,
            ),
            RouteAConfig(
                "A4_Slow288_15m",
                z_window=288,
                entry_z=2.2,
                exit_z=0.3,
                stop_z=4.2,
                max_hold_bars=144,
                cooldown_bars=16,
                require_turning=True,
                use_funding_guard=True,
            ),
        ]

    # Causality + extension invariance audit on small prefix slice (safe & fast)
    audit_map = {c: df.iloc[:1500].copy() for c, df in ohlcv_3.items()}
    assert verify_zero_lookahead(lambda d: generate_route_a_weights(d, cfgs[2])[0], audit_map)
    assert verify_extension_invariance(lambda d: generate_route_a_weights(d, cfgs[2])[0], audit_map)
    print(f"[PASS] Route A ({tf}) zero-lookahead + extension-invariance verified")

    # Match OOS evaluation window (~last 75% of bars) for fair head-to-head comparison with Route B
    oos_start = int(len(ref_idx) * 0.25)
    oos_ts = ref_idx[oos_start]
    sub_oos = {c: df[df.index >= oos_ts] for c, df in ohlcv_3.items()}

    print(
        f"\n=== Route A: Kalman Dynamic Pairs Stat-Arb ({tf}, "
        f"OOS = {ref_idx[oos_start]} -> {ref_idx[-1]}) ==="
    )
    print(
        f"{'Variant':<16} | {'Cost':<5} | {'TotRet':>8} | {'Sharpe':>6} | {'MaxDD':>6} | "
        f"{'Calmar':>6} | {'Trades':>6} | {'WinR':>6} | {'CostDr':>6} | "
        f"{'Fund':>7} | {'5Fold':>5} | {'CorrV5':>6}"
    )
    print("-" * 116)

    best_cfg = cfgs[2]
    for cfg in cfgs:
        w_full, p_trades = generate_route_a_weights(ohlcv_3, cfg, funding_aligned=funding_aligned)
        w_oos = w_full[w_full.index >= oos_ts]
        win_r = (
            sum(1 for t in p_trades if float(t["gross_ret"]) > 0.0) / len(p_trades)
            if p_trades
            else 0.0
        )
        for tier_name, bt_cfg in costs.items():
            res = run_futures_portfolio_backtest(
                sub_oos, w_oos, bt_cfg, funding_map=funding_raw, constraints=constraints
            )
            pos_f, fold_r = evaluate_5fold_slices(sub_oos, w_oos, bt_cfg, funding_raw, constraints)
            corr = daily_corr(res, v5_daily)
            m = res.metrics
            corr_s = f"{corr:+.2f}" if math.isfinite(corr) else "  N/A"
            print(
                f"{cfg.name:<16} | {tier_name:<5} | {m.total_return:>+7.2%} | "
                f"{m.sharpe_ratio:>6.2f} | {m.max_drawdown:>5.2%} | {m.calmar_ratio:>6.2f} | "
                f"{len(p_trades):>6d} | {win_r:>5.1%} | {m.total_cost_drag:>5.2%} | "
                f"{m.total_funding_pnl:>+6.2%} | {pos_f}/5   | {corr_s}"
            )
        if cfg.name.startswith("A3"):
            best_cfg = cfg

    # Per-pair attribution for A3 under Maker & Taker
    print(f"\n--- Route A ({tf}) Pair Breakdown ({best_cfg.name}) ---")
    for pair in PAIRS:
        w_pair, pt = generate_route_a_weights(
            ohlcv_3, best_cfg, funding_aligned=funding_aligned, pairs=(pair,)
        )
        w_p_oos = w_pair[w_pair.index >= oos_ts]
        wr = sum(1 for t in pt if float(t["gross_ret"]) > 0.0) / len(pt) if pt else 0.0
        res_t = run_futures_portfolio_backtest(
            sub_oos, w_p_oos, costs["Taker"], funding_map=funding_raw, constraints=constraints
        )
        res_m = run_futures_portfolio_backtest(
            sub_oos, w_p_oos, costs["Maker"], funding_map=funding_raw, constraints=constraints
        )
        mt, mm = res_t.metrics, res_m.metrics
        print(
            f"  {pair[0]}/{pair[1]}: trades={len(pt):3d}, rawWin={wr:5.1%} | "
            f"Taker Ret={mt.total_return:+6.2%} (Sharpe {mt.sharpe_ratio:+.2f}, "
            f"DD {mt.max_drawdown:5.2%}) | "
            f"Maker Ret={mm.total_return:+6.2%} (Sharpe {mm.sharpe_ratio:+.2f}, "
            f"DD {mm.max_drawdown:5.2%})"
        )


def run_route_b_suite(
    tf: str,
    ohlcv_3: dict[str, pd.DataFrame],
    funding_raw: dict[str, pd.Series],
    constraints: dict[str, FuturesSymbolConstraints],
    v5_daily: pd.Series | None,
) -> None:
    bars_per_day = 24 if tf == "1h" else 96
    costs = make_cost_configs(bars_per_day)
    ref_idx = ohlcv_3[COINS_3[0]].index
    n = len(ref_idx)
    funding_aligned = align_causal_funding(funding_raw, COINS_3, ref_idx)

    if tf == "1h":
        rules = [
            RouteBRuleConfig(
                "B1_Break_1h",
                "breakout",
                break_win=12,
                vol_win=24,
                atr_win=24,
                tp_atr=2.5,
                sl_atr=1.5,
                horizon_bars=24,
            ),
            RouteBRuleConfig(
                "B2_Pull_1h",
                "pullback",
                break_win=12,
                vol_win=24,
                atr_win=24,
                tp_atr=2.5,
                sl_atr=1.5,
                horizon_bars=24,
            ),
        ]
    else:
        rules = [
            RouteBRuleConfig(
                "B1_Break_15m",
                "breakout",
                break_win=24,
                vol_win=48,
                atr_win=48,
                tp_atr=2.5,
                sl_atr=1.5,
                horizon_bars=24,
            ),
            RouteBRuleConfig(
                "B2_Pull_15m",
                "pullback",
                break_win=24,
                vol_win=48,
                atr_win=48,
                tp_atr=2.5,
                sl_atr=1.5,
                horizon_bars=24,
            ),
        ]

    # Zero-lookahead audit on Route B causal feature + candidate generator
    def _rb_signal_proxy(d: dict[str, pd.DataFrame]) -> pd.DataFrame:
        st = compute_causal_coin_state(d, rules[0], funding_aligned=None)
        idx_d = d[COINS_3[0]].index
        out = pd.DataFrame(0.0, index=idx_d, columns=COINS_3, dtype=float)
        for c in COINS_3:
            out[c] = st[c]["feats"][:, 0] + st[c]["cand_dir"].astype(float)
        return out

    audit_map = {c: df.iloc[:1500].copy() for c, df in ohlcv_3.items()}
    assert verify_zero_lookahead(_rb_signal_proxy, audit_map)
    print(f"[PASS] Route B ({tf}) causal features + candidate rule zero-lookahead verified")

    oos_start = int(n * 0.25)
    fold_len = (n - oos_start) // 5
    fold_ranges = [
        (oos_start + f * fold_len, n if f == 4 else oos_start + (f + 1) * fold_len)
        for f in range(5)
    ]
    fold_bounds = [(ref_idx[s], ref_idx[e - 1]) for s, e in fold_ranges]
    oos_ts = ref_idx[oos_start]
    sub_oos = {c: df[df.index >= oos_ts] for c, df in ohlcv_3.items()}
    oos_days = (ref_idx[-1] - oos_ts).total_seconds() / 86400.0

    for rule in rules:
        states = compute_causal_coin_state(ohlcv_3, rule, funding_aligned=funding_aligned)
        x_all, y_all, t_all, end_all, coin_all, dir_all, _ = build_triple_barrier_dataset(
            states, rule
        )
        embargo = rule.horizon_bars

        oos_mask = t_all >= oos_start
        ev_t = t_all[oos_mask]
        ev_y = y_all[oos_mask]
        ev_coin = coin_all[oos_mask]
        ev_dir = dir_all[oos_mask]
        ev_fold = np.empty(len(ev_t), dtype=int)
        prob_lr = np.full(len(ev_t), 0.5, dtype=float)
        prob_gbdt = np.full(len(ev_t), 0.5, dtype=float)

        for f, (f_start, f_end) in enumerate(fold_ranges):
            test_mask_full = (t_all >= f_start) & (t_all < f_end)
            test_mask_oos = (ev_t >= f_start) & (ev_t < f_end)
            ev_fold[test_mask_oos] = f

            # Strictly purged + embargoed training set: every label ends before test start - embargo
            train_mask = end_all < (f_start - embargo)
            assert not np.any(end_all[train_mask] >= f_start - embargo)

            x_tr, y_tr = x_all[train_mask], y_all[train_mask]
            x_te = x_all[test_mask_full]
            if len(x_te) == 0:
                continue
            if len(x_tr) < 40 or len(np.unique(y_tr)) < 2:
                prob_lr[test_mask_oos] = float(np.mean(y_tr)) if len(y_tr) else 0.5
                prob_gbdt[test_mask_oos] = prob_lr[test_mask_oos]
                continue

            mu = np.mean(x_tr, axis=0)
            sd = np.maximum(np.std(x_tr, axis=0), 1e-6)
            x_tr_s = np.clip((x_tr - mu) / sd, -5.0, 5.0)
            x_te_s = np.clip((x_te - mu) / sd, -5.0, 5.0)

            prob_lr[test_mask_oos] = fit_predict_logreg(x_tr_s, y_tr, x_te_s, l2_reg=8.0)
            gbdt = ShallowGBDT(
                n_estimators=35, max_depth=3, lr=0.05, l2_reg=6.0, min_samples_leaf=18
            )
            gbdt.fit(x_tr_s, y_tr)
            prob_gbdt[test_mask_oos] = gbdt.predict_proba(x_te_s)

        auc_lr = compute_auc(ev_y, prob_lr)
        auc_gb = compute_auc(ev_y, prob_gbdt)
        brier_lr = float(np.mean((prob_lr - ev_y) ** 2))
        brier_gb = float(np.mean((prob_gbdt - ev_y) ** 2))
        base_rate = float(np.mean(ev_y)) if len(ev_y) else 0.0

        print(
            f"\n=== Route B ({tf}) {rule.name} | OOS Events={len(ev_t)} | "
            f"TB BaseWin={base_rate:.1%} | LogReg AUC={auc_lr:.3f} (Brier={brier_lr:.3f}) | "
            f"GBDT AUC={auc_gb:.3f} (Brier={brier_gb:.3f}) ==="
        )
        print(
            f"{'Filter':<17} | {'Cost':<5} | {'Trades':>6} | {'Tr/C/D':>6} | "
            f"{'WinR':>5} | {'PF':>5} | {'TotRet':>8} | {'Sharpe':>6} | "
            f"{'MaxDD':>6} | {'Calmar':>6} | {'CostDr':>6} | {'5Fold':>5} | {'CorrV5':>6}"
        )
        print("-" * 124)

        configs = [
            ("Raw (No ML)", np.ones(len(ev_t)), 0.0, False),
            ("LogReg P>=0.50", prob_lr, 0.50, True),
            ("LogReg P>=0.55", prob_lr, 0.55, True),
            ("LogReg P>=0.60", prob_lr, 0.60, True),
            ("GBDT P>=0.50", prob_gbdt, 0.50, True),
            ("GBDT P>=0.55", prob_gbdt, 0.55, True),
            ("GBDT P>=0.60", prob_gbdt, 0.60, True),
        ]

        for label, probs, thr, pscale in configs:
            w_oos, stop_oos, tinfo = build_oos_weights_and_stops(
                ohlcv_3, states, rule, ev_t, ev_coin, ev_dir, probs, ev_fold, oos_start, thr, pscale
            )
            tr_per_coin_day = float(tinfo["n_trades"]) / (3.0 * max(1.0, oos_days))
            for tier_name in ("Taker", "Maker"):
                if tier_name == "Maker" and label not in (
                    "Raw (No ML)",
                    "LogReg P>=0.55",
                    "GBDT P>=0.55",
                ):
                    continue
                bt_cfg = costs[tier_name]
                res = run_futures_portfolio_backtest(
                    sub_oos,
                    w_oos,
                    bt_cfg,
                    funding_map=funding_raw,
                    stop_levels=stop_oos,
                    constraints=constraints,
                )
                pos_f, _ = evaluate_5fold_slices(
                    sub_oos,
                    w_oos,
                    bt_cfg,
                    funding_raw,
                    constraints,
                    stop_levels=stop_oos,
                    fold_bounds=fold_bounds,
                )
                corr = daily_corr(res, v5_daily)
                corr_s = f"{corr:+.2f}" if math.isfinite(corr) else "  N/A"
                m = res.metrics
                print(
                    f"{label:<17} | {tier_name:<5} | {tinfo['n_trades']:>6d} | "
                    f"{tr_per_coin_day:>6.2f} | {tinfo['win_rate']:>4.1%} | "
                    f"{tinfo['profit_factor']:>5.2f} | {m.total_return:>+7.2%} | "
                    f"{m.sharpe_ratio:>6.2f} | {m.max_drawdown:>5.2%} | {m.calmar_ratio:>6.2f} | "
                    f"{m.total_cost_drag:>5.2%} | {pos_f}/5   | {corr_s}"
                )


def main() -> None:
    u3_1h = load_universe(COINS_3, "1h")
    u3_15m = load_universe(COINS_3, "15m")
    u18_1h = load_universe(COINS_18, "1h")
    funding_raw, constraints = load_funding_and_constraints(COINS_18)

    # FuturesPro V5 benchmark daily returns (18-coin 1h) for correlation check
    v5_daily: pd.Series | None = None
    if len(u18_1h) >= 15:
        w_v5 = generate_futures_pro_weights(u18_1h, FuturesProConfig())
        bt_v5 = make_cost_configs(24)["Taker"]
        res_v5 = run_futures_portfolio_backtest(
            u18_1h, w_v5, bt_v5, funding_map=funding_raw, constraints=constraints
        )
        v5_daily = res_v5.daily_returns
        print(
            f"Benchmark FuturesPro V5 (18-coin 1h, Taker+Slip, 367d): "
            f"Ret={res_v5.metrics.total_return:+.2%}, Sharpe={res_v5.metrics.sharpe_ratio:.2f}, "
            f"MaxDD={res_v5.metrics.max_drawdown:.2%}, Calmar={res_v5.metrics.calmar_ratio:.2f}"
        )

    if u3_1h:
        run_route_a_suite("1h", u3_1h, funding_raw, constraints, v5_daily)
        run_route_b_suite("1h", u3_1h, funding_raw, constraints, v5_daily)

    if u3_15m:
        run_route_a_suite("15m", u3_15m, funding_raw, constraints, v5_daily)
        run_route_b_suite("15m", u3_15m, funding_raw, constraints, v5_daily)


if __name__ == "__main__":
    main()
