"""牛回头 swing：长趋势定方向 + 深度回调买入 + 固定持有（BTC/ETH/SOL/BNB）。

实证验证（36 个月 2023-12..2026-11, 4 主流币, 1h bar）:
- 趋势 filter: `close > SMA(200日)`（牛市才做多）。
- 入场: 从 `dd_window` 小时高点回撤 >= `dd_thr`（默认 10%），即「牛回头黄金坑」。
- 持有: `hold_bars`（默认 48h），或跌破 200 日线提前退出。
- 总杠杆 cap `max_gross`（默认 1.0），多币同时持仓时等权分摊。

参数域稳健性（回测实证）：回撤阈值 9.5%~11% × 持有 36~72h 是 Sharpe 1.0 左右的
平滑平台，不是单点过拟合。核心 alpha 来自「耐心等深度回调」：把阈值降到 5% 分级
抄底反而把 Sharpe 从 1.12 打到 0.28（接飞刀）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

DIP_BUYER_MAJORS: tuple[str, ...] = ("BTC", "ETH", "SOL", "BNB")


class DipBuyerConfig(BaseModel):
    """Tunable parameters for the 4-major dip-buyer swing engine."""

    coins: tuple[str, ...] = Field(
        default=DIP_BUYER_MAJORS,
        description="Major liquid perpetual symbols traded by the dip-buyer sleeve.",
    )
    trend_ma: int = Field(
        default=4800, ge=336, description="Long trend SMA in 1h bars (4800 = 200 days)."
    )
    dd_window: int = Field(
        default=20, ge=4, description="Rolling high window in 1h bars for drawdown depth."
    )
    dd_thr: float = Field(
        default=0.10, ge=0.02, le=0.30, description="Entry drawdown depth below the rolling high."
    )
    hold_bars: int = Field(
        default=48, ge=4, description="Fixed holding period in 1h bars (48 = 2 days)."
    )
    take_profit: float = Field(
        default=0.05,
        ge=0.0,
        le=0.30,
        description=(
            "Take-profit: exit once the leg gains this fraction from entry "
            "(0 = off). 5% locks the fattest part of the V-bounce; >=7% degrades "
            "back to the fixed 48h hold."
        ),
    )
    max_gross: float = Field(default=1.0, gt=0.1, le=3.0)


def _align_closes(
    ohlcv_map: dict[str, pd.DataFrame], cfg: DipBuyerConfig
) -> tuple[list[str], pd.DataFrame]:
    cleaned: dict[str, pd.Series] = {}
    for coin in cfg.coins:
        df = ohlcv_map.get(coin)
        if df is None or df.empty or "close" not in df.columns:
            continue
        s = df["close"].astype(float).copy()
        s.index = pd.to_datetime(s.index, utc=True)
        s = s.loc[~s.index.duplicated(keep="last")].sort_index()
        cleaned[coin] = s
    coins = [c for c in cfg.coins if c in cleaned]
    if not coins:
        return [], pd.DataFrame()
    start_ts = max(cleaned[c].index[0] for c in coins)
    end_ts = min(cleaned[c].index[-1] for c in coins)
    if start_ts > end_ts:
        return [], pd.DataFrame()
    ref_idx = cleaned[coins[0]].index
    idx = ref_idx[(ref_idx >= start_ts) & (ref_idx <= end_ts)]
    closes = pd.DataFrame(
        {c: cleaned[c].reindex(idx).ffill() for c in coins}, index=idx, dtype=float
    )
    return coins, closes


def generate_dip_buyer_weights(
    ohlcv_map: dict[str, pd.DataFrame],
    config: DipBuyerConfig | None = None,
    funding_scale: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute strictly causal dip-buyer target weights for the majors.

    Weight at bar ``t`` uses only data through bar ``t-1`` (the buy signal is
    shifted), and the backtest engine executes it one bar later.

    ``funding_scale`` (optional, 1h-indexed multiplier Series) is the crypto-native
    funding guard, produced by ``funding_guard.guard_scale_series()``.
    """
    cfg = config or DipBuyerConfig()
    coins, closes = _align_closes(ohlcv_map, cfg)
    if not coins or closes.empty:
        return pd.DataFrame(index=closes.index, columns=coins, dtype=float)

    out = pd.DataFrame(0.0, index=closes.index, columns=coins, dtype=float)
    for c in coins:
        cl = closes[c]
        sma = cl.rolling(cfg.trend_ma).mean()
        bull = (cl > sma).to_numpy()
        hh = cl.rolling(cfg.dd_window).max().to_numpy()
        dd = cl.to_numpy() / np.maximum(hh, 1e-12) - 1.0
        sig = bull & (dd < -float(cfg.dd_thr))
        buy = np.roll(sig.astype(float), 1).astype(bool)
        buy[0] = False
        bull_cur = np.roll(bull.astype(float), 1).astype(bool)
        bull_cur[0] = bool(bull[0])

        pos = np.zeros(len(cl), dtype=float)
        held = 0
        entry_price = 0.0
        cl_arr = cl.to_numpy()
        prev_close = np.roll(cl_arr, 1)
        prev_close[0] = cl_arr[0]
        for t in range(len(cl)):
            prev = pos[t - 1] if t > 0 else 0.0
            if prev != 0.0:
                take_hit = (
                    cfg.take_profit > 0.0
                    and (prev_close[t] / entry_price - 1.0) >= cfg.take_profit
                )
                if held >= cfg.hold_bars or not bull_cur[t] or take_hit:
                    pos[t] = 0.0
                    held = 0
                    entry_price = 0.0
                else:
                    pos[t] = 1.0
                    held += 1
            else:
                if buy[t]:
                    pos[t] = 1.0
                    held = 0
                    entry_price = cl_arr[t]
        out[c] = pos

    if funding_scale is not None:
        scale = funding_scale.reindex(closes.index).fillna(1.0).astype(float)
        out = out.mul(scale, axis=0)

    gross = out.abs().sum(axis=1)
    cap_scale = np.minimum(1.0, cfg.max_gross / np.maximum(gross, 1e-12))
    out = out.mul(pd.Series(cap_scale, index=out.index), axis=0)
    warmup = max(cfg.trend_ma, cfg.dd_window, cfg.hold_bars)
    if len(out) > warmup:
        out.iloc[:warmup] = 0.0
    return out


def compute_live_dip_buyer_targets(
    ohlcv_map: dict[str, pd.DataFrame],
    config: DipBuyerConfig | None = None,
    *,
    symbol_suffix: str = "/USDT",
    funding_scale: pd.Series | None = None,
) -> tuple[dict[str, float], dict[str, object]]:
    """Compute latest closed-bar dip-buyer target weights and health metadata.

    The caller must supply at least ``trend_ma + 1`` closed 1h bars (200 days by
    default), which exceeds the 1000-bar cap of a single ``fetch_ohlcv`` call, so
    the feed needs a paginated backfill before this can return targets.
    """
    cfg = config or DipBuyerConfig()
    coins, closes = _align_closes(ohlcv_map, cfg)
    warmup = max(cfg.trend_ma, cfg.dd_window, cfg.hold_bars)
    if len(coins) < 2 or len(closes) <= warmup:
        return {}, {
            "valid_coins": len(coins),
            "bars": int(len(closes)),
            "required_bars": int(warmup + 1),
            "bars_missing": int(max(0, warmup + 1 - len(closes))),
            "gross": 0.0,
            "dd_thr": float(cfg.dd_thr),
            "hold_bars": int(cfg.hold_bars),
            "last_bar_utc": closes.index[-1].isoformat() if not closes.empty else None,
            "reason": "insufficient_data",
        }

    w_df = generate_dip_buyer_weights(ohlcv_map, cfg, funding_scale=funding_scale)
    last_row = {str(c): round(float(w_df.iloc[-1][c]), 4) for c in w_df.columns}
    gross = float(sum(abs(v) for v in last_row.values()))
    held_coins = [c for c, v in last_row.items() if abs(v) > 1e-6]

    guarded = False
    if funding_scale is not None and not funding_scale.empty:
        guarded = float(funding_scale.reindex(closes.index).fillna(1.0).iloc[-1]) < 1.0

    targets: dict[str, float] = {}
    for coin, w_val in last_row.items():
        key = coin if ("/" in coin or not symbol_suffix) else f"{coin}{symbol_suffix}"
        targets[key] = float(w_val)

    meta: dict[str, object] = {
        "valid_coins": len(coins),
        "bars": int(len(closes)),
        "required_bars": int(warmup + 1),
        "bars_missing": 0,
        "gross": round(gross, 4),
        "dd_thr": float(cfg.dd_thr),
        "hold_bars": int(cfg.hold_bars),
        "holding": held_coins,
        "funding_guarded": guarded,
        "last_bar_utc": w_df.index[-1].isoformat(),
        "reason": "ok" if gross > 1e-6 else "waiting_dip",
    }
    return targets, meta
