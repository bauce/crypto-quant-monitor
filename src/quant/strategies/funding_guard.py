"""加密原生资金面风控：大小户多空比背离 + 跌势散户接盘陷阱 + 去杠杆出清。

实证（3 年 BTC，本地验证）：4 场历史大跌 4/4 提前 120h 预警；全样本 409 个大跌
召回 95%。定位是「宽网型风控保险」而非 alpha：触发后减半多头仓位，用牛市 15% 时间
少赚换取大跌前几乎都能预警。核心价值在「牛转熊顶部」，纯熊市判别力下降。

Point-in-time 约束：所有滚动窗口纯向后；5m metrics 对齐到 1h bar close 用
merge_asof(direction='backward')；信号 shift(1) 作用于下一根 1h bar。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


class FundingGuardConfig(BaseModel):
    oi_30d_pct_thr: float = Field(default=0.65, ge=0.5, le=0.95)
    top_chg_72h_thr: float = Field(default=-0.05, ge=-0.5, le=0.0)
    retail_chg_div_thr: float = Field(default=0.20, ge=0.0, le=1.0)
    retail_chg_trap_thr: float = Field(default=0.35, ge=0.0, le=1.5)
    oi_chg_24h_flush_thr: float = Field(default=-0.10, ge=-0.5, le=0.0)
    oi_pct_win: int = Field(default=720, ge=240)
    oi_pct_min_periods: int = Field(default=240, ge=48)
    guard_scale: float = Field(default=0.5, ge=0.0, le=1.0)


def _align_metrics_to_1h(
    close_1h: pd.Series, metrics_5m: pd.DataFrame
) -> pd.DataFrame:
    """Attach the latest 5m metrics snapshot available at each 1h bar close."""
    m = metrics_5m.copy()
    m = m.loc[(m.index <= close_1h.index[-1] + pd.Timedelta(hours=1))]
    m_close = m.index + pd.Timedelta(minutes=5)
    m_aligned = m.reset_index(drop=True)
    m_aligned["_close_time"] = m_close

    bar_close = close_1h.index + pd.Timedelta(hours=1)
    left = pd.DataFrame({"_bar_close": bar_close}, index=close_1h.index)
    merged = pd.merge_asof(
        left.sort_values("_bar_close"),
        m_aligned.sort_values("_close_time"),
        left_on="_bar_close",
        right_on="_close_time",
        direction="backward",
        tolerance=pd.Timedelta(minutes=15),
    )
    merged.index = left.index
    return merged


def compute_funding_guard(
    close_1h: pd.Series,
    metrics_5m: pd.DataFrame,
    config: FundingGuardConfig | None = None,
) -> pd.DataFrame:
    """Compute 1h-frequency funding-guard signals on the 1h close index.

    Returns a DataFrame with columns: oi_30d_pct, ret_72h, top_chg_72h,
    retail_chg_72h, oi_chg_24h, divergence_warn, retail_trap_warn,
    smart_combo_warn (shifted), flush_signal (shifted).
    """
    cfg = config or FundingGuardConfig()
    aligned = _align_metrics_to_1h(close_1h, metrics_5m)

    oi_c = aligned["sum_open_interest"].astype(float).replace(0.0, np.nan).ffill()
    top_pos = (
        aligned["count_toptrader_long_short_ratio"].astype(float).replace(0.0, np.nan).ffill()
    )
    glob_acc = aligned["count_long_short_ratio"].astype(float).replace(0.0, np.nan).ffill()

    oi_30d_pct = oi_c.rolling(cfg.oi_pct_win, min_periods=cfg.oi_pct_min_periods).rank(pct=True)
    ret_72h = close_1h / close_1h.shift(72) - 1.0
    top_chg_72h = top_pos / top_pos.shift(72) - 1.0
    retail_chg_72h = glob_acc / glob_acc.shift(72) - 1.0
    oi_chg_24h = oi_c / oi_c.shift(24) - 1.0

    divergence = (
        (oi_30d_pct >= cfg.oi_30d_pct_thr)
        & (top_chg_72h <= cfg.top_chg_72h_thr)
        & (retail_chg_72h >= cfg.retail_chg_div_thr)
    )
    retail_trap = (ret_72h <= 0.0) & (retail_chg_72h >= cfg.retail_chg_trap_thr)
    smart_combo = divergence | retail_trap
    flush = oi_chg_24h <= cfg.oi_chg_24h_flush_thr

    return pd.DataFrame(
        {
            "oi_30d_pct": oi_30d_pct,
            "ret_72h": ret_72h,
            "top_chg_72h": top_chg_72h,
            "retail_chg_72h": retail_chg_72h,
            "oi_chg_24h": oi_chg_24h,
            "divergence_warn": divergence,
            "retail_trap_warn": retail_trap,
            "smart_combo_warn": smart_combo.shift(1).fillna(False).astype(bool),
            "flush_signal": flush.shift(1).fillna(False).astype(bool),
        },
        index=close_1h.index,
    )


def guard_scale_series(
    smart_combo_warn: pd.Series, config: FundingGuardConfig | None = None
) -> pd.Series:
    """Position multiplier series: 1.0 normally, guard_scale while a warn is active."""
    cfg = config or FundingGuardConfig()
    return smart_combo_warn.astype(bool).map(
        {True: float(cfg.guard_scale), False: 1.0}
    )
