"""3 年 BTC 资金面风控信号验证：复现规格书 4 场大跌 + 全样本外召回/误报。

Point-in-time 对齐：1h bar close 时刻（:00）用其前最新的 5m metrics 快照（:55），
merge_asof(direction='backward')，信号 shift(1) 作用于下一根 bar。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

VISION = Path("data/raw/binance_vision")


def load_btc_3yr() -> tuple[pd.Series, pd.DataFrame]:
    """Return (1h closes, 5m metrics) over 2023-12..2026-11."""
    closes = []
    for d in ("binance_vision_2024", "binance_vision_2025", "binance_vision"):
        df = pd.read_parquet(VISION.parent / d / "BTC_1h_merged.parquet")
        df.index = pd.to_datetime(df.index, utc=True)
        closes.append(df["close"].astype(float))
    close = pd.concat(closes).sort_index()
    close = close[~close.index.duplicated(keep="last")]

    old = pd.read_parquet(VISION / "BTC_metrics_5m_2023_2025.parquet")
    new = pd.read_parquet(VISION / "BTC_metrics_5m.parquet")
    metrics = pd.concat([old, new]).sort_index()
    metrics = metrics[~metrics.index.duplicated(keep="last")]
    return close, metrics


def align_metrics_to_1h(close: pd.Series, metrics: pd.DataFrame) -> pd.DataFrame:
    """Attach the latest 5m metrics snapshot available at each 1h bar close."""
    m = metrics.copy()
    m = m[m.index.min():close.index[-1] + pd.Timedelta(hours=1)]
    m_close = m.index + pd.Timedelta(minutes=5)
    m_aligned = m.reset_index(drop=True)
    m_aligned["_close_time"] = m_close

    bar_close = close.index + pd.Timedelta(hours=1)
    left = pd.DataFrame({"_bar_close": bar_close}, index=close.index)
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


def compute_signals(close: pd.Series, aligned: pd.DataFrame) -> pd.DataFrame:
    oi_c = aligned["sum_open_interest"].astype(float).replace(0.0, np.nan).ffill()
    top_pos = aligned["count_toptrader_long_short_ratio"].astype(float).replace(0.0, np.nan).ffill()
    glob_acc = aligned["count_long_short_ratio"].astype(float).replace(0.0, np.nan).ffill()

    oi_30d_pct = oi_c.rolling(720, min_periods=240).rank(pct=True)
    ret_72h = close / close.shift(72) - 1.0
    top_chg_72h = top_pos / top_pos.shift(72) - 1.0
    retail_chg_72h = glob_acc / glob_acc.shift(72) - 1.0
    oi_chg_24h = oi_c / oi_c.shift(24) - 1.0

    divergence = (oi_30d_pct >= 0.65) & (top_chg_72h <= -0.05) & (retail_chg_72h >= 0.20)
    retail_trap = (ret_72h <= 0.0) & (retail_chg_72h >= 0.35)
    warn = (divergence | retail_trap).shift(1).fillna(False)
    flush = (oi_chg_24h <= -0.10).shift(1).fillna(False)
    return pd.DataFrame(
        {
            "oi_30d_pct": oi_30d_pct,
            "ret_72h": ret_72h,
            "top_chg_72h": top_chg_72h,
            "retail_chg_72h": retail_chg_72h,
            "divergence": divergence,
            "retail_trap": retail_trap,
            "warn": warn,
            "flush": flush,
        },
        index=close.index,
    )


def main() -> None:
    close, metrics = load_btc_3yr()
    aligned = align_metrics_to_1h(close, metrics)
    sig = compute_signals(close, aligned)
    print(f"3 年数据: {close.index.min()} -> {close.index.max()}, {len(close)} 根 1h K线, "
          f"metrics 对齐覆盖 {int(aligned['sum_open_interest'].notna().sum())}/{len(aligned)}")

    # --- 复现规格书 4 场大跌 ---
    events = [
        ("2024-08-05", "日元套息崩盘"),
        ("2025-02-03", "关税初震"),
        ("2025-02-25", "趋势破位"),
        ("2025-10-10", "强平瀑布"),
    ]
    print("\n=== 复现规格书 4 场大跌（提前 120h 预警）===")
    warn_np = sig["warn"].to_numpy()
    idx = sig.index
    for d, name in events:
        t = idx.searchsorted(pd.Timestamp(d, tz="UTC"))
        if t >= len(idx):
            print(f"  {d} {name}: 数据缺失")
            continue
        lo = max(0, t - 120)
        warned = bool(warn_np[lo:t].any())
        pre_ret = close.iloc[t] / close.iloc[max(0, t - 120)] - 1 if t >= 120 else float("nan")
        print(f"  {d} {name}: 前120h {'✅预警' if warned else '❌漏报'}  前120h收益 {pre_ret*100:+.1f}%")

    # --- 全样本外验证：未来 120h 最大跌幅 >= 15% ---
    close_arr = close.to_numpy()
    n = len(close_arr)
    fwd_min = np.full(n, np.nan)
    for t in range(n):
        hi = min(n, t + 120)
        fwd_min[t] = close_arr[t + 1:hi].min() if hi > t + 1 else close_arr[t]
    fwd_dd = fwd_min / close_arr - 1
    crash = (fwd_dd < -0.15).astype(bool)
    base_rate = float(crash.mean())

    warn_arr = sig["warn"].astype(bool).to_numpy()
    n_warn = int(warn_arr.sum())
    warn_crash_rate = float(crash[warn_arr].mean()) if n_warn else 0.0
    lift = warn_crash_rate / base_rate if base_rate > 0 else float("nan")

    crash_idx = np.flatnonzero(crash)
    hit = sum(1 for t in crash_idx if warn_arr[max(0, t - 120):t].any())
    recall = hit / len(crash_idx) if len(crash_idx) else float("nan")

    # 误报：warn 触发后 120h 内涨 >5%
    rally = fwd_dd > 0.05
    false_rate = float((warn_arr & rally).sum() / n_warn) if n_warn else float("nan")

    print("\n=== 全样本外验证（未来120h最大跌幅>=15%）===")
    print(f"信号触发 {n_warn} 次 ({n_warn/n*100:.1f}%)")
    print(f"基准大跌率 {base_rate*100:.2f}%, 预警后大跌率 {warn_crash_rate*100:.2f}%, Lift {lift:.1f}x")
    print(f"大跌事件 {len(crash_idx)} 个, 召回 {hit} 个 = {recall*100:.0f}%")
    print(f"误报率（预警后涨>5%）: {false_rate*100:.1f}%")

    # 分年触发率和召回
    print("\n=== 分年 ===")
    for yr in (2024, 2025, 2026):
        m = sig.index.year == yr
        w_y = int(warn_arr[m].sum())
        c_y = int(crash[m].sum())
        h_y = sum(1 for t in np.flatnonzero(crash & m) if warn_arr[max(0, t - 120):t].any())
        print(f"  {yr}: 触发 {w_y} 次, 大跌 {c_y} 个, 召回 {h_y} 个")


if __name__ == "__main__":
    main()
