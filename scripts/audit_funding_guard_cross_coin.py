"""验证资金面「顶部信号」跨币有效性（BTC/ETH/SOL/BNB, 3 年 2023-12..2026-11）。

复用 3 年 BTC 验证的 point-in-time 对齐与信号公式，泛化到任意主流币。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from quant.strategies.funding_guard import FundingGuardConfig, compute_funding_guard

RAW = Path("data/raw")
YEARS = ("binance_vision_2024", "binance_vision_2025", "binance_vision")
# BTC 的 4 场历史大跌（规格书），作为跨币验证的「事件锚点」。
CRASH_DATES = {
    "2024-08-05": "日元套息崩盘",
    "2025-02-03": "关税初震",
    "2025-02-25": "趋势破位",
    "2025-10-10": "强平瀑布",
}


def load_coin(coin: str) -> tuple[pd.Series, pd.DataFrame]:
    closes = []
    for d in YEARS:
        df = pd.read_parquet(RAW / d / f"{coin}_1h_merged.parquet")
        df.index = pd.to_datetime(df.index, utc=True)
        closes.append(df["close"].astype(float))
    close = pd.concat(closes).sort_index()
    close = close[~close.index.duplicated(keep="last")]

    old_p = RAW / "binance_vision" / f"{coin}_metrics_5m_2023_2025.parquet"
    new_p = RAW / "binance_vision" / f"{coin}_metrics_5m.parquet"
    parts = [pd.read_parquet(p) for p in (old_p, new_p) if p.exists()]
    metrics = pd.concat(parts).sort_index()
    metrics = metrics[~metrics.index.duplicated(keep="last")]
    return close, metrics


def validate(coin: str) -> dict:
    close, metrics = load_coin(coin)
    sig = compute_funding_guard(close, metrics, FundingGuardConfig())
    warn = sig["smart_combo_warn"].to_numpy()
    idx = sig.index

    close_arr = close.to_numpy()
    n = len(close_arr)
    fwd_min = np.full(n, np.nan)
    for t in range(n):
        hi = min(n, t + 120)
        fwd_min[t] = close_arr[t + 1:hi].min() if hi > t + 1 else close_arr[t]
    fwd_dd = fwd_min / close_arr - 1
    crash = (fwd_dd < -0.15).astype(bool)
    base_rate = float(crash.mean())
    n_warn = int(warn.sum())
    warn_crash = float(crash[warn].mean()) if n_warn else 0.0
    lift = warn_crash / base_rate if base_rate > 0 else float("nan")

    crash_idx = np.flatnonzero(crash)
    hit = sum(1 for t in crash_idx if warn[max(0, t - 120):t].any())
    recall = hit / len(crash_idx) if len(crash_idx) else float("nan")

    # 4 场大跌（BTC 事件日期）在该币上的预警
    anchor = {}
    for d in CRASH_DATES:
        t = idx.searchsorted(pd.Timestamp(d, tz="UTC"))
        if t >= n:
            anchor[d] = None
            continue
        anchor[d] = bool(warn[max(0, t - 120):t].any())

    # 分年召回
    by_year = {}
    year_arr = np.asarray(idx.year)
    for yr in (2024, 2025, 2026):
        m = year_arr == yr
        c_y = int((crash & m).sum())
        h_y = sum(1 for t in np.flatnonzero(crash & m) if warn[max(0, t - 120):t].any())
        by_year[yr] = (h_y, c_y, h_y / c_y if c_y else float("nan"))

    return {
        "n_warn": n_warn,
        "warn_rate": n_warn / n,
        "base_rate": base_rate,
        "warn_crash": warn_crash,
        "lift": lift,
        "n_crash": len(crash_idx),
        "recall": recall,
        "anchor": anchor,
        "by_year": by_year,
    }


def main() -> None:
    print("=== 资金面「顶部信号」跨币验证（3 年, 未来120h最大跌幅>=15%）===\n")
    print(
        f"{'币':<5}{'触发率%':>8}{'基准大跌%':>10}{'预警后大跌%':>11}{'Lift':>6}"
        f"{'大跌数':>7}{'召回%':>7}   {'2024':>12}{'2025':>12}{'2026':>12}"
    )
    for coin in ("BTC", "ETH", "SOL", "BNB"):
        r = validate(coin)
        by = r["by_year"]
        y24 = f"{by[2024][0]}/{by[2024][1]}" if by[2024][1] else "-"
        y25 = f"{by[2025][0]}/{by[2025][1]}" if by[2025][1] else "-"
        y26 = f"{by[2026][0]}/{by[2026][1]}" if by[2026][1] else "-"
        print(
            f"{coin:<5}{r['warn_rate']*100:>8.1f}{r['base_rate']*100:>10.2f}"
            f"{r['warn_crash']*100:>11.2f}{r['lift']:>6.1f}{r['n_crash']:>7}"
            f"{r['recall']*100:>7.0f}   {y24:>12}{y25:>12}{y26:>12}"
        )

    print("\n=== 4 场大跌跨币预警（✅/❌）===")
    header = f"{'日期':<12}{'事件':<10}" + "".join(f"{c:>6}" for c in ("BTC", "ETH", "SOL", "BNB"))
    print(header)
    for d, name in CRASH_DATES.items():
        row = f"{d:<12}{name:<10}"
        for c in ("BTC", "ETH", "SOL", "BNB"):
            v = validate_cache[c]["anchor"][d] if c in validate_cache else None
            row += f"{('✅' if v else '❌') if v is not None else '--':>6}"
        print(row)


if __name__ == "__main__":
    validate_cache = {c: validate(c) for c in ("BTC", "ETH", "SOL", "BNB")}
    main()
