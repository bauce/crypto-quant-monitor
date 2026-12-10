"""验证资金面风控信号（大小户背离 / 散户接盘陷阱 / 去杠杆出清）在 18 主流币上的有效性。

严格遵循规格书：
- 1h 决策周期，纯向后滚动窗口，信号 bar close 决定、作用于下一根 1h bar。
- oi_30d_pct 用 720h 滚动分位（冷启动 240h），禁止全样本归一化。
- 零 OI 快照 forward-fill，防除零。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

VISION = Path("data/raw/binance_vision")
COINS = [
    "BTC", "ETH", "SOL", "BNB", "DOGE", "XRP", "AVAX", "ARB", "LINK", "SUI",
    "AAVE", "NEAR", "UNI", "LTC", "ADA", "APT", "OP", "DOT",
]


def compute_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame of causal signals on the 1h index (no future leakage)."""
    close = df["close"].astype(float)
    oi_c = df["sum_open_interest"].astype(float).replace(0.0, np.nan).ffill()
    top_pos = df["count_toptrader_long_short_ratio"].astype(float).replace(0.0, np.nan).ffill()
    glob_acc = df["count_long_short_ratio"].astype(float).replace(0.0, np.nan).ffill()

    # 30d (720h) rolling percentile of coin-margined OI; 240h warm-up.
    oi_30d_pct = oi_c.rolling(720, min_periods=240).rank(pct=True)
    ret_72h = close / close.shift(72) - 1.0
    top_chg_72h = top_pos / top_pos.shift(72) - 1.0
    retail_chg_72h = glob_acc / glob_acc.shift(72) - 1.0
    oi_chg_24h = oi_c / oi_c.shift(24) - 1.0

    divergence_warn = (oi_30d_pct >= 0.65) & (top_chg_72h <= -0.05) & (retail_chg_72h >= 0.20)
    retail_trap_warn = (ret_72h <= 0.0) & (retail_chg_72h >= 0.35)
    smart_combo_warn = divergence_warn | retail_trap_warn
    flush_signal = oi_chg_24h <= -0.10

    out = pd.DataFrame(
        {
            "ret_72h": ret_72h,
            "divergence_warn": divergence_warn,
            "retail_trap_warn": retail_trap_warn,
            "smart_combo_warn": smart_combo_warn,
            "flush_signal": flush_signal,
        },
        index=df.index,
    )
    # Causal shift: signal decided at bar close acts on the NEXT 1h bar.
    out["smart_combo_warn"] = out["smart_combo_warn"].shift(1).fillna(False)
    out["flush_signal"] = out["flush_signal"].shift(1).fillna(False)
    return out


def validate_coin(df: pd.DataFrame) -> dict:
    sig = compute_signals(df)
    close = df["close"].astype(float)
    fwd_72h = close.shift(-72) / close - 1.0  # label: next-72h return

    n = len(sig)
    warn = sig["smart_combo_warn"]
    n_warn = int(warn.sum())
    all_fwd_mean = float(fwd_72h.mean())
    warn_fwd_mean = float(fwd_72h[warn].mean()) if n_warn else float("nan")

    # 大跌事件：未来 72h 跌 >= 15%。预警：事件前 72h 内触发过。
    crash = fwd_72h < -0.15
    crash_idx = np.flatnonzero(crash.to_numpy())
    hit = 0
    for t in crash_idx:
        lo = max(0, t - 72)
        if warn.iloc[lo:t].any():
            hit += 1
    n_crash = int(crash.sum())
    recall = hit / n_crash if n_crash else float("nan")

    # 误报：未来 72h 涨 >= 10% 时触发的比例（牛市误报率）
    rally = fwd_72h > 0.10
    n_rally_warn = int((warn & rally).sum())
    n_rally = int(rally.sum())
    bull_false = n_rally_warn / n_rally if n_rally else float("nan")

    # FLUSH 后 48h 反抽（超跌反弹）
    flush = sig["flush_signal"]
    fwd_48h = close.shift(-48) / close - 1.0
    n_flush = int(flush.sum())
    flush_fwd48 = float(fwd_48h[flush].mean()) if n_flush else float("nan")

    return {
        "n": n,
        "n_warn": n_warn,
        "warn_rate": n_warn / n if n else 0.0,
        "all_fwd72_mean": all_fwd_mean,
        "warn_fwd72_mean": warn_fwd_mean,
        "n_crash": n_crash,
        "crash_recall": recall,
        "n_rally": n_rally,
        "bull_false_rate": bull_false,
        "n_flush": n_flush,
        "flush_fwd48_mean": flush_fwd48,
    }


def main() -> None:
    print("=== 资金面风控信号 18 币验证（2025-12 → 2026-11, 1h）===\n")
    print(
        f"{'币':<6}{'预警次数':>8}{'触发率%':>8}{'全样本72h':>10}{'预警后72h':>10}"
        f"{'大跌数':>7}{'召回%':>7}{'牛市误报%':>9}{'FLUSH后48h':>10}"
    )
    rows = []
    for c in COINS:
        p = VISION / f"{c}_1h_merged.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        df.index = pd.to_datetime(df.index, utc=True)
        r = validate_coin(df)
        rows.append((c, r))
        print(
            f"{c:<6}{r['n_warn']:>8}{r['warn_rate']*100:>8.1f}{r['all_fwd72_mean']*100:>10.2f}"
            f"{r['warn_fwd72_mean']*100:>10.2f}{r['n_crash']:>7}{r['crash_recall']*100:>7.0f}"
            f"{r['bull_false_rate']*100:>9.1f}{r['flush_fwd48_mean']*100:>10.2f}"
        )

    # 汇总
    n_warn_tot = sum(r["n_warn"] for _, r in rows)
    n_crash_tot = sum(r["n_crash"] for _, r in rows)
    hits = sum(int(r["n_crash"] * (r["crash_recall"] if r["crash_recall"] == r["crash_recall"] else 0)) for _, r in rows)
    print("\n=== 汇总 ===")
    print(f"总预警 {n_warn_tot} 次, 总大跌事件 {n_crash_tot} 次")
    warn_fwd = [r["warn_fwd72_mean"] for _, r in rows if r["n_warn"] > 0]
    all_fwd = [r["all_fwd72_mean"] for _, r in rows]
    print(f"预警后 72h 平均收益: {np.nanmean(warn_fwd)*100:+.2f}%  vs  全样本: {np.nanmean(all_fwd)*100:+.2f}%")
    recall_vals = [r["crash_recall"] for _, r in rows if r["n_crash"] > 0]
    print(f"大跌召回率: 平均 {np.nanmean(recall_vals)*100:.0f}%, 中位 {np.nanmedian(recall_vals)*100:.0f}%")


if __name__ == "__main__":
    main()
