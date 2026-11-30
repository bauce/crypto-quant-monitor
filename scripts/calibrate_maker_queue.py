"""Calibrate the maker queue model (beta/kappa) against recorded live attempts.

The panel persists EVERY post-only attempt — including the ones that timed out
unfilled — into the `maker_attempts` table, which kills the survivorship bias
that would come from calibrating on fills alone. This script grid-searches the
`MakerQueueParams` (beta, kappa) that best reproduce the observed fill fractions
on the cached 1h bars, and prints them for use in `quant.backtest.maker_queue`.

Usage:
    uv run python scripts/calibrate_maker_queue.py
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from audit_strategies import _load_aligned

from quant.backtest.maker_queue import (
    MakerAttempt,
    MakerQueueParams,
    _bar_seconds,
    expected_fill,
)
from quant.web.database import Database, resolve_database_url


def _rows_to_attempts(rows: list[dict]) -> list[tuple[dict, MakerAttempt, float]]:
    out: list[tuple[dict, MakerAttempt, float]] = []
    for r in rows:
        qty = float(r["qty"] or 0.0)
        px = float(r["limit_price"] or 0.0)
        if qty <= 0.0 or px <= 0.0:
            continue
        side = str(r["side"]).lower()
        top = r["bid_size"] if side == "buy" else r["ask_size"]
        out.append(
            (
                r,
                MakerAttempt(
                    ts=pd.Timestamp(int(r["ts"]), unit="s", tz="UTC"),
                    symbol=str(r["symbol"]).split(":")[0],
                    side=side,
                    price=px,
                    qty=qty,
                    top_size=float(top) if top else None,
                ),
                min(1.0, float(r["filled_qty"] or 0.0) / qty),
            )
        )
    return out


def _pred_error(
    cases: list[tuple[dict, MakerAttempt, float]],
    bars: dict[str, pd.DataFrame],
    params: MakerQueueParams,
) -> float:
    errs: list[float] = []
    for r, a, obs in cases:
        df = bars.get(a.symbol)
        if df is None or df.empty:
            continue
        bar_t = df.index.searchsorted(a.ts, side="right") - 1
        if bar_t < 0:
            continue
        horizon = float(r["timeout_sec"] or 20.0) / _bar_seconds(df)
        o = expected_fill(a, df.iloc[bar_t], params, horizon)
        errs.append(abs(o.filled_qty / a.qty - obs))
    if not errs:
        return float("nan")
    return float(np.mean(errs))


def main() -> None:
    db = Database(resolve_database_url())
    rows = db.get_maker_attempts()
    usable = [r for r in rows if str(r["outcome"]) != "unconfirmed"]
    print(
        f"recorded attempts: {len(rows)} "
        f"(usable for calibration: {len(usable)}, unconfirmed skipped)"
    )
    if not usable:
        print(
            "还没有 post-only 挂单记录：连接 Testnet 并让面板下过单后，"
            "maker_attempts 表会开始积累（含未成交挂单），再运行本脚本。"
        )
        return

    counts = Counter(str(r["outcome"]) for r in rows)
    for k, v in sorted(counts.items()):
        print(f"  {k:18s} {v}")

    cases = _rows_to_attempts(usable)
    syms = sorted({a.symbol for _r, a, _o in cases})
    bars = _load_aligned(syms, "1h")
    if not bars:
        print(f"警告：data/raw/futures/ 缺少 {syms} 的 1h 缓存，无法对齐 K 线预测。")
        return

    default = MakerQueueParams()
    base_err = _pred_error(cases, bars, default)
    print(f"\n默认参数 beta={default.beta} kappa={default.kappa}: MAE {base_err:.3f}")

    best = (float("inf"), default)
    for beta in np.arange(0.25, 1.75, 0.25):
        for kappa in np.arange(0.02, 0.61, 0.02):
            p = MakerQueueParams(
                beta=float(beta),
                kappa=float(kappa),
                top_depth_of_volume=default.top_depth_of_volume,
                maker_timeout_sec=default.maker_timeout_sec,
            )
            e = _pred_error(cases, bars, p)
            if np.isfinite(e) and e < best[0]:
                best = (e, p)
    e, p = best
    print(
        f"拟合参数 beta={p.beta:.2f} kappa={p.kappa:.2f}: MAE {e:.3f} "
        f"(样本 {len(cases)} 条)\n"
        f"→ 用作 MakerQueueParams(beta={p.beta:.2f}, kappa={p.kappa:.2f})"
    )


if __name__ == "__main__":
    main()
