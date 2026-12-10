"""Download Binance USDT-M futures 5m metrics history from data.binance.vision.

Free, unthrottled, geo-unrestricted. Each day is a zipped CSV under
`data/futures/um/daily/metrics/{SYM}/{SYM}-metrics-{date}.zip`.
"""
from __future__ import annotations

import io
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import urllib.request

BASE = "https://data.binance.vision/data/futures/um/daily/metrics/{sym}/{sym}-metrics-{d}.zip"


def _fetch_day(sym: str, d: date) -> pd.DataFrame | None:
    url = BASE.format(sym=sym, d=d.isoformat())
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            raw = resp.read()
    except Exception as e:  # noqa: BLE001
        return None
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            name = zf.namelist()[0]
            with zf.open(name) as f:
                df = pd.read_csv(f)
    except Exception:  # noqa: BLE001
        return None
    if df.empty:
        return None
    df["create_time"] = pd.to_datetime(df["create_time"], utc=True)
    df = df.set_index("create_time").sort_index()
    cols = [
        "sum_open_interest", "sum_open_interest_value",
        "count_toptrader_long_short_ratio", "sum_toptrader_long_short_ratio",
        "count_long_short_ratio", "sum_taker_long_short_vol_ratio",
    ]
    return df[[c for c in cols if c in df.columns]]


def fetch_range(sym: str, start: date, end: date, out: Path, workers: int = 8) -> Path:
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    frames: dict[int, pd.DataFrame] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fetch_day, sym, d): d for d in days}
        for fut in as_completed(futs):
            d = futs[fut]
            df = fut.result()
            done += 1
            if df is not None and not df.empty:
                frames[d.toordinal()] = df
            if done % 100 == 0:
                print(f"  {done}/{len(days)} days, {len(frames)} ok", file=sys.stderr)
    if not frames:
        raise RuntimeError("no data downloaded")
    full = pd.concat([frames[k] for k in sorted(frames)])
    full = full[~full.index.duplicated(keep="last")].sort_index()
    full.to_parquet(out)
    print(f"saved {len(full)} rows -> {out}", file=sys.stderr)
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--sym", default="BTCUSDT")
    ap.add_argument("--start", default="2023-12-01")
    ap.add_argument("--end", default="2025-11-30")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    fetch_range(
        args.sym,
        date.fromisoformat(args.start),
        date.fromisoformat(args.end),
        Path(args.out),
        args.workers,
    )
