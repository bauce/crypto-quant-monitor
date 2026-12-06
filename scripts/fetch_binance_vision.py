"""Download and causally merge ~1y Binance Vision USDS-M Futures datasets.

Fetches official free historical archives from https://data.binance.vision for:
  - BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT, XRPUSDT
  - klines (1h, 15m) with taker buy base/quote volumes -> exact CVD
  - premiumIndexKlines (1h, 15m) -> perpetual basis / premium index
  - daily metrics (5m) -> real open interest, top-trader L/S, global L/S, taker L/S
  - fundingRate -> realized 8h funding rates

Strictly causal alignment when building merged `{COIN}_{tf}_merged.parquet`:
  5m metrics are aligned via backward `merge_asof` on `bar_close_time` with
  `allow_exact_matches=False` so a bar covering `[open_time, bar_close_time)` only
  sees metrics strictly before `bar_close_time`.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import random
import time
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

import aiohttp
import numpy as np
import pandas as pd

BASE_URL = "https://data.binance.vision/data/futures/um"
DEFAULT_SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT")
OUT_DIR = Path("data/raw/binance_vision")

KLINE_COLS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "count",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "ignore",
]

METRICS_COLS = [
    "create_time",
    "symbol",
    "sum_open_interest",
    "sum_open_interest_value",
    "count_toptrader_long_short_ratio",
    "sum_toptrader_long_short_ratio",
    "count_long_short_ratio",
    "sum_taker_long_short_vol_ratio",
]

FUNDING_COLS = ["calc_time", "funding_interval_hours", "last_funding_rate"]


def _coin_from_symbol(sym: str) -> str:
    return sym[:-4] if sym.endswith("USDT") else sym


def _months_in_range(start_d: date, end_d: date) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    y, m = start_d.year, start_d.month
    while (y, m) <= (end_d.year, end_d.month):
        out.append((y, m))
        if m == 12:
            y, m = y + 1, 1
        else:
            m += 1
    return out


def _days_in_range(start_d: date, end_d: date) -> list[date]:
    days: list[date] = []
    cur = start_d
    while cur <= end_d:
        days.append(cur)
        cur += timedelta(days=1)
    return days


def _days_in_month_clipped(y: int, m: int, start_d: date, end_d: date) -> list[date]:
    first = date(y, m, 1)
    if m == 12:
        last = date(y + 1, 1, 1) - timedelta(days=1)
    else:
        last = date(y, m + 1, 1) - timedelta(days=1)
    lo = max(first, start_d)
    hi = min(last, end_d)
    return _days_in_range(lo, hi) if lo <= hi else []


def _is_valid_zip(data: bytes) -> bool:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            return len(zf.namelist()) > 0
    except zipfile.BadZipFile:
        return False


async def _fetch_bytes(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    url: str,
    retries: int = 6,
) -> tuple[int, bytes | None, str]:
    """Download URL zip bytes with pooled keepalive and jittered backoff."""
    last_date_hdr = ""
    for attempt in range(retries):
        try:
            async with sem:
                async with session.get(url) as resp:
                    last_date_hdr = resp.headers.get("Date", "")
                    if resp.status == 404:
                        return 404, None, last_date_hdr
                    if resp.status == 200:
                        data = await resp.read()
                        if _is_valid_zip(data):
                            return 200, data, last_date_hdr
                        # Corrupt/partial zip: retry
                        if attempt < retries - 1:
                            delay = min(12.0, 0.5 * (2**attempt)) + random.uniform(0.0, 0.3)
                            await asyncio.sleep(delay)
                            continue
                        return 0, None, last_date_hdr
                    if resp.status in (429, 500, 502, 503, 504) and attempt < retries - 1:
                        delay = min(12.0, 0.5 * (2**attempt)) + random.uniform(0.0, 0.3)
                        await asyncio.sleep(delay)
                        continue
                    return resp.status, None, last_date_hdr
        except (TimeoutError, aiohttp.ClientError, OSError):
            if attempt < retries - 1:
                delay = min(12.0, 0.5 * (2**attempt)) + random.uniform(0.0, 0.3)
                await asyncio.sleep(delay)
                continue
            return 0, None, last_date_hdr
    return 0, None, last_date_hdr


async def _probe_preflight(session: aiohttp.ClientSession, end_d: date) -> None:
    ym = f"{end_d.year:04d}-{end_d.month:02d}"
    probe_url = f"{BASE_URL}/monthly/klines/BTCUSDT/1h/BTCUSDT-1h-{ym}.zip"
    try:
        async with session.head(probe_url) as resp:
            srv_date = resp.headers.get("Date", "unknown")
            print(f"[Preflight] HTTP {resp.status} for {probe_url} (Server Date: {srv_date})")
    except (TimeoutError, aiohttp.ClientError, OSError) as exc:
        print(f"[Preflight] HEAD failed for {probe_url}: {exc!r}")


def _read_zip_csv_df(raw_zip: bytes, expected_cols: list[str]) -> pd.DataFrame:
    """Parse first CSV inside a Binance Vision zip, auto-detecting optional header row."""
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")] or zf.namelist()
        raw_bytes = zf.read(csv_names[0])
    if not raw_bytes:
        return pd.DataFrame(columns=expected_cols)

    first_line = raw_bytes.split(b"\n", 1)[0].decode("utf-8", errors="ignore").strip()
    first_cell = first_line.split(",", 1)[0].strip().strip('"')
    has_header = any(ch.isalpha() for ch in first_cell)

    if has_header:
        df = pd.read_csv(io.BytesIO(raw_bytes))
        df.columns = [str(c).strip() for c in df.columns]
    else:
        df = pd.read_csv(io.BytesIO(raw_bytes), header=None)
        if df.shape[1] == len(expected_cols):
            df.columns = expected_cols
        elif df.shape[1] < len(expected_cols):
            df.columns = expected_cols[: df.shape[1]]
        else:
            df = df.iloc[:, : len(expected_cols)]
            df.columns = expected_cols
    return df


def _to_utc_from_epoch(series: pd.Series) -> pd.DatetimeIndex:
    """Parse ms (13-digit) or us (16-digit) timestamps or ISO datetime strings to UTC."""
    if pd.api.types.is_numeric_dtype(series):
        vals = series.astype("int64").to_numpy()
        vals = np.where(vals > 10**14, vals // 1000, vals)
        return pd.to_datetime(vals, unit="ms", utc=True)
    num = pd.to_numeric(series, errors="coerce")
    if num.notna().all():
        vals = num.astype("int64").to_numpy()
        vals = np.where(vals > 10**14, vals // 1000, vals)
        return pd.to_datetime(vals, unit="ms", utc=True)
    return pd.to_datetime(series, utc=True)


async def _fetch_kline_like(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    sym: str,
    dataset: str,
    tf: str,
    start_d: date,
    end_d: date,
) -> tuple[pd.DataFrame, int]:
    """Fetch `klines` or `premiumIndexKlines` monthly with daily 404 fallback."""
    months = _months_in_range(start_d, end_d)

    async def _get_month(ym_tuple: tuple[int, int]) -> tuple[tuple[int, int], bytes | None]:
        y, m = ym_tuple
        url = f"{BASE_URL}/monthly/{dataset}/{sym}/{tf}/{sym}-{tf}-{y:04d}-{m:02d}.zip"
        status, data, _ = await _fetch_bytes(session, sem, url)
        return ym_tuple, data if status == 200 else None

    month_res = await asyncio.gather(*[_get_month(ym) for ym in months])
    frames: list[pd.DataFrame] = []
    fallback_days: list[date] = []
    for (y, m), data in month_res:
        if data is not None:
            df = _read_zip_csv_df(data, KLINE_COLS)
            if not df.empty:
                frames.append(df)
        else:
            fallback_days.extend(_days_in_month_clipped(y, m, start_d, end_d))

    missing_days = 0
    if fallback_days:

        async def _get_day(d: date) -> bytes | None:
            ds = d.strftime("%Y-%m-%d")
            url = f"{BASE_URL}/daily/{dataset}/{sym}/{tf}/{sym}-{tf}-{ds}.zip"
            status, data, _ = await _fetch_bytes(session, sem, url)
            return data if status == 200 else None

        day_res = await asyncio.gather(*[_get_day(d) for d in fallback_days])
        for data in day_res:
            if data is not None:
                df = _read_zip_csv_df(data, KLINE_COLS)
                if not df.empty:
                    frames.append(df)
            else:
                missing_days += 1

    if not frames:
        return pd.DataFrame(), missing_days

    all_df = pd.concat(frames, ignore_index=True)
    idx = _to_utc_from_epoch(all_df["open_time"])
    all_df.index = idx
    all_df.index.name = "open_time"
    all_df = all_df.loc[~all_df.index.duplicated(keep="last")].sort_index()

    start_ts = pd.Timestamp(start_d, tz="UTC")
    end_ts = pd.Timestamp(end_d, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    all_df = all_df[(all_df.index >= start_ts) & (all_df.index <= end_ts)].copy()
    return all_df, missing_days


async def download_klines(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    sym: str,
    tf: str,
    start_d: date,
    end_d: date,
    out_path: Path,
    force: bool,
) -> pd.DataFrame:
    if out_path.exists() and not force:
        df = pd.read_parquet(out_path)
        df.index = pd.to_datetime(df.index, utc=True)
        return df.sort_index()

    raw, _ = await _fetch_kline_like(session, sem, sym, "klines", tf, start_d, end_d)
    if raw.empty:
        raise RuntimeError(f"No kline rows fetched for {sym} {tf}")

    num_cols = [
        ("open", "open"),
        ("high", "high"),
        ("low", "low"),
        ("close", "close"),
        ("volume", "volume"),
        ("quote_volume", "quote_volume"),
        ("count", "trade_count"),
        ("taker_buy_volume", "taker_buy_volume"),
        ("taker_buy_quote_volume", "taker_buy_quote_volume"),
    ]
    out = pd.DataFrame(index=raw.index)
    for src_col, dst_col in num_cols:
        col_key = src_col if src_col in raw.columns else dst_col
        out[dst_col] = pd.to_numeric(raw[col_key], errors="coerce").astype(
            "int64" if dst_col == "trade_count" else "float64"
        )
    out["cvd_usd"] = 2.0 * out["taker_buy_quote_volume"] - out["quote_volume"]
    out["taker_buy_ratio"] = out["taker_buy_quote_volume"] / out["quote_volume"].clip(lower=1e-9)
    out.to_parquet(out_path)
    return out


async def download_premium(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    sym: str,
    tf: str,
    start_d: date,
    end_d: date,
    out_path: Path,
    force: bool,
) -> pd.DataFrame:
    if out_path.exists() and not force:
        df = pd.read_parquet(out_path)
        df.index = pd.to_datetime(df.index, utc=True)
        return df.sort_index()

    raw, _ = await _fetch_kline_like(session, sem, sym, "premiumIndexKlines", tf, start_d, end_d)
    if raw.empty:
        raise RuntimeError(f"No premiumIndexKlines rows fetched for {sym} {tf}")

    out = pd.DataFrame(
        {
            "premium_open": pd.to_numeric(raw["open"], errors="coerce").astype("float64"),
            "premium_high": pd.to_numeric(raw["high"], errors="coerce").astype("float64"),
            "premium_low": pd.to_numeric(raw["low"], errors="coerce").astype("float64"),
            "premium_close": pd.to_numeric(raw["close"], errors="coerce").astype("float64"),
        },
        index=raw.index,
    )
    out.to_parquet(out_path)
    return out


async def download_metrics(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    sym: str,
    start_d: date,
    end_d: date,
    out_path: Path,
    force: bool,
) -> tuple[pd.DataFrame, int]:
    days = _days_in_range(start_d, end_d)
    if out_path.exists() and not force:
        df = pd.read_parquet(out_path)
        df.index = pd.to_datetime(df.index, utc=True)
        present_days = int(df.index.normalize().nunique())
        return df.sort_index(), max(0, len(days) - present_days)

    async def _get_metric_day(d: date) -> tuple[date, int, bytes | None]:
        ds = d.strftime("%Y-%m-%d")
        url = f"{BASE_URL}/daily/metrics/{sym}/{sym}-metrics-{ds}.zip"
        status, data, _ = await _fetch_bytes(session, sem, url)
        return d, status, data if status == 200 else None

    results = await asyncio.gather(*[_get_metric_day(d) for d in days])
    frames: list[pd.DataFrame] = []
    missing_days = 0
    failed_days: list[str] = []
    for d, status, data in results:
        if data is None:
            missing_days += 1
            if status != 404:
                failed_days.append(f"{d.isoformat()}(status={status})")
            continue
        df = _read_zip_csv_df(data, METRICS_COLS)
        if not df.empty:
            frames.append(df)

    if failed_days:
        print(
            f"  [Warn] {sym} metrics had {len(failed_days)} fetch failures "
            f"(first 3: {failed_days[:3]})"
        )
    if missing_days > max(5, int(len(days) * 0.10)):
        raise RuntimeError(
            f"{sym} metrics missing {missing_days}/{len(days)} days (>10% threshold)"
        )
    if not frames:
        raise RuntimeError(f"No daily metrics fetched for {sym}")

    raw = pd.concat(frames, ignore_index=True)
    raw.index = _to_utc_from_epoch(raw["create_time"])
    raw.index.name = "create_time"
    raw = raw.loc[~raw.index.duplicated(keep="last")].sort_index()

    metric_num_cols = [
        "sum_open_interest",
        "sum_open_interest_value",
        "count_toptrader_long_short_ratio",
        "sum_toptrader_long_short_ratio",
        "count_long_short_ratio",
        "sum_taker_long_short_vol_ratio",
    ]
    out = pd.DataFrame(index=raw.index)
    for col in metric_num_cols:
        out[col] = pd.to_numeric(raw[col], errors="coerce").astype("float64")
    out.to_parquet(out_path)
    return out, missing_days


async def download_funding(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    sym: str,
    start_d: date,
    end_d: date,
    out_path: Path,
    force: bool,
) -> pd.DataFrame:
    if out_path.exists() and not force:
        df = pd.read_parquet(out_path)
        df.index = pd.to_datetime(df.index, utc=True)
        return df.sort_index()

    months = _months_in_range(start_d, end_d)

    async def _get_fund_month(ym_tuple: tuple[int, int]) -> bytes | None:
        y, m = ym_tuple
        url = f"{BASE_URL}/monthly/fundingRate/{sym}/{sym}-fundingRate-{y:04d}-{m:02d}.zip"
        status, data, _ = await _fetch_bytes(session, sem, url)
        return data if status == 200 else None

    res = await asyncio.gather(*[_get_fund_month(ym) for ym in months])
    frames: list[pd.DataFrame] = []
    for data in res:
        if data is None:
            continue
        df = _read_zip_csv_df(data, FUNDING_COLS)
        if not df.empty:
            frames.append(df)

    if not frames:
        return pd.DataFrame(columns=["rate"])

    raw = pd.concat(frames, ignore_index=True)
    raw.index = _to_utc_from_epoch(raw["calc_time"])
    raw.index.name = "calc_time"
    raw = raw.loc[~raw.index.duplicated(keep="last")].sort_index()
    out = pd.DataFrame(
        {"rate": pd.to_numeric(raw["last_funding_rate"], errors="coerce").astype("float64")},
        index=raw.index,
    )
    out.to_parquet(out_path)
    return out


def build_causal_merged(
    klines: pd.DataFrame,
    premium: pd.DataFrame,
    metrics: pd.DataFrame,
    tf: str,
) -> pd.DataFrame:
    """Merge klines + premium + 5m metrics with ZERO future lookahead.

    A bar opening at `open_time` closes at `bar_close_time = open_time + pd.Timedelta(tf)`.
    `pd.merge_asof(..., allow_exact_matches=False)` guarantees only metrics strictly
    prior to `bar_close_time` are visible at bar close decision time.
    """
    k_sorted = klines.sort_index().copy()
    p_sorted = premium.sort_index().reindex(k_sorted.index)
    merged = pd.concat([k_sorted, p_sorted], axis=1)
    merged["open_time"] = merged.index
    merged["bar_close_time"] = merged["open_time"] + pd.Timedelta(tf)

    if metrics.empty:
        joined = merged.reset_index(drop=True).sort_values("bar_close_time").copy()
        joined["create_time"] = pd.Series(pd.NaT, index=joined.index, dtype="datetime64[ns, UTC]")
        for col in [
            "sum_open_interest",
            "sum_open_interest_value",
            "count_toptrader_long_short_ratio",
            "sum_toptrader_long_short_ratio",
            "count_long_short_ratio",
            "sum_taker_long_short_vol_ratio",
        ]:
            joined[col] = float("nan")
        joined["metrics_age_min"] = float("nan")
    else:
        m_df = metrics.sort_index().reset_index()
        if "create_time" not in m_df.columns:
            m_df = m_df.rename(columns={m_df.columns[0]: "create_time"})
        m_df["create_time"] = pd.to_datetime(m_df["create_time"], utc=True)
        m_df = m_df.sort_values("create_time").reset_index(drop=True)

        joined = pd.merge_asof(
            merged.reset_index(drop=True).sort_values("bar_close_time"),
            m_df,
            left_on="bar_close_time",
            right_on="create_time",
            direction="backward",
            allow_exact_matches=False,
            tolerance=pd.Timedelta("2h"),
        )
        joined["metrics_age_min"] = (
            (joined["bar_close_time"] - joined["create_time"]).dt.total_seconds() / 60.0
        )
    joined = joined.set_index("open_time").sort_index()
    joined.index.name = "open_time"
    return joined


def _expected_bars(start_d: date, end_d: date, tf: str) -> int:
    total_hours = ((end_d - start_d).days + 1) * 24
    return total_hours if tf == "1h" else total_hours * 4


async def async_main(args: argparse.Namespace) -> None:
    start_d = datetime.strptime(args.start, "%Y-%m-%d").date()
    end_d = datetime.strptime(args.end, "%Y-%m-%d").date()
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]

    out_dir = Path(getattr(args, "out_dir", str(OUT_DIR)))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Fetching Binance Vision [{start_d} .. {end_d}] for {symbols} -> {out_dir}")

    conn_limit = max(10, args.concurrency + 2)
    connector = aiohttp.TCPConnector(
        limit=conn_limit, limit_per_host=conn_limit, keepalive_timeout=30
    )
    timeout = aiohttp.ClientTimeout(total=25)
    sem = asyncio.Semaphore(args.concurrency)

    async with aiohttp.ClientSession(
        connector=connector,
        timeout=timeout,
        trust_env=True,
        headers={"User-Agent": "quant-binance-vision/1.0"},
    ) as session:
        await _probe_preflight(session, end_d)

        for sym in symbols:
            coin = _coin_from_symbol(sym)
            t0 = time.time()
            try:
                if getattr(args, "skip_metrics", False):
                    metrics_df = pd.DataFrame()
                    missing_m_days = 0
                else:
                    metrics_df, missing_m_days = await download_metrics(
                        session,
                        sem,
                        sym,
                        start_d,
                        end_d,
                        out_dir / f"{coin}_metrics_5m.parquet",
                        args.force,
                    )
                funding_df = await download_funding(
                    session,
                    sem,
                    sym,
                    start_d,
                    end_d,
                    out_dir / f"{coin}_funding.parquet",
                    args.force,
                )

                tfs = [t.strip() for t in args.timeframes.split(",") if t.strip()]
                tf_summaries: list[str] = []
                for tf in tfs:
                    k_df = await download_klines(
                        session,
                        sem,
                        sym,
                        tf,
                        start_d,
                        end_d,
                        out_dir / f"{coin}_klines_{tf}.parquet",
                        args.force,
                    )
                    p_df = await download_premium(
                        session,
                        sem,
                        sym,
                        tf,
                        start_d,
                        end_d,
                        out_dir / f"{coin}_premium_{tf}.parquet",
                        args.force,
                    )
                    merged = build_causal_merged(k_df, p_df, metrics_df, tf)
                    merged.to_parquet(out_dir / f"{coin}_{tf}_merged.parquet")

                    exp_n = _expected_bars(start_d, end_d, tf)
                    miss_bars = max(0, exp_n - len(merged))
                    cov_cvd = merged["cvd_usd"].notna().mean()
                    cov_prem = merged["premium_close"].notna().mean()
                    cov_oi = merged["sum_open_interest"].notna().mean()
                    cov_top = merged["sum_toptrader_long_short_ratio"].notna().mean()
                    cov_glb = merged["count_long_short_ratio"].notna().mean()
                    cov_tkr = merged["sum_taker_long_short_vol_ratio"].notna().mean()
                    med_age = float(merged["metrics_age_min"].median())
                    tf_summaries.append(
                        f"  {tf}: rows={len(merged)} (miss_bars={miss_bars}) "
                        f"[{merged.index[0].strftime('%Y-%m-%d %H:%M')} -> "
                        f"{merged.index[-1].strftime('%Y-%m-%d %H:%M')}] | "
                        f"cov cvd={cov_cvd:.1%} prem={cov_prem:.1%} oi={cov_oi:.1%} "
                        f"topLS={cov_top:.1%} glbLS={cov_glb:.1%} tkrLS={cov_tkr:.1%} | "
                        f"med_metrics_age={med_age:.1f}m"
                    )

                elapsed = time.time() - t0
                print(
                    f"[{coin}] done in {elapsed:.1f}s | metrics_5m={len(metrics_df)} "
                    f"(miss_days={missing_m_days}) | funding_rows={len(funding_df)}"
                )
                for line in tf_summaries:
                    print(line)
            except Exception as exc:  # noqa: BLE001
                print(f"[{coin}] SKIPPED: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Binance Vision USDS-M Futures data.")
    parser.add_argument("--start", default="2025-12-01", help="Start UTC date YYYY-MM-DD")
    parser.add_argument("--end", default="2026-11-30", help="End UTC date YYYY-MM-DD")
    parser.add_argument(
        "--symbols",
        default=",".join(DEFAULT_SYMBOLS),
        help="Comma-separated Binance Vision symbols",
    )
    parser.add_argument(
        "--timeframes",
        default="1h,15m",
        help="Comma-separated timeframes (e.g. '1h' or '1h,15m')",
    )
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--skip-metrics",
        action="store_true",
        help="Skip daily 5m metrics zip downloads (populate NaN metrics columns).",
    )
    parser.add_argument(
        "--out-dir",
        default=str(OUT_DIR),
        help="Target output directory for Binance Vision parquet files.",
    )
    args = parser.parse_args()
    asyncio.run(async_main(args))


if __name__ == "__main__":
    main()
