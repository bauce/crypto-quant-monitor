"""Fetch real historical Binance USDT-M Perpetual Futures OHLCV data to data/raw/."""

from __future__ import annotations

import time
from pathlib import Path

import ccxt
import pandas as pd

SYMBOLS = [
    "BTC/USDT:USDT",
    "ETH/USDT:USDT",
    "SOL/USDT:USDT",
    "BNB/USDT:USDT",
    "DOGE/USDT:USDT",
    "XRP/USDT:USDT",
    "AVAX/USDT:USDT",
    "ARB/USDT:USDT",
    "LINK/USDT:USDT",
    "SUI/USDT:USDT",
    "AAVE/USDT:USDT",
    "NEAR/USDT:USDT",
    "UNI/USDT:USDT",
    "LTC/USDT:USDT",
    "ADA/USDT:USDT",
    "APT/USDT:USDT",
    "OP/USDT:USDT",
    "DOT/USDT:USDT",
]

DATA_DIR = Path("data/raw/futures")


def fetch_symbol_ohlcv(
    ex: ccxt.Exchange,
    symbol: str,
    timeframe: str,
    since_iso: str,
    max_bars: int,
) -> pd.DataFrame:
    """Fetch OHLCV with an incrementally updated Parquet cache.

    A cache hit no longer short-circuits forever: bars after the cached tail are
    fetched and appended (deduplicated), so repeated runs keep the file current.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    safe = symbol.replace("/", "_").replace(":", "_")
    cache = DATA_DIR / f"binance_{safe}_{timeframe}.parquet"

    now_ms = ex.milliseconds()
    since_ms = ex.parse8601(since_iso)
    cached: pd.DataFrame | None = None
    if cache.exists():
        cached = pd.read_parquet(cache)
        cached.index = pd.to_datetime(cached.index, utc=True)
        cached = cached.sort_index()
        cached_last_ms = int(cached.index[-1].timestamp() * 1000)
        if cached.index[0].timestamp() * 1000 <= since_ms:
            # Incremental: the cache already covers [start, tail]; only fetch after it.
            since_ms = cached_last_ms + 1
        else:
            cached = None  # cache starts too late for the requested range: full refetch

    if cached is not None and since_ms >= now_ms:
        print(f"[CACHE] {symbol} {timeframe}: {len(cached)} bars up-to-date "
              f"({cached.index[0]} -> {cached.index[-1]})")
        return cached

    rows: list[list[float]] = []
    cursor = since_ms
    while cursor < now_ms and len(rows) < max_bars:
        batch = ex.fetch_ohlcv(
            symbol,
            timeframe=timeframe,
            since=cursor,
            limit=min(1000, max_bars - len(rows)),
        )
        if not batch:
            break
        rows.extend(batch)
        next_cursor = int(batch[-1][0]) + 1
        if next_cursor <= cursor:  # no time progress -> stop instead of looping forever
            break
        cursor = next_cursor
        time.sleep(0.12)

    frames = [cached] if cached is not None else []
    if rows:
        df_new = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df_new["timestamp"] = pd.to_datetime(df_new["timestamp"], unit="ms", utc=True)
        frames.append(df_new.set_index("timestamp"))

    if not frames:
        raise ValueError(f"No OHLCV data returned for {symbol} {timeframe}")

    df = pd.concat(frames)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.to_parquet(cache)
    print(f"[FETCH] {symbol} {timeframe}: {len(df)} bars ({df.index[0]} -> {df.index[-1]})")
    return df


def main() -> None:
    ex = ccxt.binance(
        {
            "enableRateLimit": True,
            "timeout": 10000,
            "options": {"defaultType": "future"},
        }
    )
    # 1. Fetch ~12 months of 1h bars (~8760 bars) across 8 major USDT-M perp contracts
    for sym in SYMBOLS:
        try:
            fetch_symbol_ohlcv(
                ex, sym, timeframe="1h", since_iso="2025-11-28T00:00:00Z", max_bars=8800
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[ERROR] {sym} 1h: {exc}")

    # 2. Fetch ~3 months of 15m bars (~8640 bars) for top 4 liquid contracts for intraday research
    for sym in SYMBOLS[:4]:
        try:
            fetch_symbol_ohlcv(
                ex, sym, timeframe="15m", since_iso="2026-08-28T00:00:00Z", max_bars=8800
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[ERROR] {sym} 15m: {exc}")


if __name__ == "__main__":
    main()
