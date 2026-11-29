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
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    safe = symbol.replace("/", "_").replace(":", "_")
    cache = DATA_DIR / f"binance_{safe}_{timeframe}.parquet"
    if cache.exists():
        df = pd.read_parquet(cache)
        if len(df) >= max_bars * 0.8:
            print(f"[CACHE] {symbol} {timeframe}: {len(df)} bars ({df.index[0]} -> {df.index[-1]})")
            return df

    since_ms = ex.parse8601(since_iso)
    rows: list[list[float]] = []
    while len(rows) < max_bars:
        batch = ex.fetch_ohlcv(
            symbol,
            timeframe=timeframe,
            since=since_ms,
            limit=min(1000, max_bars - len(rows)),
        )
        if not batch:
            break
        rows.extend(batch)
        last_ts = int(batch[-1][0])
        if last_ts == since_ms or len(batch) < 1000:
            break
        since_ms = last_ts + 1
        time.sleep(0.12)

    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.drop_duplicates(subset=["timestamp"]).set_index("timestamp").sort_index()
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
