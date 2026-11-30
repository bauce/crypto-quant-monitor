"""Fetch real historical Binance USDT-M Perpetual Futures data to data/raw/.

Includes: 1h/15m OHLCV, per-symbol realized 8h funding-rate history, and per-symbol
listing constraints (LOT_SIZE step, MIN_NOTIONAL, tier-1 max leverage) for faithful
backtest execution modeling.
"""

from __future__ import annotations

import json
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


def fetch_funding_history(
    ex: ccxt.Exchange,
    symbol: str,
    since_iso: str,
) -> pd.DataFrame:
    """Fetch realized 8h funding-rate history (incremental parquet cache, UTC index)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    safe = symbol.replace("/", "_").replace(":", "_")
    cache = DATA_DIR / f"binance_{safe}_funding.parquet"

    spot_sym = symbol.split(":")[0].replace("/", "")
    cached: pd.DataFrame | None = None
    start_ms = ex.parse8601(since_iso)
    if cache.exists():
        cached = pd.read_parquet(cache)
        cached.index = pd.to_datetime(cached.index, utc=True)
        cached = cached.sort_index()
        start_ms = max(start_ms, int(cached.index[-1].timestamp() * 1000) + 1)

    rows: list[dict] = []
    cursor = start_ms
    while True:
        batch = ex.fapiPublicGetFundingRate(
            {"symbol": spot_sym, "startTime": cursor, "limit": 1000}
        )
        if not batch:
            break
        rows.extend(batch)
        nxt = int(batch[-1]["fundingTime"]) + 1
        if nxt <= cursor:
            break
        cursor = nxt
        time.sleep(0.15)

    frames = [cached] if cached is not None else []
    if rows:
        df_new = pd.DataFrame(rows)
        df_new["fundingTime"] = pd.to_datetime(df_new["fundingTime"], unit="ms", utc=True)
        df_new = df_new.set_index("fundingTime")[["fundingRate"]].astype(float)
        df_new.columns = ["rate"]
        frames.append(df_new)
    if not frames:
        raise ValueError(f"No funding history for {symbol}")
    df = pd.concat(frames)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.to_parquet(cache)
    print(f"[FUNDING] {symbol}: {len(df)} settlements ({df.index[0]} -> {df.index[-1]})")
    return df


def fetch_constraints(ex: ccxt.Exchange) -> dict[str, dict[str, float]]:
    """Dump per-base-coin listing constraints: LOT_SIZE step, MIN_NOTIONAL, max leverage."""
    info = ex.fapiPublicGetExchangeInfo()
    premium = {p["symbol"]: p for p in ex.fapiPublicGetPremiumIndex()}
    out: dict[str, dict[str, float]] = {}
    for entry in info["symbols"]:
        sym = entry["symbol"]
        base = entry["baseAsset"]
        min_notional = 5.0
        step = None
        for f in entry.get("filters", []):
            if f["filterType"] == "MIN_NOTIONAL":
                min_notional = float(f.get("notional") or f.get("minNotional") or 5.0)
            elif f["filterType"] == "LOT_SIZE":
                step = float(f["stepSize"])
        lev = float(premium.get(sym, {}).get("maxLeverage", 20.0))
        out[base] = {"min_notional": min_notional, "step_size": step or 0.0, "max_leverage": lev}
    path = DATA_DIR / "binance_usdtm_constraints.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"[CONSTRAINTS] {len(out)} symbols -> {path}")
    return out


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

    # 3. Realized funding-rate history + listing constraints for backtest fidelity
    for sym in SYMBOLS:
        try:
            fetch_funding_history(ex, sym, since_iso="2025-11-28T00:00:00Z")
        except Exception as exc:  # noqa: BLE001
            print(f"[ERROR] {sym} funding: {exc}")
    try:
        fetch_constraints(ex)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] constraints: {exc}")


if __name__ == "__main__":
    main()
