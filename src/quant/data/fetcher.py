"""OHLCV data fetcher via ccxt with Parquet caching and offline synthetic generators."""

from __future__ import annotations

import time
from pathlib import Path

import ccxt
import numpy as np
import pandas as pd

from quant.config import ExchangeConfig

OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]

_TIMEFRAME_UNIT_MAP = {"m": "min", "h": "h", "d": "d", "w": "W"}


def _cache_path(data_dir: Path, exchange_id: str, symbol: str, timeframe: str) -> Path:
    safe_symbol = symbol.replace("/", "_").replace(":", "_")
    return data_dir / f"{exchange_id}_{safe_symbol}_{timeframe}.parquet"


def _ms_to_ts(ms: int) -> pd.Timestamp:
    return pd.to_datetime(ms, unit="ms", utc=True)


def timeframe_to_freq(timeframe: str) -> str:
    """Map a ccxt timeframe string (e.g. '1h', '15m') to a pandas offset alias."""
    count, unit = timeframe[:-1], timeframe[-1]
    return f"{count}{_TIMEFRAME_UNIT_MAP.get(unit, unit)}"


def detect_bar_gaps(df: pd.DataFrame, timeframe: str, *, label: str = "") -> int:
    """Detect missing bars against the regular timeframe grid and WARN (never fill).

    Silently ffilling missing bars would fabricate data for backtests, so gaps are
    reported loudly and the caller decides what to do. Returns the gap count.
    """
    if df.empty or not isinstance(df.index, pd.DatetimeIndex):
        return 0
    grid = pd.date_range(df.index[0], df.index[-1], freq=timeframe_to_freq(timeframe))
    missing = grid.difference(df.index)
    if len(missing) > 0:
        preview = ", ".join(str(ts) for ts in missing[:5])
        print(
            f"[WARN] data gap: {label} is missing {len(missing)}/{len(grid)} {timeframe} bars "
            f"(first gaps: {preview})"
        )
    return int(len(missing))


def _rows_to_frame(rows: list[list[float]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["timestamp", *OHLCV_COLUMNS])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df.set_index("timestamp")


def _fetch_pages(
    exchange: ccxt.Exchange,
    symbol: str,
    timeframe: str,
    since_ms: int,
    end_ms: int,
    limit_per_call: int,
    max_bars: int,
) -> list[list[float]]:
    """Page forward from `since_ms` until `end_ms`, `max_bars`, an empty batch, or
    a call that fails to advance time.

    Pagination must NOT stop merely because `len(batch) < limit_per_call`: exchanges
    commonly cap a single response below the requested limit, which previously caused
    silent truncation. We keep paging whenever the batch is non-empty.
    """
    all_rows: list[list[float]] = []
    cursor = since_ms
    while cursor < end_ms and len(all_rows) < max_bars:
        batch = exchange.fetch_ohlcv(
            symbol,
            timeframe=timeframe,
            since=cursor,
            limit=min(limit_per_call, max_bars - len(all_rows)),
        )
        if not batch:
            break
        all_rows.extend(batch)
        last_ts = int(batch[-1][0])
        next_cursor = last_ts + 1
        if next_cursor <= cursor:  # time did not advance -> stop to avoid an infinite loop
            break
        cursor = next_cursor
        time.sleep(exchange.rateLimit / 1000.0)
    return all_rows


def fetch_ohlcv_ccxt(
    symbol: str,
    timeframe: str = "1h",
    since_iso: str = "2024-01-01T00:00:00Z",
    limit_per_call: int = 1000,
    max_bars: int = 5000,
    data_dir: Path = Path("data/raw"),
    exchange_cfg: ExchangeConfig | None = None,
    use_cache: bool = True,
    until_iso: str | None = None,
) -> pd.DataFrame:
    """Fetch historical OHLCV bars from a ccxt exchange with an incrementally updated cache.

    Cache behaviour: when a cached file already covers `since_iso`, only bars after the
    cached tail are fetched and appended (deduplicated by timestamp) instead of returning
    stale data. The request range `[since, until]` is sliced out of the merged frame for
    the return value; `until_iso` defaults to now. Missing bars on the regular timeframe
    grid are reported via ``detect_bar_gaps`` (never silently filled).
    """
    cfg = exchange_cfg or ExchangeConfig()
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_file = _cache_path(data_dir, cfg.exchange_id, symbol, timeframe)

    exchange_cls = getattr(ccxt, cfg.exchange_id)
    params: dict[str, object] = {"enableRateLimit": cfg.rate_limit}
    if cfg.proxy:
        params["proxies"] = {"http": cfg.proxy, "https": cfg.proxy}

    exchange = exchange_cls(params)
    if cfg.sandbox and hasattr(exchange, "set_sandbox_mode"):
        exchange.set_sandbox_mode(True)

    since_ms = exchange.parse8601(since_iso)
    end_ms = exchange.parse8601(until_iso) if until_iso else exchange.milliseconds()

    frames: list[pd.DataFrame] = []
    resume_ms = since_ms

    if use_cache and cache_file.exists():
        cached = pd.read_parquet(cache_file)
        cached.index = pd.to_datetime(cached.index, utc=True)
        cached = cached.sort_index()
        cached_first_ms = int(cached.index[0].timestamp() * 1000)
        cached_last_ms = int(cached.index[-1].timestamp() * 1000)
        if cached_first_ms <= since_ms:
            # Cache covers the requested start: reuse it and only top up incrementally.
            frames.append(cached)
            if cached_last_ms >= end_ms:
                resume_ms = None  # request range fully covered by cache, skip network
            else:
                resume_ms = cached_last_ms + 1
        else:
            # Cache misses the requested start; refetch the full range.
            frames.clear()

    if resume_ms is not None:
        try:
            rows = _fetch_pages(
                exchange, symbol, timeframe, resume_ms, end_ms, limit_per_call, max_bars
            )
        except Exception as exc:  # noqa: BLE001
            if not frames:
                msg = f"No OHLCV data returned for {symbol} on {cfg.exchange_id}"
                raise ValueError(msg) from exc
            print(f"[WARN] incremental fetch failed ({exc}); serving cached data only")
        else:
            if rows:
                frames.append(_rows_to_frame(rows))

    if not frames:
        raise ValueError(f"No OHLCV data returned for {symbol} on {cfg.exchange_id}")

    merged = pd.concat(frames)
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    if use_cache:
        merged.to_parquet(cache_file)

    df = merged.loc[(_ms_to_ts(since_ms) <= merged.index) & (merged.index <= _ms_to_ts(end_ms))]
    detect_bar_gaps(df, timeframe, label=f"{cfg.exchange_id} {symbol}")
    return df


def generate_synthetic_range_ohlcv(
    n_bars: int = 2000,
    base_price: float = 3000.0,
    mean_reversion: float = 0.04,
    volatility: float = 0.012,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a realistic oscillating (Ornstein-Uhlenbeck) 1h OHLCV series for grid demos."""
    rng = np.random.default_rng(seed)
    log_base = np.log(base_price)
    log_prices = np.empty(n_bars, dtype=float)
    log_prices[0] = log_base

    for i in range(1, n_bars):
        shock = rng.normal(0.0, volatility)
        log_prices[i] = log_prices[i - 1] + mean_reversion * (log_base - log_prices[i - 1]) + shock

    closes = np.exp(log_prices)
    opens = np.concatenate([[closes[0]], closes[:-1]])
    intrabar_spread = np.abs(rng.normal(0.0, volatility * 0.65, size=n_bars))
    highs = np.maximum(opens, closes) * (1.0 + intrabar_spread)
    lows = np.minimum(opens, closes) * (1.0 - intrabar_spread)
    volumes = rng.uniform(500.0, 3000.0, size=n_bars)

    index = pd.date_range("2025-01-01", periods=n_bars, freq="1h", tz="UTC")
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": volumes},
        index=index,
    )


def generate_synthetic_cointegrated_pair(
    n_bars: int = 2000,
    start_price_b: float = 100.0,
    hedge_ratio: float = 1.4,
    intercept: float = 0.5,
    spread_reversion: float = 0.08,
    spread_vol: float = 0.012,
    market_vol: float = 0.015,
    seed: int = 7,
) -> tuple[pd.Series, pd.Series]:
    """Generate two cointegrated hourly price series with an OU spread."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2025-01-01", periods=n_bars, freq="1h", tz="UTC")

    log_b = np.log(start_price_b) + np.cumsum(rng.normal(0.0, market_vol, size=n_bars))
    spread = np.empty(n_bars, dtype=float)
    spread[0] = 0.0
    for i in range(1, n_bars):
        spread[i] = spread[i - 1] * (1.0 - spread_reversion) + rng.normal(0.0, spread_vol)

    log_a = intercept + hedge_ratio * log_b + spread
    series_a = pd.Series(np.exp(log_a), index=index, name="ASSET_A")
    series_b = pd.Series(np.exp(log_b), index=index, name="ASSET_B")
    return series_a, series_b
