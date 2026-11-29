"""OHLCV data fetcher via ccxt with Parquet caching and offline synthetic generators."""

from __future__ import annotations

import time
from pathlib import Path

import ccxt
import numpy as np
import pandas as pd

from quant.config import ExchangeConfig

OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]


def _cache_path(data_dir: Path, exchange_id: str, symbol: str, timeframe: str) -> Path:
    safe_symbol = symbol.replace("/", "_").replace(":", "_")
    return data_dir / f"{exchange_id}_{safe_symbol}_{timeframe}.parquet"


def fetch_ohlcv_ccxt(
    symbol: str,
    timeframe: str = "1h",
    since_iso: str = "2024-01-01T00:00:00Z",
    limit_per_call: int = 1000,
    max_bars: int = 5000,
    data_dir: Path = Path("data/raw"),
    exchange_cfg: ExchangeConfig | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch historical OHLCV bars from a ccxt exchange and cache to Parquet."""
    cfg = exchange_cfg or ExchangeConfig()
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_file = _cache_path(data_dir, cfg.exchange_id, symbol, timeframe)

    if use_cache and cache_file.exists():
        df = pd.read_parquet(cache_file)
        df.index = pd.to_datetime(df.index, utc=True)
        return df.sort_index()

    exchange_cls = getattr(ccxt, cfg.exchange_id)
    params: dict[str, object] = {"enableRateLimit": cfg.rate_limit}
    if cfg.proxy:
        params["proxies"] = {"http": cfg.proxy, "https": cfg.proxy}

    exchange = exchange_cls(params)
    if cfg.sandbox and hasattr(exchange, "set_sandbox_mode"):
        exchange.set_sandbox_mode(True)

    since_ms = exchange.parse8601(since_iso)
    all_rows: list[list[float]] = []

    while len(all_rows) < max_bars:
        batch = exchange.fetch_ohlcv(
            symbol,
            timeframe=timeframe,
            since=since_ms,
            limit=min(limit_per_call, max_bars - len(all_rows)),
        )
        if not batch:
            break
        all_rows.extend(batch)
        last_ts = int(batch[-1][0])
        if last_ts == since_ms or len(batch) < limit_per_call:
            break
        since_ms = last_ts + 1
        time.sleep(exchange.rateLimit / 1000.0)

    if not all_rows:
        raise ValueError(f"No OHLCV data returned for {symbol} on {cfg.exchange_id}")

    df = pd.DataFrame(all_rows, columns=["timestamp", *OHLCV_COLUMNS])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.drop_duplicates(subset=["timestamp"]).set_index("timestamp").sort_index()
    df.to_parquet(cache_file)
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
