"""Fetch free, no-API-key 3+ year daily external macro & crypto-liquidity datasets.

Saves clean UTC-date-indexed parquet files under `data/raw/macro/`:
- `stablecoins_daily.parquet` : DefiLlama Total / USDT / USDC circulating USD supply
- `yahoo_macro_daily.parquet` : QQQ, ^VIX, DX-Y.NYB (DXY), GLD, HYG, USO, ^TNX daily closes
- `fred_liquidity_daily.parquet`: WALCL, WTREGEN, RRPONTSYD, BAMLH0A0HYM2, VIXCLS, DGS10
- `deribit_dvol_daily.parquet` : BTC daily implied volatility index (DVOL) from Deribit public API

All timestamps are preserved faithfully as raw observation dates so downstream audits can
enforce strict publication-lag (`T+1` / `T+2`) alignment with zero lookahead.
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import httpx
import pandas as pd

OUT_DIR = Path("data/raw/macro")
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Accept": "application/json, text/csv, */*",
    "Accept-Encoding": "gzip, deflate",
}


def _http_get_bytes(url: str, timeout: float = 35.0, retries: int = 3) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            with httpx.Client(headers=HEADERS, timeout=timeout, follow_redirects=True) as client:
                resp = client.get(url)
                resp.raise_for_status()
                return resp.content
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(0.8 * (attempt + 1))
    assert last_err is not None
    raise last_err


def fetch_defillama_stablecoins() -> pd.DataFrame:
    """Fetch Total, USDT (id=1), and USDC (id=2) daily circulating USD from DefiLlama."""
    urls = {
        "total_stable_usd": "https://stablecoins.llama.fi/stablecoincharts/all",
        "usdt_usd": "https://stablecoins.llama.fi/stablecoincharts/all?stablecoin=1",
        "usdc_usd": "https://stablecoins.llama.fi/stablecoincharts/all?stablecoin=2",
    }
    cols: dict[str, pd.Series] = {}
    for col, url in urls.items():
        raw = json.loads(_http_get_bytes(url).decode("utf-8"))
        recs: dict[pd.Timestamp, float] = {}
        for item in raw:
            ts = int(item.get("date", 0))
            val = float((item.get("totalCirculatingUSD") or {}).get("peggedUSD") or 0.0)
            if ts > 0 and val > 0.0:
                dt = pd.Timestamp(ts, unit="s", tz="UTC").normalize()
                recs[dt] = val
        cols[col] = pd.Series(recs, dtype=float).sort_index()
        time.sleep(0.2)
    df = pd.DataFrame(cols).sort_index()
    df = df.loc["2023-01-01":]
    df["usdt_usdc_usd"] = df["usdt_usd"].fillna(0.0) + df["usdc_usd"].fillna(0.0)
    return df


def fetch_yahoo_macro() -> pd.DataFrame:
    """Fetch daily closes for QQQ, VIX, DXY, GLD, HYG, USO, TNX via Yahoo chart API."""
    tickers = {
        "QQQ": "QQQ",
        "VIX": "%5EVIX",
        "DXY": "DX-Y.NYB",
        "GLD": "GLD",
        "HYG": "HYG",
        "USO": "USO",
        "US10Y": "%5ETNX",
        "SPY": "SPY",
    }
    p1 = int(pd.Timestamp("2023-01-01", tz="UTC").timestamp())
    p2 = int(pd.Timestamp("2026-12-31", tz="UTC").timestamp())
    cols: dict[str, pd.Series] = {}
    for name, sym in tickers.items():
        url = (
            f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
            f"?period1={p1}&period2={p2}&interval=1d"
        )
        try:
            payload = json.loads(_http_get_bytes(url).decode("utf-8"))
            res = payload["chart"]["result"][0]
            ts_list = res["timestamp"]
            closes = res["indicators"]["quote"][0]["close"]
            recs: dict[pd.Timestamp, float] = {}
            for ts, px in zip(ts_list, closes, strict=False):
                if px is None:
                    continue
                dt = pd.Timestamp(int(ts), unit="s", tz="UTC").normalize()
                recs[dt] = float(px)
            cols[name] = pd.Series(recs, dtype=float).sort_index()
            print(f"  [Yahoo] {name:<6}: {len(recs):4d} days [{min(recs).date()} -> {max(recs).date()}]")
        except Exception as exc:  # noqa: BLE001
            print(f"  [Yahoo] {name:<6}: FAILED ({exc})")
        time.sleep(0.25)
    return pd.DataFrame(cols).sort_index()


def fetch_fred_liquidity() -> pd.DataFrame:
    """Fetch Fed Net Liquidity & credit spread CSVs directly from FRED (no API key)."""
    series_ids = {
        "WALCL": "WALCL",  # Fed Total Assets (Millions USD, weekly Wed)
        "WTREGEN": "WTREGEN",  # Treasury General Account (Millions USD, weekly Wed)
        "RRPONTSYD": "RRPONTSYD",  # Overnight Reverse Repo (Billions USD, daily)
        "HY_OAS": "BAMLH0A0HYM2",  # ICE BofA US High Yield OAS (%, daily)
        "VIXCLS": "VIXCLS",  # CBOE VIX close (daily)
        "DGS10": "DGS10",  # 10Y Treasury Yield (%, daily)
    }
    cols: dict[str, pd.Series] = {}
    for name, sid in series_ids.items():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd=2023-01-01"
        try:
            raw = _http_get_bytes(url, timeout=30.0).decode("utf-8")
            df_s = pd.read_csv(io.StringIO(raw))
            dcol, vcol = df_s.columns[0], df_s.columns[1]
            df_s[vcol] = pd.to_numeric(df_s[vcol], errors="coerce")
            df_s = df_s.dropna(subset=[vcol])
            idx = pd.to_datetime(df_s[dcol], utc=True)
            s = pd.Series(df_s[vcol].to_numpy(dtype=float), index=idx).sort_index()
            cols[name] = s
            print(f"  [FRED ] {name:<9}: {len(s):4d} obs [{s.index[0].date()} -> {s.index[-1].date()}]")
        except Exception as exc:  # noqa: BLE001
            print(f"  [FRED ] {name:<9}: FAILED ({exc})")
        time.sleep(0.25)
    return pd.DataFrame(cols).sort_index()


def fetch_deribit_dvol() -> pd.DataFrame:
    """Fetch BTC daily DVOL implied volatility history from Deribit public API."""
    start_ms = int(pd.Timestamp("2023-06-01", tz="UTC").timestamp() * 1000)
    end_ms = int(pd.Timestamp("2026-12-08", tz="UTC").timestamp() * 1000)
    recs: dict[pd.Timestamp, float] = {}
    # Deribit returns max 1000 points per request; paginate backward from end_ms
    cur_end = end_ms
    for _ in range(6):
        url = (
            "https://www.deribit.com/api/v2/public/get_volatility_index_data"
            f"?currency=BTC&resolution=86400&start_timestamp={start_ms}&end_timestamp={cur_end}"
        )
        try:
            payload = json.loads(_http_get_bytes(url).decode("utf-8"))
            rows = (payload.get("result") or {}).get("data") or []
            if not rows:
                break
            for row in rows:
                # [timestamp_ms, open, high, low, close]
                dt = pd.Timestamp(int(row[0]), unit="ms", tz="UTC").normalize()
                recs[dt] = float(row[4])
            oldest = min(int(r[0]) for r in rows)
            if oldest <= start_ms + 86_400_000:
                break
            cur_end = oldest - 1
            time.sleep(0.2)
        except Exception as exc:  # noqa: BLE001
            print(f"  [Deribit] DVOL fetch error: {exc}")
            break
    s = pd.Series(recs, name="btc_dvol", dtype=float).sort_index()
    if not s.empty:
        print(f"  [Deribit] btc_dvol : {len(s):4d} days [{s.index[0].date()} -> {s.index[-1].date()}]")
    return s.to_frame()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Fetching external macro & liquidity datasets...")

    try:
        df_stab = fetch_defillama_stablecoins()
        df_stab.to_parquet(OUT_DIR / "stablecoins_daily.parquet")
        print(
            f"  [DefiLlama] stablecoins: {len(df_stab)} days "
            f"[{df_stab.index[0].date()} -> {df_stab.index[-1].date()}]"
        )
    except Exception as exc:  # noqa: BLE001
        print(f"  [DefiLlama] FAILED: {exc}")

    df_yahoo = fetch_yahoo_macro()
    p_y = OUT_DIR / "yahoo_macro_daily.parquet"
    if p_y.exists() and not df_yahoo.empty:
        old = pd.read_parquet(p_y)
        df_yahoo = df_yahoo.combine_first(old).sort_index()
    if not df_yahoo.empty:
        df_yahoo.to_parquet(p_y)

    df_fred = fetch_fred_liquidity()
    p_f = OUT_DIR / "fred_liquidity_daily.parquet"
    if p_f.exists() and not df_fred.empty:
        old = pd.read_parquet(p_f)
        df_fred = df_fred.combine_first(old).sort_index()
    if not df_fred.empty:
        df_fred.to_parquet(p_f)

    df_dvol = fetch_deribit_dvol()
    p_d = OUT_DIR / "deribit_dvol_daily.parquet"
    if p_d.exists() and not df_dvol.empty:
        old = pd.read_parquet(p_d)
        df_dvol = df_dvol.combine_first(old).sort_index()
    if not df_dvol.empty:
        df_dvol.to_parquet(p_d)

    print("Done. Cached files:")
    for p in sorted(OUT_DIR.glob("*.parquet")):
        print(f"  {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
