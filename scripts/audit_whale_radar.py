"""Historical & signal-ledger audit for the Whale Radar across score bands net of fees/slippage."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from quant.realtime.whale_scoring import SCORE_BAND_ORDER, score_band, score_whale_signal
from quant.web.database import Database

DATA_DIR = Path("data/raw/futures")
COINS = ["BTC", "ETH", "SOL", "BNB"]


def _fetch_recent_5m(coins: list[str], limit_bars: int = 1000) -> None:
    """Optionally fetch recent Binance 5m klines (with taker_buy_quote), OI, and Top L/S."""
    import ccxt

    ex = ccxt.binance(
        {"enableRateLimit": True, "timeout": 10_000, "options": {"defaultType": "future"}}
    )
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for coin in coins:
        sym = f"{coin}USDT"
        raw_klines = ex.fapiPublicGetKlines({"symbol": sym, "interval": "5m", "limit": limit_bars})
        if not raw_klines:
            continue
        df = pd.DataFrame(
            raw_klines,
            columns=[
                "open_time",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "close_time",
                "quote_volume",
                "trades",
                "taker_buy_base",
                "taker_buy_quote",
                "ignore",
            ],
        )
        for col in ("open", "high", "low", "close", "volume", "quote_volume", "taker_buy_quote"):
            df[col] = df[col].astype(float)
        df["timestamp"] = pd.to_datetime(df["open_time"].astype(np.int64), unit="ms", utc=True)
        df = df.set_index("timestamp")[
            ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_quote"]
        ].sort_index()

        # Merge recent 5m OI & top L/S (Binance keeps up to 500 bars = ~41h at 5m)
        try:
            oi_rows = ex.fapiDataGetOpenInterestHist({"symbol": sym, "period": "5m", "limit": 500})
            if oi_rows:
                oi_df = pd.DataFrame(oi_rows)
                oi_df["timestamp"] = pd.to_datetime(
                    oi_df["timestamp"].astype(np.int64), unit="ms", utc=True
                )
                oi_df["sum_oi"] = oi_df["sumOpenInterest"].astype(float)
                df = df.join(oi_df.set_index("timestamp")[["sum_oi"]], how="left")
        except Exception:  # noqa: BLE001
            pass

        try:
            top_rows = ex.fapiDataGetTopLongShortPositionRatio(
                {"symbol": sym, "period": "5m", "limit": 500}
            )
            if top_rows:
                top_df = pd.DataFrame(top_rows)
                top_df["timestamp"] = pd.to_datetime(
                    top_df["timestamp"].astype(np.int64), unit="ms", utc=True
                )
                top_df["top_ls"] = top_df["longShortRatio"].astype(float)
                df = df.join(top_df.set_index("timestamp")[["top_ls"]], how="left")
        except Exception:  # noqa: BLE001
            pass

        out_path = DATA_DIR / f"binance_{coin}_USDT_USDT_5m.parquet"
        df.to_parquet(out_path)
        print(f"Fetched & cached {len(df)} 5m bars -> {out_path}")


def audit_signal_ledger(db_path: Path, taker_rt_bps: float, maker_rt_bps: float) -> None:
    print("=== A. LIVE SIGNAL LEDGER AUDIT (TRIPLE-BARRIER LABELED) ===")
    if not db_path.exists():
        print(f"  No ledger DB found at {db_path}; skipping live ledger audit.")
        return

    db = Database(f"sqlite:///{db_path}")
    rows = db.get_signal_ledger(labeled_only=True, limit=20_000)
    if not rows:
        print(f"  DB {db_path} has 0 labeled rows yet (let micro_feed + labeling run).")
        return

    taker_rt = taker_rt_bps / 10_000.0
    maker_rt = maker_rt_bps / 10_000.0
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("direction") in (None, 0) or r.get("label") is None:
            continue
        src = str(r["source"])
        band = score_band(r.get("score"))
        grouped[(src, band)].append(r)

    rank = {b: i for i, b in enumerate(SCORE_BAND_ORDER)}
    print(
        f"  {'Source':<16} | {'Band':<8} | {'N':>5} | {'TB Hit%':>7} | "
        f"{'Gross15m':>8} | {'NetTaker':>8} | {'NetMaker':>8} | {'Verdict':<17}"
    )
    print("  " + "-" * 94)
    for (src, band), items in sorted(
        grouped.items(), key=lambda kv: (kv[0][0], rank.get(kv[0][1], 99))
    ):
        n = len(items)
        hits = sum(1 for r in items if int(r["label"]) == int(r["direction"]))
        r15s = [
            float(r["ret_15m"]) * int(r["direction"])
            for r in items
            if r.get("ret_15m") is not None and np.isfinite(float(r["ret_15m"]))
        ]
        g15 = float(np.mean(r15s)) if r15s else 0.0
        nt = g15 - taker_rt
        nm = g15 - maker_rt
        verdict = (
            "INSUFFICIENT(<30)"
            if len(r15s) < 30
            else ("PASS" if nt > 0.0 else "FAIL")
        )
        print(
            f"  {src:<16} | {band:<8} | {n:5d} | {hits / n:6.1%} | "
            f"{g15:+7.3%} | {nt:+7.3%} | {nm:+7.3%} | {verdict:<17}"
        )


def _load_historical_bars() -> tuple[dict[str, pd.DataFrame], str]:
    """Load 5m parquet if cached, else fall back to 15m parquet (using OHLCV proxy)."""
    m5: dict[str, pd.DataFrame] = {}
    for c in COINS:
        p5 = DATA_DIR / f"binance_{c}_USDT_USDT_5m.parquet"
        if p5.exists():
            df = pd.read_parquet(p5).sort_index()
            df.index = pd.to_datetime(df.index, utc=True)
            m5[c] = df
    if len(m5) >= 2:
        return m5, "5m"

    m15: dict[str, pd.DataFrame] = {}
    for c in COINS:
        p15 = DATA_DIR / f"binance_{c}_USDT_USDT_15m.parquet"
        if p15.exists():
            df = pd.read_parquet(p15).sort_index()
            df.index = pd.to_datetime(df.index, utc=True)
            m15[c] = df
    return m15, "15m"


def _non_overlapping_count(sub_df: pd.DataFrame, min_step: int) -> int:
    """Count non-overlapping directional signals spaced by at least `min_step` bars."""
    if "coin" not in sub_df.columns or "t" not in sub_df.columns:
        return len(sub_df)
    cnt = 0
    for _, grp in sub_df.groupby("coin"):
        last_idx = -min_step - 1
        for bar_t in sorted(int(v) for v in grp["t"]):
            if bar_t - last_idx >= min_step:
                cnt += 1
                last_idx = bar_t
    return cnt


def _evaluate_historical_mode(
    bars_map: dict[str, pd.DataFrame],
    timeframe: str,
    *,
    use_dynamic_threshold: bool,
    taker_rt_bps: float,
    maker_rt_bps: float,
) -> None:
    mode_label = (
        "DYNAMIC (rolling 15m vol + Z-score)"
        if use_dynamic_threshold
        else "LEGACY FIXED ($2M / $400K)"
    )
    print(f"\n  --- Mode: {mode_label} [{timeframe} bars] ---")

    taker_rt = taker_rt_bps / 10_000.0
    maker_rt = maker_rt_bps / 10_000.0
    step_15m = 3 if timeframe == "5m" else 1
    step_30m = 6 if timeframe == "5m" else 2
    step_60m = 12 if timeframe == "5m" else 4
    win_3h = 36 if timeframe == "5m" else 12

    records: list[dict] = []
    trade_returns_85: list[float] = []
    has_exact_tbr = False
    oi_valid_bars = 0
    oi_total_bars = 0

    for coin, df in bars_map.items():
        sym = f"{coin}/USDT"
        cl = df["close"].to_numpy(dtype=float)
        hi = df["high"].to_numpy(dtype=float)
        lo = df["low"].to_numpy(dtype=float)
        vol = df["volume"].to_numpy(dtype=float)
        qvol = (
            df["quote_volume"].to_numpy(dtype=float)
            if "quote_volume" in df.columns
            else vol * cl
        )
        if "taker_buy_quote" in df.columns:
            has_exact_tbr = True
            tbr_quote = df["taker_buy_quote"].to_numpy(dtype=float)
        else:
            # Close-Location Value proxy in [0.15, 0.85] when taker_buy_quote is unavailable
            span = np.maximum(hi - lo, 1e-12)
            clv = np.clip((cl - lo) / span, 0.15, 0.85)
            tbr_quote = qvol * clv

        sum_oi = df["sum_oi"].to_numpy(dtype=float) if "sum_oi" in df.columns else None
        top_ls = df["top_ls"].to_numpy(dtype=float) if "top_ls" in df.columns else None

        n = len(df)
        rolling_15m_vols: list[float] = []
        rolling_15m_cvds: list[float] = []
        prev_tone = "neutral"
        prev_conf = 0
        streak = 0

        # Also track simulated 2-bar confirmed >=85 trade replay (-1.2% SL / +1.8%-0.6% TP)
        pos, ep, peak, entry_t, last_t = 0, 0.0, 0.0, -99, -99
        slip = 0.00025
        fee = 0.0005

        for t in range(win_3h, n - step_60m):
            w_start = t - step_15m + 1
            tot_usd = float(np.sum(qvol[w_start : t + 1]))
            buy_usd = float(np.sum(tbr_quote[w_start : t + 1]))
            c_now = cl[t]
            c_prev = cl[t - step_15m]
            if (
                not np.isfinite(tot_usd)
                or not np.isfinite(buy_usd)
                or tot_usd < 0.0
                or not np.isfinite(c_now)
                or c_now <= 0.0
                or not np.isfinite(c_prev)
                or c_prev <= 0.0
            ):
                prev_tone, prev_conf, streak = "neutral", 0, 0
                continue
            tbr = buy_usd / tot_usd if tot_usd > 0 else 0.5
            cvd_15m = 2.0 * buy_usd - tot_usd
            rolling_15m_vols.append(tot_usd)
            rolling_15m_cvds.append(abs(cvd_15m))
            if len(rolling_15m_vols) > win_3h:
                rolling_15m_vols.pop(0)
                rolling_15m_cvds.pop(0)

            med_vol = (
                float(np.median(rolling_15m_vols[:-1])) if len(rolling_15m_vols) > 1 else tot_usd
            )
            vol_ratio = tot_usd / med_vol if med_vol > 0 else 1.0
            cvd_std = float(np.std(rolling_15m_cvds[:-1])) if len(rolling_15m_cvds) > 4 else 0.0

            ret_15m_pct = ((c_now / c_prev) - 1.0) * 100.0
            vwap_vol_slice = vol[t - win_3h + 1 : t + 1]
            vwap_qvol_slice = qvol[t - win_3h + 1 : t + 1]
            vwap_denom = max(1e-12, float(np.nansum(vwap_vol_slice)))
            vwap_3h = float(np.nansum(vwap_qvol_slice)) / vwap_denom

            prev_oi_idx = max(0, t - step_15m)
            oi_total_bars += 1
            if (
                sum_oi is not None
                and np.isfinite(sum_oi[t])
                and np.isfinite(sum_oi[prev_oi_idx])
                and sum_oi[prev_oi_idx] > 0
            ):
                oi_chg = ((sum_oi[t] / sum_oi[prev_oi_idx]) - 1.0) * 100.0
                oi_valid_bars += 1
            else:
                oi_chg = 0.0

            if (
                top_ls is not None
                and np.isfinite(top_ls[t])
                and np.isfinite(top_ls[prev_oi_idx])
            ):
                ls_delta = float(top_ls[t] - top_ls[prev_oi_idx])
            else:
                ls_delta = 0.0

            res = score_whale_signal(
                symbol=sym,
                cvd_15m=cvd_15m,
                tot_usd_15m=tot_usd,
                tbr=tbr,
                vol_ratio=vol_ratio,
                oi_chg_pct=oi_chg,
                ret_15m_pct=ret_15m_pct,
                c_now=c_now,
                vwap_3h=vwap_3h,
                top_ls_delta=ls_delta,
                obi=0.0,
                med_vol_15m=med_vol,
                hist_cvd_abs_std=cvd_std,
                use_dynamic_threshold=use_dynamic_threshold,
            )
            if res.confidence >= 85 and res.tone in ("bull", "bear"):
                streak = streak + 1 if (prev_tone == res.tone and prev_conf >= 85) else 1
            else:
                streak = 0
            prev_tone, prev_conf = res.tone, res.confidence

            d = 1 if res.tone == "bull" else (-1 if res.tone == "bear" else 0)
            if d != 0:
                records.append(
                    {
                        "coin": coin,
                        "t": t,
                        "band": score_band(res.confidence),
                        "dir_ret_15m": d * ((cl[t + step_15m] / c_now) - 1.0),
                        "dir_ret_30m": d * ((cl[t + step_30m] / c_now) - 1.0),
                        "dir_ret_60m": d * ((cl[t + step_60m] / c_now) - 1.0),
                    }
                )

            # Simulated 2-bar confirmed >=85 trade execution (evaluate against prior-bar peak)
            if pos == 0 and (t - last_t) >= 1 and res.confidence >= 85 and streak >= 2 and d != 0:
                pos = d
                ep = c_now * (1.0 + slip if d > 0 else 1.0 - slip)
                peak = ep
                entry_t = t
            elif pos == 1:
                if lo[t] <= ep * 0.988:
                    ex = ep * 0.988 * (1.0 - slip)
                    trade_returns_85.append((ex / ep - 1.0) - 2.0 * fee)
                    pos, last_t = 0, t
                elif peak >= ep * 1.018 and lo[t] <= peak * 0.994:
                    ex = peak * 0.994 * (1.0 - slip)
                    trade_returns_85.append((ex / ep - 1.0) - 2.0 * fee)
                    pos, last_t = 0, t
                elif (t - entry_t) >= step_15m and d == -1 and res.confidence >= 75:
                    ex = c_now * (1.0 - slip)
                    trade_returns_85.append((ex / ep - 1.0) - 2.0 * fee)
                    pos, last_t = 0, t
                else:
                    peak = max(peak, hi[t])
            elif pos == -1:
                if hi[t] >= ep * 1.012:
                    ex = ep * 1.012 * (1.0 + slip)
                    trade_returns_85.append((1.0 - ex / ep) - 2.0 * fee)
                    pos, last_t = 0, t
                elif peak <= ep * 0.982 and hi[t] >= peak * 1.006:
                    ex = peak * 1.006 * (1.0 + slip)
                    trade_returns_85.append((1.0 - ex / ep) - 2.0 * fee)
                    pos, last_t = 0, t
                elif (t - entry_t) >= step_15m and d == 1 and res.confidence >= 75:
                    ex = c_now * (1.0 + slip)
                    trade_returns_85.append((1.0 - ex / ep) - 2.0 * fee)
                    pos, last_t = 0, t
                else:
                    peak = min(peak, lo[t])

    oi_cov = (oi_valid_bars / oi_total_bars) if oi_total_bars > 0 else 0.0
    oi_label = f"YES ({oi_cov:.0%})" if oi_valid_bars > 0 else "NO (0%)"
    print(
        f"  Data fidelity: exact_taker_buy={'YES' if has_exact_tbr else 'NO (OHLCV CLV proxy)'}, "
        f"exact_OI={oi_label}"
    )
    df_rec = pd.DataFrame(records)
    if df_rec.empty:
        print("  No directional signals triggered.")
        return

    print(
        f"  {'Band':<8} | {'N':>5} | {'15mWR':>6} | {'Gross15m':>8} | "
        f"{'NetTaker':>8} | {'NetMaker':>8} | {'Net30mT':>8} | {'Net60mT':>8} | {'Verdict':<7}"
    )
    print("  " + "-" * 84)
    for band in SCORE_BAND_ORDER:
        sub = df_rec[df_rec["band"] == band]
        if sub.empty:
            continue
        n_b = len(sub)
        n_eff = _non_overlapping_count(sub, step_15m)
        r15 = sub["dir_ret_15m"].dropna()
        r30 = sub["dir_ret_30m"].dropna()
        r60 = sub["dir_ret_60m"].dropna()
        wr15 = float((r15 > 0.0).mean()) if not r15.empty else 0.0
        g15 = float(r15.mean()) if not r15.empty else 0.0
        nt15 = g15 - taker_rt
        nm15 = g15 - maker_rt
        nt30 = (float(r30.mean()) if not r30.empty else 0.0) - taker_rt
        nt60 = (float(r60.mean()) if not r60.empty else 0.0) - taker_rt
        verdict = "PASS" if (n_eff >= 30 and nt15 > 0.0) else ("LOW_N" if n_eff < 30 else "FAIL")
        print(
            f"  {band:<8} | {n_b:5d} | {wr15:5.1%} | {g15:+7.3%} | "
            f"{nt15:+7.3%} | {nm15:+7.3%} | {nt30:+7.3%} | {nt60:+7.3%} | {verdict:<7}"
        )

    if trade_returns_85:
        arr_t = np.array(trade_returns_85, dtype=float)
        cum = float(np.prod(1.0 + arr_t) - 1.0)
        wr = float((arr_t > 0).mean())
        print(
            f"  2-bar >=85 trade replay (-1.2% SL/+1.8%-0.6% TP): "
            f"N={len(arr_t)}, WR={wr:.1%}, Mean={arr_t.mean():+.3%}, Cum={cum:+.1%}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Whale Radar EV by score band net of costs.")
    parser.add_argument("--db", type=Path, default=Path("quant_history.db"))
    parser.add_argument("--taker-rt-bps", type=float, default=16.0)
    parser.add_argument("--maker-rt-bps", type=float, default=6.0)
    parser.add_argument("--fetch-5m", action="store_true", help="Fetch latest 5m Binance klines/OI")
    args = parser.parse_args()

    if args.fetch_5m:
        _fetch_recent_5m(COINS)

    audit_signal_ledger(args.db, args.taker_rt_bps, args.maker_rt_bps)

    print("\n=== B. HISTORICAL WHALE RADAR AUDIT BY SCORE BAND ===")
    bars_map, tf = _load_historical_bars()
    if not bars_map:
        print("  No cached 5m/15m parquet files found in data/raw/futures/.")
        return
    for dyn in (False, True):
        _evaluate_historical_mode(
            bars_map,
            tf,
            use_dynamic_threshold=dyn,
            taker_rt_bps=args.taker_rt_bps,
            maker_rt_bps=args.maker_rt_bps,
        )


if __name__ == "__main__":
    main()
