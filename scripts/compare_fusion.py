"""Fusion V1 vs FuturesPro V5 comparison + ablation on real Binance USDT-M data.

Run it with real 1h futures data cached in ``data/raw/futures`` (fetch first with
``uv run python scripts/fetch_futures_data.py``).

Example:
    uv run python scripts/compare_fusion.py
    uv run python scripts/compare_fusion.py --is-ratio 0.7 --audit
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from quant.backtest.futures_engine import (
    FuturesBacktestConfig,
    run_futures_portfolio_backtest,
    verify_zero_lookahead,
)
from quant.strategies.fusion import FusionConfig, generate_fusion_weights
from quant.strategies.futures_pro import FuturesProConfig, generate_futures_pro_weights

DATA_DIR = Path("data/raw/futures")
SYMBOLS_1H = [
    "BTC", "ETH", "SOL", "BNB", "DOGE", "XRP", "AVAX", "ARB",
    "LINK", "SUI", "AAVE", "NEAR", "UNI", "LTC", "ADA", "APT", "OP", "DOT",
]

# (label, metric attribute, column width, kind)
_COLUMNS = [
    ("TotalRet", "total_return", 9, "pct"),
    ("Sharpe", "sharpe_ratio", 7, "f2"),
    ("Sortino", "sortino_ratio", 7, "f2"),
    ("MaxDD", "max_drawdown", 7, "pct"),
    ("Calmar", "calmar_ratio", 7, "f2"),
    ("AvgLev", "avg_gross_leverage", 7, "f2"),
    ("CostDrag", "total_cost_drag", 8, "pct"),
    ("Liq", "liquidated", 3, "bool"),
]


def _fmt(metric: object, kind: str) -> str:
    if kind == "bool":
        return "YES" if metric else "NO"
    if kind == "pct":
        return f"{float(metric):.1%}"
    return f"{float(metric):.2f}"


def load_futures_universe(
    timeframe: str = "1h", max_coins: int | None = None
) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for coin in SYMBOLS_1H:
        if max_coins is not None and len(out) >= max_coins:
            break
        path = DATA_DIR / f"binance_{coin}_USDT_USDT_{timeframe}.parquet"
        if path.exists():
            df = pd.read_parquet(path)
            df.index = pd.to_datetime(df.index, utc=True)
            out[coin] = df.sort_index()
    return out


def split_is_oos(
    ohlcv_map: dict[str, pd.DataFrame], is_ratio: float = 0.60
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    ref_idx = next(iter(ohlcv_map.values())).index
    cut = ref_idx[int(len(ref_idx) * is_ratio)]
    is_map = {k: v[v.index <= cut].copy() for k, v in ohlcv_map.items()}
    oos_map = {k: v[v.index > cut].copy() for k, v in ohlcv_map.items()}
    return is_map, oos_map


def _fusion(**overrides: object) -> Callable[[dict[str, pd.DataFrame]], pd.DataFrame]:
    return lambda d: generate_fusion_weights(d, FusionConfig(**overrides))


def build_variants() -> list[tuple[str, Callable[[dict[str, pd.DataFrame]], pd.DataFrame]]]:
    return [
        ("FuturesPro V5", lambda d: generate_futures_pro_weights(d, FuturesProConfig())),
        ("Fusion V1 (default)", _fusion()),
        ("Fusion (ema trend)", _fusion(trend_source="ema_momentum")),
        ("Fusion +dynamic", _fusion(use_dynamic_weights=True)),
        ("Fusion +regime", _fusion(use_regime_filter=True)),
        ("Fusion -forecast", _fusion(w_forecast=0.0)),
        ("Fusion -reversal", _fusion(w_reversal=0.0)),
        ("Fusion -whale", _fusion(w_whale=0.0)),
        ("Fusion trend-only", _fusion(
            w_trend=1.0, w_reversal=0.0, w_forecast=0.0, w_whale=0.0,
        )),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeframe", default="1h")
    parser.add_argument("--is-ratio", type=float, default=0.60)
    parser.add_argument(
        "--max-coins", type=int, default=None, help="Limit universe size for speed."
    )
    parser.add_argument("--fee", type=float, default=0.0004, help="Taker fee (default 0.04%).")
    parser.add_argument("--slippage", type=float, default=0.0002, help="Per-leg slippage.")
    parser.add_argument("--audit", action="store_true", help="Run zero-lookahead audit first.")
    args = parser.parse_args()

    ohlcv = load_futures_universe(args.timeframe, args.max_coins)
    if not ohlcv:
        print("No cached futures data. Run `uv run python scripts/fetch_futures_data.py` first.")
        return

    ref = next(iter(ohlcv.values()))
    print(f"Universe: {len(ohlcv)} Binance USDT-M Futures {args.timeframe} contracts")
    print(f"Span: {ref.index[0]} -> {ref.index[-1]} ({len(ref)} bars)\n")

    is_map, oos_map = split_is_oos(ohlcv, args.is_ratio)
    is_ref = next(iter(is_map.values()))
    oos_ref = next(iter(oos_map.values()))
    print(f"IS  : {is_ref.index[0]} -> {is_ref.index[-1]} ({len(is_ref)} bars)")
    print(f"OOS : {oos_ref.index[0]} -> {oos_ref.index[-1]} ({len(oos_ref)} bars)\n")

    backtest_cfg = FuturesBacktestConfig(
        initial_capital=10_000.0,
        taker_fee=args.fee,
        slippage=args.slippage,
        funding_rate_8h=0.0001,
        max_gross_leverage=10.0,
    )

    variants = build_variants()

    if args.audit:
        print("Zero-lookahead causality audit...")
        audit_slice = {k: v.iloc[:600] for k, v in is_map.items()}
        for name, fn in variants:
            verify_zero_lookahead(fn, audit_slice)
            print(f"  [PASS] {name}")
        print()

    header = f"{'Strategy':<22} | " + " | ".join(
        f"{label:>{width}}" for label, _, width, _ in _COLUMNS
    )
    for split_name, data in (("IS", is_map), ("OOS", oos_map)):
        print(f"=== {split_name} ===")
        print(header)
        print("-" * len(header))
        for name, fn in variants:
            try:
                w = fn(data)
                res = run_futures_portfolio_backtest(data, w, backtest_cfg)
            except Exception as exc:  # noqa: BLE001
                print(f"{name:<22} | ERROR: {exc}")
                continue
            cells = [f"{name:<22}"]
            for _, attr, width, kind in _COLUMNS:
                cells.append(f"{_fmt(getattr(res.metrics, attr), kind):>{width}}")
            print(" | ".join(cells))
        print()


if __name__ == "__main__":
    main()
