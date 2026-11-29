"""Benchmark & zero-lookahead audit of Futures alphas on real Binance USDT-M data."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd

from quant.backtest.futures_engine import (
    FuturesBacktestConfig,
    run_futures_portfolio_backtest,
    verify_zero_lookahead,
)
from quant.strategies.futures_alphas import (
    alpha_adaptive_ensemble,
    alpha_regime_ema_ribbon,
    alpha_short_term_reversal,
    alpha_tsmom_breakout,
    alpha_xsec_momentum,
)

DATA_DIR = Path("data/raw/futures")
SYMBOLS_1H = ["BTC", "ETH", "SOL", "BNB", "DOGE", "XRP", "AVAX", "ARB"]


def load_futures_universe(timeframe: str = "1h") -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for coin in SYMBOLS_1H:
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


def main() -> None:
    ohlcv = load_futures_universe("1h")
    print(f"Loaded {len(ohlcv)} Binance USDT-M Futures 1h contracts:")
    ref = next(iter(ohlcv.values()))
    print(f"Full span: {ref.index[0]} -> {ref.index[-1]} ({len(ref)} bars)\n")

    is_map, oos_map = split_is_oos(ohlcv, is_ratio=0.60)
    is_ref, oos_ref = next(iter(is_map.values())), next(iter(oos_map.values()))
    print(f"IS  span: {is_ref.index[0]} -> {is_ref.index[-1]} ({len(is_ref)} bars)")
    print(f"OOS span: {oos_ref.index[0]} -> {oos_ref.index[-1]} ({len(oos_ref)} bars)\n")

    strategies: dict[str, Callable[[dict[str, pd.DataFrame]], pd.DataFrame]] = {
        "1. TSMOM+Breakout (3x)": lambda d: alpha_tsmom_breakout(d, target_gross_leverage=3.0),
        "2. XSec Long/Short (3x)": lambda d: alpha_xsec_momentum(d, target_gross_leverage=3.0),
        "3. EMA Ribbon+ER (3x)": lambda d: alpha_regime_ema_ribbon(d, target_gross_leverage=3.0),
        "4. Short Reversal (2x)": lambda d: alpha_short_term_reversal(d, target_gross_leverage=2.0),
        "5. Ensemble Fixed (3x)": lambda d: alpha_adaptive_ensemble(d, target_gross_leverage=3.0),
        "6. Ensemble Fixed (6x)": lambda d: alpha_adaptive_ensemble(d, target_gross_leverage=6.0),
        "7. Ensemble VolTgt (6%)": lambda d: alpha_adaptive_ensemble(
            d, vol_target_daily=0.06, max_gross_cap=8.0
        ),
    }

    cfg = FuturesBacktestConfig(
        initial_capital=10_000.0,
        taker_fee=0.0004,
        slippage=0.0002,
        funding_rate_8h=0.0001,
        max_gross_leverage=10.0,
    )

    print("Running strict zero-lookahead causality audit on all strategies...")
    audit_slice = {k: v.iloc[:600] for k, v in is_map.items()}
    for name, fn in strategies.items():
        verify_zero_lookahead(fn, audit_slice)
        print(f"  [PASS] Zero look-ahead verified: {name}")

    header = (
        f"\n{'Strategy':<25} | {'Split':<3} | {'Geom/Day':>8} | {'Mean/Day':>8} | "
        f"{'TotRet':>9} | {'Sharpe':>6} | {'MaxDD':>7} | {'Days>=2%':>8} | {'Liq':<3}"
    )
    print(header)
    print("-" * len(header))

    for name, fn in strategies.items():
        for split_name, data in (("IS", is_map), ("OOS", oos_map)):
            w = fn(data)
            res = run_futures_portfolio_backtest(data, w, cfg)
            m = res.metrics
            print(
                f"{name:<25} | {split_name:<3} | {m.geom_daily_return:>7.2%} | "
                f"{m.mean_daily_return:>7.2%} | {m.total_return:>8.1%} | "
                f"{m.sharpe_ratio:>6.2f} | {m.max_drawdown:>6.1%} | "
                f"{m.pct_days_gt_2pct:>7.1%} | {'YES' if m.liquidated else 'NO':<3}"
            )
        print("-" * len(header))


if __name__ == "__main__":
    main()
