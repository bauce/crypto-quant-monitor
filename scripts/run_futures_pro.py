"""Reproducible CLI audit for FuturesPro on cached Binance USDT-M Perpetual Futures data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from quant.backtest.futures_engine import (
    FuturesBacktestConfig,
    verify_zero_lookahead,
)
from quant.strategies.futures_pro import (
    FuturesProConfig,
    generate_futures_pro_weights,
    run_futures_pro_backtest,
)

DATA_DIR = Path("data/raw/futures")
COINS = ["BTC", "ETH", "SOL", "BNB", "DOGE", "XRP", "AVAX", "ARB"]


def main() -> None:
    ohlcv = {
        c: pd.read_parquet(DATA_DIR / f"binance_{c}_USDT_USDT_1h.parquet").sort_index()
        for c in COINS
        if (DATA_DIR / f"binance_{c}_USDT_USDT_1h.parquet").exists()
    }
    if not ohlcv:
        raise FileNotFoundError(
            "No cached futures data found in data/raw/futures/. "
            "Run `uv run python scripts/fetch_futures_data.py` first."
        )

    ref_idx = next(iter(ohlcv.values())).index
    cut = ref_idx[int(len(ref_idx) * 0.60)]
    is_map = {k: v[v.index <= cut].copy() for k, v in ohlcv.items()}
    oos_map = {k: v[v.index > cut].copy() for k, v in ohlcv.items()}

    profiles = {
        "FuturesPro Steady (Vol 2.5%, Max 3x, DD-Guard)": FuturesProConfig(
            target_daily_vol=0.025,
            max_gross_leverage=3.0,
            max_single_weight=0.8,
            use_dd_throttle=True,
        ),
        "FuturesPro Optimal (Vol 3.5%, Max 4x)": FuturesProConfig(
            target_daily_vol=0.035,
            max_gross_leverage=4.0,
            max_single_weight=1.0,
            use_dd_throttle=False,
        ),
    }

    bt_cfg = FuturesBacktestConfig(
        initial_capital=10_000.0,
        taker_fee=0.0004,
        slippage=0.0002,
        funding_rate_8h=0.0001,
        max_gross_leverage=10.0,
    )

    audit_slice = {k: v.iloc[:800] for k, v in is_map.items()}
    for name, cfg in profiles.items():
        verify_zero_lookahead(lambda d, c=cfg: generate_futures_pro_weights(d, c), audit_slice)
        print(f"[PASS] Zero look-ahead audit verified: {name}")

    print(
        f"\n{'Profile':<46} | {'Split':<4} | {'Geom/Day':>8} | {'Mean/Day':>8} | "
        f"{'TotRet':>8} | {'Sharpe':>6} | {'MaxDD':>7} | {'AvgLev':>6} | {'Liq':<3}"
    )
    print("-" * 116)
    for name, cfg in profiles.items():
        for split_name, data in (("IS", is_map), ("OOS", oos_map), ("FULL", ohlcv)):
            res = run_futures_pro_backtest(data, cfg, bt_cfg)
            m = res.metrics
            print(
                f"{name:<46} | {split_name:<4} | {m.geom_daily_return:>7.2%} | "
                f"{m.mean_daily_return:>7.2%} | {m.total_return:>7.1%} | "
                f"{m.sharpe_ratio:>6.2f} | {m.max_drawdown:>6.1%} | "
                f"{m.avg_gross_leverage:>5.2f}x | {'YES' if m.liquidated else 'NO':<3}"
            )
        print("-" * 116)


if __name__ == "__main__":
    main()
