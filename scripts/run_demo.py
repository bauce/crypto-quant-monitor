"""CLI demo script for running Grid & Pairs Trading backtests (offline or live ccxt data)."""

from __future__ import annotations

import argparse

from quant.backtest.metrics import format_metrics_table
from quant.config import QuantConfig
from quant.data.fetcher import (
    fetch_ohlcv_ccxt,
    generate_synthetic_cointegrated_pair,
    generate_synthetic_range_ohlcv,
)
from quant.strategies.breakout import BreakoutConfig, run_breakout_backtest
from quant.strategies.funding_arb import (
    FundingArbConfig,
    generate_synthetic_funding_rates,
    run_funding_arb_backtest,
)
from quant.strategies.grid import GridConfig, run_grid_backtest
from quant.strategies.mean_reversion import MeanReversionConfig, run_mean_reversion_backtest
from quant.strategies.momentum import TrendConfig, run_trend_backtest
from quant.strategies.pairs import PairsConfig, run_pairs_backtest
from quant.strategies.rotation import (
    RotationConfig,
    generate_synthetic_multi_asset_prices,
    run_rotation_backtest,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 Crypto quant strategy demos.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--offline",
        action="store_true",
        help="Use synthetic data (works without internet or exchange access).",
    )
    mode_group.add_argument(
        "--live-data",
        action="store_true",
        help="Fetch historical 1h OHLCV via ccxt (cached to data/raw/).",
    )
    parser.add_argument("--exchange", default="binance", help="ccxt exchange id (default: binance)")
    parser.add_argument("--proxy", default=None, help="Optional HTTP/HTTPS proxy URL")
    args = parser.parse_args()

    use_live = args.live_data
    cfg = QuantConfig()
    cfg.exchange.exchange_id = args.exchange
    cfg.exchange.proxy = args.proxy

    if use_live:
        print(f"Fetching live historical data from {cfg.exchange.exchange_id} via ccxt...")
        eth_df = fetch_ohlcv_ccxt(
            "ETH/USDT",
            timeframe="1h",
            max_bars=2000,
            data_dir=cfg.data_dir,
            exchange_cfg=cfg.exchange,
        )
        btc_df = fetch_ohlcv_ccxt(
            "BTC/USDT",
            timeframe="1h",
            max_bars=2000,
            data_dir=cfg.data_dir,
            exchange_cfg=cfg.exchange,
        )
        grid_ohlcv = eth_df
        pair_a, pair_b = eth_df["close"], btc_df["close"]
        p_min = float(grid_ohlcv["close"].quantile(0.05))
        p_max = float(grid_ohlcv["close"].quantile(0.95))
    else:
        print("Running in --offline mode with synthetic Crypto 1h data...")
        grid_ohlcv = generate_synthetic_range_ohlcv(n_bars=2000, base_price=3000.0)
        pair_a, pair_b = generate_synthetic_cointegrated_pair(n_bars=2000)
        p_min, p_max = 2600.0, 3400.0

    # 1. Arithmetic & Geometric Grid comparison
    arith_res = run_grid_backtest(
        grid_ohlcv,
        GridConfig(
            lower_price=p_min,
            upper_price=p_max,
            num_grids=20,
            mode="arithmetic",
            maker_fee=cfg.fees.maker_fee,
        ),
    )
    geom_res = run_grid_backtest(
        grid_ohlcv,
        GridConfig(
            lower_price=p_min,
            upper_price=p_max,
            num_grids=20,
            mode="geometric",
            maker_fee=cfg.fees.maker_fee,
        ),
    )

    # 2. Rolling Z-Score Pairs Trading
    pairs_res = run_pairs_backtest(
        pair_a,
        pair_b,
        PairsConfig(
            lookback=120,
            entry_z=2.0,
            exit_z=0.5,
            stop_z=4.0,
            taker_fee=cfg.fees.taker_fee,
            slippage=cfg.fees.slippage,
        ),
    )

    # 3. Cash-and-Carry Funding Rate Arbitrage
    funding_rates = generate_synthetic_funding_rates(n_periods=1095)
    funding_res = run_funding_arb_backtest(
        funding_rates,
        FundingArbConfig(taker_fee=cfg.fees.taker_fee, slippage=cfg.fees.slippage),
    )

    # 4. Bollinger + RSI Mean Reversion
    mr_res = run_mean_reversion_backtest(
        grid_ohlcv,
        MeanReversionConfig(taker_fee=cfg.fees.taker_fee, slippage=cfg.fees.slippage),
    )

    # 5. Dual-EMA + ATR Trend Following
    trend_res = run_trend_backtest(
        grid_ohlcv,
        TrendConfig(taker_fee=cfg.fees.taker_fee, slippage=cfg.fees.slippage),
    )

    # 6. Aggressive Channel + Momentum Breakout
    breakout_res = run_breakout_backtest(
        grid_ohlcv,
        BreakoutConfig(taker_fee=cfg.fees.taker_fee, slippage=cfg.fees.slippage),
    )

    # 7. Aggressive Cross-Sectional Market Leader Rotation
    multi_prices = generate_synthetic_multi_asset_prices(n_bars=2000)
    rotation_res = run_rotation_backtest(
        multi_prices,
        RotationConfig(taker_fee=cfg.fees.taker_fee, slippage=cfg.fees.slippage),
    )

    coint = pairs_res.cointegration
    print(
        f"\nPairs Cointegration Check: t-stat={coint.t_stat:.3f}, "
        f"p-value={coint.p_value:.4f}, cointegrated={coint.is_cointegrated}, "
        f"hedge_ratio={coint.hedge_ratio:.3f}\n"
    )
    print(
        format_metrics_table(
            {
                "Leader Rotation [Agg]": rotation_res.metrics,
                "Channel Breakout [Agg]": breakout_res.metrics,
                "Grid (Arithmetic)": arith_res.metrics,
                "Grid (Geometric)": geom_res.metrics,
                "Pairs (Rolling Z-Score)": pairs_res.metrics,
                "Funding Rate Arb": funding_res.metrics,
                "Bollinger+RSI Reversion": mr_res.metrics,
                "Dual-EMA+ATR Trend": trend_res.metrics,
            }
        )
    )


if __name__ == "__main__":
    main()
