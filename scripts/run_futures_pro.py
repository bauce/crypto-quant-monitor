"""Reproducible CLI audit for FuturesPro V5 across Taker/Maker fees and 8 vs 18 coins."""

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
COINS_8 = ["BTC", "ETH", "SOL", "BNB", "DOGE", "XRP", "AVAX", "ARB"]
COINS_18 = COINS_8 + ["LINK", "SUI", "AAVE", "NEAR", "UNI", "LTC", "ADA", "APT", "OP", "DOT"]


def _load_universe(coins: list[str]) -> dict[str, pd.DataFrame]:
    raw = {
        c: pd.read_parquet(DATA_DIR / f"binance_{c}_USDT_USDT_1h.parquet").sort_index()
        for c in coins
        if (DATA_DIR / f"binance_{c}_USDT_USDT_1h.parquet").exists()
    }
    if not raw:
        return {}
    start_ts = max(df.index[0] for df in raw.values())
    end_ts = min(df.index[-1] for df in raw.values())
    return {
        c: df[(df.index >= start_ts) & (df.index <= end_ts)].copy()
        for c, df in raw.items()
    }


def _walk_forward_5fold(
    ohlcv: dict[str, pd.DataFrame],
    strat_cfg: FuturesProConfig,
    bt_cfg: FuturesBacktestConfig,
) -> tuple[int, list[float], bool]:
    """Run 5 sequential out-of-sample folds (~2.4 months each, with 520h warmup lookback)."""
    ref_idx = next(iter(ohlcv.values())).index
    n = len(ref_idx)
    warmup = 520
    usable = n - warmup
    fold_len = usable // 5
    rets: list[float] = []
    any_liq = False
    for f in range(5):
        s_idx = max(0, warmup + f * fold_len - warmup)
        e_idx = n if f == 4 else warmup + (f + 1) * fold_len
        eval_start = ref_idx[warmup + f * fold_len]
        sub = {k: v.iloc[s_idx:e_idx].copy() for k, v in ohlcv.items()}
        w = generate_futures_pro_weights(sub, strat_cfg)
        sub_eval = {k: v[v.index >= eval_start].copy() for k, v in sub.items()}
        w_eval = w[w.index >= eval_start].copy()
        from quant.backtest.futures_engine import run_futures_portfolio_backtest

        res = run_futures_portfolio_backtest(sub_eval, w_eval, bt_cfg)
        rets.append(res.metrics.total_return)
        if res.metrics.liquidated:
            any_liq = True
    pos = sum(1 for r in rets if r > 0.0)
    return pos, rets, any_liq


def main() -> None:
    u8 = _load_universe(COINS_8)
    u18 = _load_universe(COINS_18)
    if not u8:
        raise FileNotFoundError(
            "No cached futures data found in data/raw/futures/. "
            "Run `uv run python scripts/fetch_futures_data.py` first."
        )

    print(f"Loaded 8-coin universe: {len(u8)} coins ({len(next(iter(u8.values())))} bars)")
    print(f"Loaded expanded universe: {len(u18)} coins ({len(next(iter(u18.values())))} bars)")

    strat_cfg = FuturesProConfig()  # Production FuturesPro V5 config
    audit8 = {k: v.iloc[:800] for k, v in u8.items()}
    assert verify_zero_lookahead(lambda d: generate_futures_pro_weights(d, strat_cfg), audit8)
    print("[PASS] Zero look-ahead audit verified on 8-coin universe")

    if len(u18) > len(u8):
        audit18 = {k: v.iloc[:800] for k, v in u18.items()}
        assert verify_zero_lookahead(lambda d: generate_futures_pro_weights(d, strat_cfg), audit18)
        print(f"[PASS] Zero look-ahead audit verified on {len(u18)}-coin universe")

    scenarios = [
        (
            "8-Coin  Taker (0.05% + 3.0bp)",
            u8,
            FuturesBacktestConfig(
                initial_capital=10_000.0,
                taker_fee=0.0005,
                slippage=0.0003,
                funding_rate_8h=0.0001,
                max_gross_leverage=10.0,
            ),
        ),
        (
            "8-Coin  Maker (0.02% + 0.5bp)",
            u8,
            FuturesBacktestConfig(
                initial_capital=10_000.0,
                taker_fee=0.0002,
                slippage=0.00005,
                funding_rate_8h=0.0001,
                max_gross_leverage=10.0,
            ),
        ),
        (
            "8-Coin  Blend 80/20 (0.026% + 1.0bp)",
            u8,
            FuturesBacktestConfig(
                initial_capital=10_000.0,
                taker_fee=0.00026,
                slippage=0.00010,
                funding_rate_8h=0.0001,
                max_gross_leverage=10.0,
            ),
        ),
    ]
    if len(u18) >= 15:
        n_exp = len(u18)
        scenarios.extend(
            [
                (
                    f"{n_exp}-Coin Taker (0.05% + 3.0bp)",
                    u18,
                    FuturesBacktestConfig(
                        initial_capital=10_000.0,
                        taker_fee=0.0005,
                        slippage=0.0003,
                        funding_rate_8h=0.0001,
                        max_gross_leverage=10.0,
                    ),
                ),
                (
                    f"{n_exp}-Coin Maker (0.02% + 0.5bp)",
                    u18,
                    FuturesBacktestConfig(
                        initial_capital=10_000.0,
                        taker_fee=0.0002,
                        slippage=0.00005,
                        funding_rate_8h=0.0001,
                        max_gross_leverage=10.0,
                    ),
                ),
                (
                    f"{n_exp}-Coin Blend 80/20 (0.026% + 1.0bp)",
                    u18,
                    FuturesBacktestConfig(
                        initial_capital=10_000.0,
                        taker_fee=0.00026,
                        slippage=0.00010,
                        funding_rate_8h=0.0001,
                        max_gross_leverage=10.0,
                    ),
                ),
            ]
        )

    header = (
        f"\n{'Scenario':<38} | {'Split':<4} | {'Geom/Day':>8} | {'TotRet':>8} | "
        f"{'Sharpe':>6} | {'MaxDD':>6} | {'Calmar':>6} | {'AvgLev':>6} | {'Cost':>6} | {'Liq':<3}"
    )
    print(header)
    print("-" * len(header))

    wf_summary: list[tuple[str, int, list[float], bool]] = []
    for label, univ, bt_cfg in scenarios:
        ref_idx = next(iter(univ.values())).index
        cut = ref_idx[int(len(ref_idx) * 0.60)]
        is_map = {k: v[v.index <= cut].copy() for k, v in univ.items()}
        oos_map = {k: v[v.index > cut].copy() for k, v in univ.items()}

        for split_name, data in (("IS", is_map), ("OOS", oos_map), ("FULL", univ)):
            res = run_futures_pro_backtest(data, strat_cfg, bt_cfg)
            m = res.metrics
            print(
                f"{label:<38} | {split_name:<4} | {m.geom_daily_return:>7.2%} | "
                f"{m.total_return:>7.1%} | {m.sharpe_ratio:>6.2f} | {m.max_drawdown:>5.1%} | "
                f"{m.calmar_ratio:>6.2f} | {m.avg_gross_leverage:>5.2f}x | "
                f"{m.total_cost_drag:>5.1%} | {'YES' if m.liquidated else 'NO':<3}"
            )
        pos, fold_rets, any_liq = _walk_forward_5fold(univ, strat_cfg, bt_cfg)
        wf_summary.append((label, pos, fold_rets, any_liq))
        print("-" * len(header))

    print("\n5-Fold Walk-Forward Out-of-Sample Summary:")
    for label, pos, fold_rets, any_liq in wf_summary:
        folds_str = " / ".join(f"{r:+.1%}" for r in fold_rets)
        liq_str = "YES" if any_liq else "NO"
        print(f"  {label:<38} -> {pos}/5 positive | [{folds_str}] | Liq={liq_str}")


if __name__ == "__main__":
    main()
