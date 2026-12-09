"""决策表：三个策略 × 资金量 × regime 的 3 年回测对比。

产出：
1. 三策略信号层全年 metrics（Sharpe / 年化 / MaxDD / 换手 / 成本拖累）。
2. cs-neutral 资金适配（$630 / $2000 / $5000 的腿数与集中度）。
3. 分 regime（BTC 趋势 vs 震荡）的组合 Sharpe。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from verify_cs_neutral_2025_oos import load_vision_dir  # noqa: E402

from quant.backtest.futures_engine import (  # noqa: E402
    FuturesBacktestConfig,
    run_futures_portfolio_backtest,
)
from quant.strategies.cs_neutral import (  # noqa: E402
    CSNeutralConfig,
    adapt_weights_for_capital,
    generate_cs_neutral_weights,
    resolve_cs_min_leg_notional,
)
from quant.strategies.futures_pro import (  # noqa: E402
    FuturesProConfig,
    generate_futures_pro_weights,
)
from quant.strategies.macro_trend import (  # noqa: E402
    MacroTrendConfig,
    generate_macro_trend_weights,
)

DIRS = {
    "2024": Path("data/raw/binance_vision_2024"),
    "2025": Path("data/raw/binance_vision_2025"),
    "2026": Path("data/raw/binance_vision"),
}

MAJORS = [
    "BTC", "ETH", "SOL", "BNB", "DOGE", "XRP", "AVAX", "ARB", "LINK", "SUI",
    "AAVE", "NEAR", "UNI", "LTC", "ADA", "APT", "OP", "DOT",
]

WARMUP = 504


def _sharpe(metrics) -> float:
    return float(metrics.sharpe_ratio)


def _annualized(metrics) -> float:
    # metrics.total_return is geometric over metrics.days calendar days
    days = float(metrics.days)
    tr = float(metrics.total_return)
    if days <= 0 or tr <= -1.0:
        return 0.0
    return (1.0 + tr) ** (365.0 / days) - 1.0


def load_all() -> tuple[dict, dict]:
    loaded = {k: load_vision_dir(p) for k, p in DIRS.items()}
    coins = sorted(set.intersection(*[set(c) for c, _, _, _ in loaded.values()]))
    ohlcv: dict[str, pd.DataFrame] = {}
    funding: dict[str, pd.Series] = {}
    for c in coins:
        dfs, fds = [], []
        for _, (_, _, v, f) in loaded.items():
            if c in v:
                dfs.append(v[c])
                fds.append(f[c])
        df = pd.concat(dfs).sort_index()
        df = df[~df.index.duplicated(keep="last")]
        ohlcv[c] = df
        funding[c] = pd.concat(fds).sort_index()
    return ohlcv, funding


def bt(ohlcv: dict, weights: pd.DataFrame, funding_map: dict | None = None) -> dict:
    cfg = FuturesBacktestConfig(initial_capital=10_000.0)
    res = run_futures_portfolio_backtest(
        ohlcv, weights, config=cfg, funding_map=funding_map
    )
    m = res.metrics
    return {
        "sharpe": round(float(m.sharpe_ratio), 2),
        "cagr": round(_annualized(m) * 100, 1),
        "maxdd": round(float(m.max_drawdown) * 100, 1),
        "turnover": round(float(m.total_turnover), 1),
        "cost_drag": round(float(m.total_cost_drag) * 100, 1),
        "funding": round(float(m.total_funding_pnl), 2),
        "calmar": round(float(m.calmar_ratio), 2),
    }


def regime_masks(ohlcv: dict) -> pd.Series:
    btc = ohlcv["BTC"]["close"]
    ret20 = btc.pct_change(20).abs()
    med = float(ret20.median())
    # 趋势 = |20日收益率| >= 中位数；震荡 = 低于中位数
    return ret20 >= med


def segment_sharpe(daily_ret: pd.Series, mask: pd.Series) -> float:
    seg = daily_ret[mask.reindex(daily_ret.index).fillna(False)]
    seg = seg.dropna()
    if len(seg) < 30 or float(seg.std()) <= 1e-12:
        return float("nan")
    return float(seg.mean() / seg.std() * np.sqrt(365.0))


def main() -> None:
    print("加载 3 年 vision 数据…")
    ohlcv, funding = load_all()
    coins = sorted(ohlcv.keys())
    majors = [c for c in MAJORS if c in ohlcv]
    print(f"交集币种 {len(coins)} 个, 主流 {len(majors)} 个, 时间 {ohlcv[coins[0]].index.min()} -> {ohlcv[coins[0]].index.max()}")

    # ---- 三策略信号层权重 ----
    print("\n计算权重…")
    cs_w = generate_cs_neutral_weights(
        ohlcv, CSNeutralConfig(), funding_map=funding
    ).iloc[WARMUP:]
    fp_w = generate_futures_pro_weights(
        {c: ohlcv[c] for c in majors}, FuturesProConfig()
    ).iloc[WARMUP:]
    mt_w = generate_macro_trend_weights(
        ohlcv, MacroTrendConfig()
    ).iloc[WARMUP:]

    print("\n=== 1. 三策略信号层全年表现（初始 $10k, 无资金裁剪） ===")
    print(f"{'策略':<16}{'Sharpe':>8}{'年化%':>8}{'MaxDD%':>8}{'Calmar':>8}{'换手/年':>8}{'成本拖累%':>10}{'资金费$':>8}")
    for name, w, oh in [
        ("cs-neutral", cs_w, ohlcv),
        ("futures-pro", fp_w, {c: ohlcv[c] for c in majors}),
        ("macro-trend", mt_w, ohlcv),
    ]:
        fm = funding if name == "cs-neutral" else None
        r = bt(oh, w, fm)
        print(f"{name:<16}{r['sharpe']:>8}{r['cagr']:>8}{r['maxdd']:>8}{r['calmar']:>8}{r['turnover']:>8}{r['cost_drag']:>10}{r['funding']:>8}")

    # ---- cs-neutral 资金适配 ----
    print("\n=== 2. cs-neutral 资金适配（最新权重, 44 币） ===")
    from quant.strategies.cs_neutral import compute_causal_beta_and_residuals

    rets = pd.DataFrame({c: ohlcv[c]["close"].pct_change() for c in coins})
    betas_df, _ = compute_causal_beta_and_residuals(rets, beta_win=168)
    last_betas = {c: float(betas_df[c].iloc[-1]) for c in coins}
    raw_row = {c: float(cs_w[c].iloc[-1]) for c in coins if abs(float(cs_w[c].iloc[-1])) > 1e-6}
    print(f"{'资金':>8}{'腿数':>6}{'单腿均值$':>10}{'单腿最大$':>10}{'净beta':>8}")
    for cap in (630, 2000, 5000, 10000):
        min_leg = resolve_cs_min_leg_notional(cap)
        row = adapt_weights_for_capital(
            raw_row, cap, betas=last_betas,
            min_leg_notional=min_leg, gross_target=1.0, max_single=0.08,
        )
        if not row:
            print(f"{cap:>8}{0:>6}{0.0:>10}{0.0:>10}{0.0:>8}")
            continue
        legs = [abs(w) * cap for w in row.values()]
        net_b = sum(w * last_betas.get(c, 1.0) for c, w in row.items())
        print(f"{cap:>8}{len(row):>6}{np.mean(legs):>10.1f}{np.max(legs):>10.1f}{net_b:>8.3f}")

    # ---- regime 分段 ----
    print("\n=== 3. 分 regime（BTC |20日收益率| 中位数分界）===")
    mask = regime_masks(ohlcv)
    print(f"趋势段 {int(mask.sum())} 根, 震荡段 {int((~mask).sum())} 根")
    print(f"{'策略':<16}{'趋势Sharpe':>12}{'震荡Sharpe':>12}{'全年Sharpe':>12}")
    for name, w in [("cs-neutral", cs_w), ("futures-pro", fp_w), ("macro-trend", mt_w)]:
        # 组合日收益（用权重矩阵 + 资产收益）
        closes = pd.DataFrame({c: ohlcv[c]["close"] for c in w.columns}).reindex(w.index)
        # 对齐：权重矩阵只含 w 里的币
        rets = closes.pct_change()
        port = (w.shift(1) * rets).sum(axis=1).iloc[WARMUP:]
        daily = port.resample("1D").sum()  # 1h 收益按日求和（近似）
        full = float(daily.mean() / daily.std() * np.sqrt(365.0)) if daily.std() > 1e-12 else 0.0
        m_daily = mask.resample("1D").last().reindex(daily.index)
        tr_sh = segment_sharpe(daily, m_daily.astype(bool))
        rg_sh = segment_sharpe(daily, (~m_daily.astype(bool)))
        print(f"{name:<16}{tr_sh:>12.2f}{rg_sh:>12.2f}{full:>12.2f}")


if __name__ == "__main__":
    main()
