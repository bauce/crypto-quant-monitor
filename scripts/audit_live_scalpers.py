"""Bar-level mirrors of the 3 live dashboard scalpers, run through the strict engine.

Replicates `ema-cross-btc` / `breakout-sol` / `breakout-btc` from
`quant.web.live_engine` as strictly causal OHLCV-bar signal generators and
backtests them with the same multi-asset fidelity engine used by FuturesPro
(taker fees, slippage, latency, realized funding, exchange constraints, and
optional intrabar stop-touch).

Approximation notes (tick -> bar):
- Live decides on ~1.5s REST ticks; the mirror decides at bar close.
- The live 60s re-entry cooldown becomes 1 bar (conservative block).
- Trailing peaks are ratcheted with each bar's high/low AFTER the prior stop is
  tested, so no bar ever profits from an unknowable within-bar tick ordering.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from quant.backtest.futures_engine import (
    FuturesBacktestConfig,
    FuturesSymbolConstraints,
    run_futures_portfolio_backtest,
    verify_extension_invariance,
    verify_zero_lookahead,
)

DATA_DIR = Path("data/raw/futures")
WARMUP = 120
LIVE_LEV = 2.85  # allocated_capital * 0.95 * leverage(3) in live_engine


@dataclass(frozen=True)
class MirrorSpec:
    id: str
    name: str
    coin: str
    kind: str  # "cross" | "breakout"
    lev: float = LIVE_LEV
    # cross
    sep_min: float = 0.0010
    sep_exit: float = 0.0025  # hysteresis to flip against an open position
    stop_pct: float = 0.012
    confirm_bars: int = 1  # mirror of the live 90s debounce (>=1 bar persistence)
    # breakout
    window: int = 24
    roc_lag: int = 10
    roc_min: float = 0.0030
    trail_pct: float = 0.0055
    width_min: float = 0.0020
    cooldown_bars: int = 1


SPECS = [
    MirrorSpec(
        "ema-cross-btc",
        "BTC 金叉/死叉 (EMA7/25+MACD, 事件制防抖: 止损1.2%/冷却/迟滞)",
        "BTC",
        "cross",
    ),
    MirrorSpec(
        "breakout-sol", "SOL 秒级动量突破 (roc 0.30%, 移动止盈0.55%)", "SOL", "breakout",
        roc_min=0.0030, trail_pct=0.0055,
    ),
    MirrorSpec(
        "breakout-btc", "BTC 极速通道突破 (roc 0.25%, 移动止盈0.45%)", "BTC", "breakout",
        roc_min=0.0025, trail_pct=0.0045,
    ),
]


def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()


def build_cross(
    df: pd.DataFrame, spec: MirrorSpec, intrabar: bool
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mirror of the anti-churn `_eval_ema_cross`: one trade per confirmed cross
    event (streak must persist `confirm_bars`), flip needs `sep_exit` hysteresis,
    stop-out blocks re-entry for `cooldown_bars` and never flips in the same tick."""
    closes = df["close"]
    n = len(df)
    e7 = _ema(closes, 7)
    e25 = _ema(closes, 25)
    macd = _ema(closes, 12) - _ema(closes, 26)
    hist = macd - _ema(macd, 9)
    sep = ((e7 - e25).abs() / closes).to_numpy(dtype=float)
    hv = hist.to_numpy(dtype=float)
    up = (e7 > e25).to_numpy()
    dn = (e7 < e25).to_numpy()
    bull = up & (hv > 0) & (sep >= spec.sep_min)
    bear = dn & (hv < 0) & (sep >= spec.sep_min)
    # Flip hysteresis reuses the same up/down+hist state at the wider sep_exit
    # gate (see `flip_side == state` in the loop below).

    cl = closes.to_numpy(dtype=float)
    lo = df["low"].to_numpy(dtype=float)
    hi = df["high"].to_numpy(dtype=float)

    w = np.zeros(n)
    sl = np.full(n + 1, np.nan)
    ss = np.full(n + 1, np.nan)
    pos, entry = 0, 0.0
    state, run, fired = 0, 0, False
    blocked_until = -1

    for t in range(n):
        raw_t = 1 if bull[t] else -1 if bear[t] else 0
        if raw_t != state:
            state, run, fired = raw_t, 1 if raw_t != 0 else 0, False
        elif raw_t != 0:
            run += 1
        if t >= WARMUP:
            stopped = (
                pos > 0
                and np.isfinite(sl[t])
                and (lo[t] <= sl[t] if intrabar else cl[t] <= sl[t])
            ) or (
                pos < 0
                and np.isfinite(ss[t])
                and (hi[t] >= ss[t] if intrabar else cl[t] >= ss[t])
            )
            event = state != 0 and not fired and run > spec.confirm_bars
            flip_side = -pos if sep[t] >= spec.sep_exit else 0
            if stopped:
                pos, entry = 0, 0.0
                blocked_until = t + spec.cooldown_bars
            elif pos != 0 and flip_side == state:
                if event and t >= blocked_until:
                    pos, entry = state, cl[t]
                    fired = True
                else:
                    pos = 0
            elif pos == 0 and event and t >= blocked_until:
                pos, entry = state, cl[t]
                fired = True
        w[t] = pos * spec.lev
        if pos > 0:
            sl[t + 1] = entry * (1.0 - spec.stop_pct)
        elif pos < 0:
            ss[t + 1] = entry * (1.0 + spec.stop_pct)

    weights = pd.DataFrame(w, index=df.index, columns=[spec.coin])
    stops = pd.DataFrame({"long": sl[:n], "short": ss[:n]}, index=df.index)
    return weights, stops


def build_breakout(
    df: pd.DataFrame, spec: MirrorSpec, intrabar: bool
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mirror of `_eval_breakout`: Donchian break + ROC gate, trailing peak stop."""
    closes = df["close"]
    n = len(df)
    hi_prior = closes.shift(1).rolling(spec.window).max()
    lo_prior = closes.shift(1).rolling(spec.window).min()
    roc = closes / closes.shift(spec.roc_lag) - 1.0
    width = (hi_prior - lo_prior) / closes
    vol_ready = (width >= spec.width_min) | (roc.abs() >= spec.roc_min * 1.2)

    cl = closes.to_numpy(dtype=float)
    lo = df["low"].to_numpy(dtype=float)
    hi = df["high"].to_numpy(dtype=float)
    hp = hi_prior.to_numpy(dtype=float)
    lp = lo_prior.to_numpy(dtype=float)
    rc = roc.to_numpy(dtype=float)
    vr = vol_ready.to_numpy()

    w = np.zeros(n)
    sl = np.full(n + 1, np.nan)
    ss = np.full(n + 1, np.nan)
    pos, peak = 0, 0.0
    blocked_until = -1

    for t in range(1, n):
        stopped = (
            pos > 0
            and np.isfinite(sl[t])
            and (lo[t] <= sl[t] if intrabar else cl[t] <= sl[t])
        ) or (
            pos < 0
            and np.isfinite(ss[t])
            and (hi[t] >= ss[t] if intrabar else cl[t] >= ss[t])
        )
        if stopped:
            pos, peak = 0, 0.0
            blocked_until = t + spec.cooldown_bars
        elif pos > 0:
            if cl[t] <= peak * (1.0 - spec.trail_pct):
                pos, peak = 0, 0.0
                blocked_until = t + spec.cooldown_bars
            else:
                peak = max(peak, hi[t])
        elif pos < 0:
            if cl[t] >= peak * (1.0 + spec.trail_pct):
                pos, peak = 0, 0.0
                blocked_until = t + spec.cooldown_bars
            else:
                peak = min(peak, lo[t])

        if pos == 0 and t >= WARMUP and t >= blocked_until and vr[t]:
            if np.isfinite(hp[t]) and cl[t] > hp[t] and rc[t] >= spec.roc_min:
                pos, peak = 1, cl[t]
            elif np.isfinite(lp[t]) and cl[t] < lp[t] and rc[t] <= -spec.roc_min:
                pos, peak = -1, cl[t]

        w[t] = pos * spec.lev
        if pos > 0:
            sl[t + 1] = peak * (1.0 - spec.trail_pct)
        elif pos < 0:
            ss[t + 1] = peak * (1.0 + spec.trail_pct)

    weights = pd.DataFrame(w, index=df.index, columns=[spec.coin])
    stops = pd.DataFrame({"long": sl[:n], "short": ss[:n]}, index=df.index)
    return weights, stops


def build_signals(
    df: pd.DataFrame, spec: MirrorSpec, intrabar: bool
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if spec.kind == "cross":
        return build_cross(df, spec, intrabar)
    return build_breakout(df, spec, intrabar)


def _load_bars(coin: str, timeframe: str) -> pd.DataFrame | None:
    path = DATA_DIR / f"binance_{coin}_USDT_USDT_{timeframe}.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path).sort_index()
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def _load_funding(coin: str) -> pd.Series | None:
    path = DATA_DIR / f"binance_{coin}_USDT_USDT_funding.parquet"
    if not path.exists():
        return None
    s = pd.read_parquet(path)["rate"].sort_index()
    s.index = pd.to_datetime(s.index, utc=True).floor("h")
    return s.groupby(level=0).mean()


def _load_constraints(coin: str) -> dict[str, FuturesSymbolConstraints] | None:
    path = DATA_DIR / "binance_usdtm_constraints.json"
    if not path.exists():
        return None
    entry = json.loads(path.read_text()).get(coin)
    if not entry:
        return None
    step = float(entry.get("step_size") or 0.0)
    return {
        coin: FuturesSymbolConstraints(
            min_notional=float(entry.get("min_notional") or 5.0),
            step_size=step if step > 0 else None,
            max_leverage=float(entry.get("max_leverage") or 20.0),
        )
    }


BT_REAL = FuturesBacktestConfig(
    initial_capital=10_000.0,
    taker_fee=0.0005,
    slippage=0.0003,
    alt_slippage_mult=1.6,
    vol_slippage_k=0.5,
    execution_delay_bps=1.0,
    funding_rate_8h=0.0001,
    dynamic_funding=False,
)
BT_ZERO = FuturesBacktestConfig(
    initial_capital=10_000.0,
    taker_fee=0.0,
    slippage=0.0,
    alt_slippage_mult=1.0,
    vol_slippage_k=0.0,
    execution_delay_bps=0.0,
    funding_rate_8h=0.0,
    dynamic_funding=False,
)


def _trade_stats(res) -> tuple[int, float, float]:
    """Round-trip count, net win rate, profit factor from the executed ledger."""
    w = res.weights.iloc[:, 0].to_numpy(dtype=float)
    eq = res.equity_curve.to_numpy(dtype=float)
    n = len(w)
    rets: list[float] = []
    i = 0
    while i < n:
        if abs(w[i]) > 1e-12:
            e = i
            sgn = np.sign(w[i])
            j = i + 1
            while j < n and abs(w[j]) > 1e-12 and np.sign(w[j]) == sgn:
                j += 1
            x = min(j, n - 1)
            rets.append(eq[x] / eq[e] - 1.0)
            i = j
        else:
            i += 1
    if not rets:
        return 0, 0.0, 0.0
    arr = np.array(rets)
    wins = arr[arr > 0.0]
    losses = arr[arr <= 0.0]
    wr = float(len(wins)) / float(len(arr))
    pf = (
        float(wins.sum()) / float(abs(losses.sum())) if len(losses) and losses.sum() != 0 else 99.99
    )
    return len(arr), wr, pf


def _fmt(label: str, res) -> str:
    m = res.metrics
    n_tr, wr, pf = _trade_stats(res)
    return (
        f"  {label:<34} | Ret {m.total_return:+7.1%} Sh {m.sharpe_ratio:5.2f} "
        f"DD {m.max_drawdown:5.1%} TO {m.total_turnover:6.1f}x "
        f"| N {n_tr:4d} WR {wr:5.1%} PF {pf:5.2f} "
        f"| Fund {m.total_funding_pnl:+.2%} Stops {m.total_stop_exits}"
    )


def audit_mirror(spec: MirrorSpec, tf: str, months: str) -> None:
    df = _load_bars(spec.coin, tf)
    if df is None or len(df) < WARMUP + 50:
        print(f"  [SKIP] {spec.id} {tf}: no bars cached")
        return
    assert verify_zero_lookahead(
        lambda d: build_signals(d[spec.coin], spec, True)[0], {spec.coin: df.iloc[:800]}
    )
    assert verify_extension_invariance(
        lambda d: build_signals(d[spec.coin], spec, True)[0], {spec.coin: df}
    )
    funding = _load_funding(spec.coin)
    constraints = _load_constraints(spec.coin)
    fmap = {spec.coin: funding} if funding is not None else None

    print(f"\n{spec.name} — {tf} bars, {months} (causality audits PASS)")

    w0, _ = build_signals(df, spec, intrabar=False)
    res_raw = run_futures_portfolio_backtest({spec.coin: df}, w0, BT_ZERO)
    print(_fmt("raw edge (zero costs)", res_raw))

    wc, sc = build_signals(df, spec, intrabar=False)
    res_close = run_futures_portfolio_backtest(
        {spec.coin: df}, wc, BT_REAL,
        funding_map=fmap, constraints=constraints,
    )
    print(_fmt("real costs, close-only exits", res_close))

    wf, sf = build_signals(df, spec, intrabar=True)
    res_live = run_futures_portfolio_backtest(
        {spec.coin: df}, wf, BT_REAL,
        funding_map=fmap, stop_levels={spec.coin: sf}, constraints=constraints,
    )
    print(_fmt("live-faithful (intrabar touch)", res_live))

    cut = df.index[int(len(df) * 0.60)]
    sub = df[df.index > cut]
    wo, so = build_signals(sub, spec, intrabar=True)
    res_oos = run_futures_portfolio_backtest(
        {spec.coin: sub}, wo, BT_REAL,
        funding_map=fmap, stop_levels={spec.coin: so}, constraints=constraints,
    )
    mo = res_oos.metrics
    avg_open = float(np.mean(np.abs(wo.iloc[:, 0].to_numpy())))
    print(
        f"  OOS last 40% (live-faithful)  | Ret {mo.total_return:+7.1%} Sh {mo.sharpe_ratio:5.2f} "
        f"DD {mo.max_drawdown:5.1%} (avg gross {avg_open:.2f}x)"
    )


def futures_pro_reference() -> None:
    try:
        from quant.strategies.futures_pro import FuturesProConfig, run_futures_pro_backtest
    except ImportError:  # pragma: no cover
        return
    coins = [
        "BTC", "ETH", "SOL", "BNB", "DOGE", "XRP", "AVAX", "ARB", "LINK",
        "SUI", "AAVE", "NEAR", "UNI", "LTC", "ADA", "APT", "OP", "DOT",
    ]
    raw: dict[str, pd.DataFrame] = {}
    for c in coins:
        df = _load_bars(c, "1h")
        if df is not None:
            raw[c] = df
    if not raw:
        return
    s0 = max(df.index[0] for df in raw.values())
    e0 = min(df.index[-1] for df in raw.values())
    u18 = {c: df[(df.index >= s0) & (df.index <= e0)] for c, df in raw.items()}
    funding_map: dict[str, pd.Series] = {}
    for c in coins:
        f = _load_funding(c)
        if f is not None:
            funding_map[c] = f
    constraints: dict[str, FuturesSymbolConstraints] = {}
    path = DATA_DIR / "binance_usdtm_constraints.json"
    if path.exists():
        cjson = json.loads(path.read_text())
        for c in coins:
            e = cjson.get(c)
            if not e:
                continue
            step = float(e.get("step_size") or 0.0)
            constraints[c] = FuturesSymbolConstraints(
                min_notional=float(e.get("min_notional") or 5.0),
                step_size=step if step > 0 else None,
                max_leverage=float(e.get("max_leverage") or 20.0),
            )
    res = run_futures_pro_backtest(
        u18, FuturesProConfig(), BT_REAL,
        funding_map=funding_map or None, constraints=constraints or None,
    )
    print(_fmt("REF: FuturesPro V5 Cons 1h", res))


def main() -> None:
    print("=== LIVE SCALPER MIRRORS vs STRICT FUTURES ENGINE ===")
    futures_pro_reference()
    for tf, months in (("1h", "~12 months"), ("15m", "~3 months")):
        print(f"\n--- timeframe {tf} ---")
        for spec in SPECS:
            audit_mirror(spec, tf, months)


if __name__ == "__main__":
    main()
