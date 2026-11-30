"""Reproducible empirical audit across FuturesPro V5, Leader Rotation, and Whale Flow Pro."""

from __future__ import annotations

import json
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
from quant.backtest.monte_carlo import bootstrap_trade_returns
from quant.strategies.futures_pro import (
    FuturesProConfig,
    generate_futures_pro_weights,
    run_futures_pro_backtest,
)
from quant.strategies.rotation import RotationConfig, run_rotation_backtest

DATA_DIR = Path("data/raw/futures")
COINS_18 = [
    "BTC",
    "ETH",
    "SOL",
    "BNB",
    "DOGE",
    "XRP",
    "AVAX",
    "ARB",
    "LINK",
    "SUI",
    "AAVE",
    "NEAR",
    "UNI",
    "LTC",
    "ADA",
    "APT",
    "OP",
    "DOT",
]
COINS_4_15M = ["BTC", "ETH", "SOL", "BNB"]


def _load_aligned(coins: list[str], timeframe: str) -> dict[str, pd.DataFrame]:
    raw: dict[str, pd.DataFrame] = {}
    for c in coins:
        path = DATA_DIR / f"binance_{c}_USDT_USDT_{timeframe}.parquet"
        if path.exists():
            df = pd.read_parquet(path).sort_index()
            df.index = pd.to_datetime(df.index, utc=True)
            raw[c] = df
    if not raw:
        return {}
    s0 = max(df.index[0] for df in raw.values())
    e0 = min(df.index[-1] for df in raw.values())
    return {c: df[(df.index >= s0) & (df.index <= e0)].copy() for c, df in raw.items()}


def _load_funding(coins: list[str]) -> dict[str, pd.Series]:
    """Realized 8h funding series per coin; index floored to the hour to match bars."""
    out: dict[str, pd.Series] = {}
    for c in coins:
        path = DATA_DIR / f"binance_{c}_USDT_USDT_funding.parquet"
        if not path.exists():
            continue
        s = pd.read_parquet(path)["rate"].sort_index()
        s.index = pd.to_datetime(s.index, utc=True).floor("h")
        out[c] = s.groupby(level=0).mean()
    return out


def _load_constraints(coins: list[str]) -> dict[str, FuturesSymbolConstraints]:
    path = DATA_DIR / "binance_usdtm_constraints.json"
    if not path.exists():
        return {}
    raw = json.loads(path.read_text())
    out: dict[str, FuturesSymbolConstraints] = {}
    for c in coins:
        entry = raw.get(c)
        if not entry:
            continue
        step = float(entry.get("step_size") or 0.0)
        out[c] = FuturesSymbolConstraints(
            min_notional=float(entry.get("min_notional") or 5.0),
            step_size=step if step > 0 else None,
            max_leverage=float(entry.get("max_leverage") or 20.0),
        )
    return out


def audit_fidelity_ablation(u18: dict[str, pd.DataFrame]) -> None:
    print("\n=== 1b. ENGINE FIDELITY ABLATION (real funding / intrabar stops / constraints) ===")
    funding = _load_funding(COINS_18)
    constraints = _load_constraints(COINS_18)
    if not funding or not constraints:
        print(
            "  Skipped: run `python scripts/fetch_futures_data.py` to fetch funding + constraints."
        )
        return
    if len(funding) < len(COINS_18):
        print(f"  [WARN] funding cached for only {len(funding)}/{len(COINS_18)} coins")

    cfg_cons = FuturesProConfig()
    bt_real_taker = FuturesBacktestConfig(
        initial_capital=10_000.0,
        taker_fee=0.0005,
        slippage=0.0003,
        alt_slippage_mult=1.6,
        vol_slippage_k=0.5,
        execution_delay_bps=1.0,
        funding_rate_8h=0.0001,
        dynamic_funding=True,
    )
    rates = pd.concat(funding.values())
    print(
        f"  Realized 8h funding over sample: mean={rates.mean():+.4%}, "
        f"p5={rates.quantile(0.05):+.4%}, p95={rates.quantile(0.95):+.4%} "
        f"(constant proxy used before: +0.0100%)"
    )

    variants = [
        ("Baseline (proxy funding, no stops, no constraints)", bt_real_taker, dict(
            use_intrabar_stops=False)),
        ("+ Realized funding", bt_real_taker, dict(
            funding_map=funding, use_intrabar_stops=False)),
        ("+ Realized funding + intrabar Chandelier stops", bt_real_taker, dict(
            funding_map=funding)),
        ("+ Realized funding + stops + listing constraints", bt_real_taker, dict(
            funding_map=funding, constraints=constraints)),
        (
            "+ stops + constraints + 48h stop re-entry cooldown",
            bt_real_taker.model_copy(update={"stop_cooldown_bars": 48}),
            dict(funding_map=funding, constraints=constraints),
        ),
    ]
    for label, bcfg, kwargs in variants:
        res = run_futures_pro_backtest(u18, cfg_cons, bcfg, **kwargs)
        m = res.metrics
        closed = [t for t in res.trades if t.closed]
        mc_txt = ""
        if closed:
            mc = bootstrap_trade_returns(np.array([t.net_contrib for t in closed]))
            mc_txt = (
                f" | MC50 {mc.total_return[1]:+6.1%} "
                f"[P5 {mc.total_return[0]:+.1%}, P95 {mc.total_return[2]:+.1%}], "
                f"DD95 {mc.max_drawdown[2]:.0%}, P(loss) {mc.prob_losing:.0%}"
            )
        print(
            f"  {label:<55} | Ret {m.total_return:+6.1%}, Sh {m.sharpe_ratio:.2f}, "
            f"DD {m.max_drawdown:.1%}, Liq {m.liquidated}, TO {m.total_turnover:.1f}x, "
            f"Fund {m.total_funding_pnl:+.2%}, Stops {m.total_stop_exits}, "
            f"Cool {m.total_cooldown_skips}{mc_txt}"
        )


def _walk_forward_5fold(
    ohlcv: dict[str, pd.DataFrame],
    strat_cfg: FuturesProConfig,
    bt_cfg: FuturesBacktestConfig,
) -> tuple[int, list[float], bool]:
    ref_idx = next(iter(ohlcv.values())).index
    n = len(ref_idx)
    warmup = 520
    fold_len = (n - warmup) // 5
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
        res = run_futures_portfolio_backtest(sub_eval, w_eval, bt_cfg)
        rets.append(res.metrics.total_return)
        if res.metrics.liquidated:
            any_liq = True
    return sum(1 for r in rets if r > 0.0), rets, any_liq


def audit_futures_pro(u18: dict[str, pd.DataFrame]) -> None:
    print("=== 1. FUTURES PRO V5 AUDIT ===")
    cfg_cons = FuturesProConfig()  # Production conservative tier (1.75x cap)
    cfg_aggr = FuturesProConfig(
        target_daily_vol=0.045,
        st_target_daily_vol=0.032,
        max_gross_leverage=3.5,
        max_single_weight=1.25,
    )
    assert verify_zero_lookahead(
        lambda d: generate_futures_pro_weights(d, cfg_cons),
        {k: v.iloc[:800] for k, v in u18.items()},
    )
    print("[PASS] Zero look-ahead audit verified on 18-coin universe")

    bt_opt_maker = FuturesBacktestConfig(
        initial_capital=10_000.0,
        taker_fee=0.0002,
        slippage=0.00005,
        alt_slippage_mult=1.0,
        vol_slippage_k=0.0,
        execution_delay_bps=0.0,
        funding_rate_8h=0.0001,
        dynamic_funding=False,
    )
    bt_real_blend = FuturesBacktestConfig(
        initial_capital=10_000.0,
        taker_fee=0.000275,
        slippage=0.00015,
        alt_slippage_mult=1.6,
        vol_slippage_k=0.5,
        execution_delay_bps=0.5,
        funding_rate_8h=0.0001,
        dynamic_funding=True,
    )
    bt_real_taker = FuturesBacktestConfig(
        initial_capital=10_000.0,
        taker_fee=0.0005,
        slippage=0.0003,
        alt_slippage_mult=1.6,
        vol_slippage_k=0.5,
        execution_delay_bps=1.0,
        funding_rate_8h=0.0001,
        dynamic_funding=True,
    )
    bt_stress = FuturesBacktestConfig(
        initial_capital=10_000.0,
        taker_fee=0.0005,
        slippage=0.0005,
        alt_slippage_mult=2.0,
        vol_slippage_k=0.8,
        execution_delay_bps=2.0,
        funding_rate_8h=-0.0001,
        dynamic_funding=True,
    )

    ref_idx = next(iter(u18.values())).index
    cut = ref_idx[int(len(ref_idx) * 0.60)]
    oos_map = {k: v[v.index > cut].copy() for k, v in u18.items()}

    rows = [
        ("Cons V5 (1.75x) Optimistic Maker", cfg_cons, bt_opt_maker),
        ("Cons V5 (1.75x) Real Blend 75/25", cfg_cons, bt_real_blend),
        ("Cons V5 (1.75x) Real Full Taker", cfg_cons, bt_real_taker),
        ("Cons V5 (1.75x) Harsh Stress", cfg_cons, bt_stress),
        ("Aggr V5 (3.50x) Real Full Taker", cfg_aggr, bt_real_taker),
    ]
    for label, scfg, bcfg in rows:
        res_full = run_futures_pro_backtest(u18, scfg, bcfg)
        res_oos = run_futures_pro_backtest(oos_map, scfg, bcfg)
        pos, folds, any_liq = _walk_forward_5fold(u18, scfg, bcfg)
        m = res_full.metrics
        mo = res_oos.metrics
        f_str = " / ".join(f"{r:+.1%}" for r in folds)
        print(
            f"  {label:<32} | FULL {m.total_return:+6.1%} (Sh {m.sharpe_ratio:.2f}, "
            f"DD {m.max_drawdown:.1%}, Fee {m.total_fee_drag:.1%}, "
            f"Slip {m.total_slippage_drag:.1%}, Fund {m.total_funding_pnl:+.1%}) | "
            f"OOS {mo.total_return:+6.1%} | WF {pos}/5 [{f_str}] Liq={any_liq}"
        )

    res_cons = run_futures_pro_backtest(u18, cfg_cons, bt_real_taker)
    eq_d = res_cons.equity_curve.resample("1D").last().dropna()
    print("  Conservative V5 rolling window win-rates (18-coin Taker):")
    for win in (1, 7, 14, 30):
        rw = eq_d.pct_change(win).dropna()
        print(
            f"    {win:2d}d: Pos={(rw > 0).mean():.1%}, Median={rw.median():+.1%}, "
            f"P10={rw.quantile(0.10):+.1%}, Worst={rw.min():+.1%}"
        )

    assert verify_extension_invariance(
        lambda d: generate_futures_pro_weights(d, cfg_cons), u18
    )
    print("  [PASS] Extension invariance: appending bars never repaints historical weights")


def _replay_legacy_leader_rotation(
    closes_df: pd.DataFrame,
    lev: float = 1.0,
    fee: float = 0.0005,
    slip: float = 0.00035,
    stop_pct: float = 0.006,
) -> tuple[float, float, int, float]:
    arr = closes_df.to_numpy(dtype=float)
    n, _ = arr.shape
    step_24h = 96 if (closes_df.index[1] - closes_df.index[0]).seconds == 900 else 24
    eq = 10_000.0
    eq_hist = [eq]
    pos_side = 0
    pos_i = -1
    entry_p = 0.0
    trades = 0
    wins = 0
    for t in range(36, n):
        chg_24h = ((arr[t] / arr[max(0, t - step_24h)]) - 1.0) * 100.0
        avg_chg = float(np.mean(chg_24h))
        short_bps = ((arr[t] / arr[t - 12]) - 1.0) * 10_000.0
        med_bps = ((arr[t] / arr[t - 35]) - 1.0) * 10_000.0
        comp = 0.65 * short_bps + 0.35 * med_bps
        top_i = int(np.argmax(comp))
        bot_i = int(np.argmin(comp))
        top_sc = float(comp[top_i])
        bot_sc = float(comp[bot_i])

        if pos_side == 0:
            if top_sc >= 35.0 and avg_chg > -3.0:
                pos_side, pos_i = 1, top_i
                entry_p = arr[t, top_i] * (1.0 + slip)
                eq -= eq * lev * fee
                trades += 1
            elif bot_sc <= -35.0 and avg_chg < 1.0:
                pos_side, pos_i = -1, bot_i
                entry_p = arr[t, bot_i] * (1.0 - slip)
                eq -= eq * lev * fee
                trades += 1
        elif pos_side == 1:
            p = arr[t, pos_i]
            held_sc = float(comp[pos_i])
            if p <= entry_p * (1.0 - stop_pct) or held_sc <= -15.0:
                ret = ((p * (1.0 - slip)) / entry_p - 1.0) * lev - fee * lev
                if ret > 0:
                    wins += 1
                eq *= max(0.0, 1.0 + ret)
                pos_side, pos_i = 0, -1
                trades += 1
            elif pos_i != top_i and (top_sc - held_sc) >= 35.0 and top_sc >= 30.0:
                ret = ((p * (1.0 - slip)) / entry_p - 1.0) * lev - fee * lev
                if ret > 0:
                    wins += 1
                eq *= max(0.0, 1.0 + ret)
                pos_side, pos_i = 1, top_i
                entry_p = arr[t, top_i] * (1.0 + slip)
                eq -= eq * lev * fee
                trades += 2
        elif pos_side == -1:
            p = arr[t, pos_i]
            held_sc = float(comp[pos_i])
            if p >= entry_p * (1.0 + stop_pct) or held_sc >= 15.0:
                ret = (1.0 - (p * (1.0 + slip)) / entry_p) * lev - fee * lev
                if ret > 0:
                    wins += 1
                eq *= max(0.0, 1.0 + ret)
                pos_side, pos_i = 0, -1
                trades += 1
        eq_hist.append(eq)
    s = pd.Series(eq_hist)
    dd = float(abs((s / s.cummax() - 1.0).min()))
    return (eq / 10_000.0 - 1.0), dd, trades, wins / max(1, trades // 2)


def audit_leader_rotation(u18: dict[str, pd.DataFrame], u4_15m: dict[str, pd.DataFrame]) -> None:
    print("\n=== 2. LEADER ROTATION AUDIT (WHY DISABLED) ===")
    closes_1h = pd.DataFrame({c: u18[c]["close"] for c in u18})
    for fast, slow, entry, buf in [
        (6, 24, 0.005, 0.003),
        (12, 35, 0.0035, 0.0035),
        (24, 72, 0.01, 0.005),
        (168, 336, 0.03, 0.015),
    ]:
        res = run_rotation_backtest(
            closes_1h,
            RotationConfig(
                fast_lookback=fast,
                slow_lookback=slow,
                entry_score_threshold=entry,
                switch_buffer=buf,
                taker_fee=0.0005,
                slippage=0.0003,
            ),
        )
        m = res.metrics
        print(
            f"  rotation.py ({fast:3d}h/{slow:3d}h): Ret={m.total_return:+6.1%}, "
            f"Sharpe={m.sharpe_ratio:+.2f}, MaxDD={m.max_drawdown:.1%}, Trades={m.total_trades}"
        )

    if u4_15m:
        closes_15m = pd.DataFrame({c: u4_15m[c]["close"] for c in u4_15m})
        r15, dd15, tr15, wr15 = _replay_legacy_leader_rotation(closes_15m, lev=1.0)
        print(
            f"  Legacy live replay (15m 4-coin 1x): Ret={r15:+.1%}, "
            f"MaxDD={dd15:.1%}, N={tr15}, WR={wr15:.1%}"
        )
    for lev in (1.0, 3.0):
        r1, dd1, tr1, wr1 = _replay_legacy_leader_rotation(closes_1h, lev=lev)
        print(
            f"  Legacy live replay (1h 18-coin {lev:.0f}x): Ret={r1:+.1%}, "
            f"MaxDD={dd1:.1%}, N={tr1}, WR={wr1:.1%}"
        )


def audit_whale_flow_proxy(u4_15m: dict[str, pd.DataFrame]) -> None:
    print("\n=== 3. WHALE FLOW PRO PROXY AUDIT (15m OHLCV + VWAP) ===")
    if not u4_15m:
        print("  Skipped: no 15m parquet files found.")
        return

    configs = [
        ("Legacy Bug (1-bar, -1.0% SL / +0.8%-0.35% TP)", 1, 0.010, 0.008, 0.0035),
        ("Fixed 2-bar, Legacy Inverted TP/SL", 2, 0.010, 0.008, 0.0035),
        ("Fixed 2-bar, Positive R:R (-1.2% SL / +1.8%-0.6% TP)", 2, 0.012, 0.018, 0.006),
    ]
    for label, persist, sl_pct, arm_pct, trail_pct in configs:
        trades: list[float] = []
        for df in u4_15m.values():
            ret15 = df["close"].pct_change() * 100.0
            vol_med = df["volume"].rolling(12).median()
            vol_ratio = df["volume"] / vol_med.replace(0, np.nan)
            vwap3h = (df["close"] * df["volume"]).rolling(12).sum() / df["volume"].rolling(12).sum()
            bull = (ret15 >= 0.20) & (vol_ratio >= 1.5) & (df["close"] > vwap3h)
            bear = (ret15 <= -0.20) & (vol_ratio >= 1.5) & (df["close"] < vwap3h)
            if persist == 2:
                bull = bull & bull.shift(1).fillna(False)
                bear = bear & bear.shift(1).fillna(False)

            hi = df["high"].to_numpy()
            lo = df["low"].to_numpy()
            cl = df["close"].to_numpy()
            b_arr = bull.to_numpy()
            s_arr = bear.to_numpy()
            pos, ep, peak, entry_t, last_t = 0, 0.0, 0.0, -99, -99
            slip, fee = 0.00025, 0.0005
            for t in range(20, len(df)):
                if pos == 0 and (t - last_t) >= 1:
                    if b_arr[t]:
                        pos, ep, entry_t = 1, cl[t] * (1.0 + slip), t
                        peak = ep
                    elif s_arr[t]:
                        pos, ep, entry_t = -1, cl[t] * (1.0 - slip), t
                        peak = ep
                elif pos == 1:
                    peak = max(peak, hi[t])
                    if lo[t] <= ep * (1.0 - sl_pct):
                        ex = ep * (1.0 - sl_pct) * (1.0 - slip)
                        trades.append((ex / ep - 1.0) - 2.0 * fee)
                        pos, last_t = 0, t
                    elif peak >= ep * (1.0 + arm_pct) and lo[t] <= peak * (1.0 - trail_pct):
                        ex = peak * (1.0 - trail_pct) * (1.0 - slip)
                        trades.append((ex / ep - 1.0) - 2.0 * fee)
                        pos, last_t = 0, t
                    elif (t - entry_t) >= 1 and s_arr[t]:
                        ex = cl[t] * (1.0 - slip)
                        trades.append((ex / ep - 1.0) - 2.0 * fee)
                        pos, last_t = 0, t
                elif pos == -1:
                    peak = min(peak, lo[t])
                    if hi[t] >= ep * (1.0 + sl_pct):
                        ex = ep * (1.0 + sl_pct) * (1.0 + slip)
                        trades.append((1.0 - ex / ep) - 2.0 * fee)
                        pos, last_t = 0, t
                    elif peak <= ep * (1.0 - arm_pct) and hi[t] >= peak * (1.0 + trail_pct):
                        ex = peak * (1.0 + trail_pct) * (1.0 + slip)
                        trades.append((1.0 - ex / ep) - 2.0 * fee)
                        pos, last_t = 0, t
                    elif (t - entry_t) >= 1 and b_arr[t]:
                        ex = cl[t] * (1.0 + slip)
                        trades.append((1.0 - ex / ep) - 2.0 * fee)
                        pos, last_t = 0, t
        arr_t = np.array(trades, dtype=float)
        cum = float(np.prod(1.0 + arr_t) - 1.0) if len(arr_t) else 0.0
        wr = float((arr_t > 0).mean()) if len(arr_t) else 0.0
        avg_w = float(arr_t[arr_t > 0].mean()) if (arr_t > 0).any() else 0.0
        avg_l = float(arr_t[arr_t <= 0].mean()) if (arr_t <= 0).any() else 0.0
        print(
            f"  {label:<52}: N={len(arr_t):4d}, WR={wr:.1%}, "
            f"AvgW={avg_w:+.2%}, AvgL={avg_l:+.2%}, Cum={cum:+.1%}"
        )


def main() -> None:
    u18 = _load_aligned(COINS_18, "1h")
    if not u18:
        raise FileNotFoundError(
            "No cached 1h futures data found in data/raw/futures/. "
            "Run `uv run python scripts/fetch_futures_data.py` first."
        )
    u4_15m = _load_aligned(COINS_4_15M, "15m")
    audit_futures_pro(u18)
    audit_fidelity_ablation(u18)
    audit_leader_rotation(u18, u4_15m)
    audit_whale_flow_proxy(u4_15m)


if __name__ == "__main__":
    main()
