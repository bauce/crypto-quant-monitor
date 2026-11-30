"""Optuna hyperparameter search for FuturesPro V5, isolated per walk-forward fold.

Protocol (fold isolation is the whole point — tuning on test data would lie):
- Same 5-fold split as audit_strategies on cached 1h bars.
- For each fold, Optuna maximizes TRAIN-ONLY score on [start, fold_eval_start):
  score = total_return / (max_drawdown + 0.05) - 0.01 * total_turnover
  (Calmar-like, with a turnover penalty; liquidation => -10).
- The best trial then runs ONLY on that fold's OOS window, side-by-side with the
  production default config on the identical window.
- Honest expectation: tuned OOS should be only modestly above default OOS. A
  huge tuned-vs-default OOS gap is an overfitting signature, not alpha.

Fidelity stack is on throughout: realized funding, intrabar Chandelier stops,
listing constraints, and the per-trial stop re-entry cooldown
(stop_cooldown_bars) are all searched/applied.

Usage:
    uv run python scripts/tune_futures_pro.py --trials 24
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from audit_strategies import (
    COINS_18,
    _load_aligned,
    _load_constraints,
    _load_funding,
)

from quant.backtest.coarse_screen import CoarseCosts, FuturesProCoarseScreener
from quant.backtest.futures_engine import (
    FuturesBacktestConfig,
    run_futures_portfolio_backtest,
)
from quant.strategies.futures_pro import (
    FuturesProConfig,
    _chandelier_direction_with_stops,
    generate_futures_pro_weights,
    run_futures_pro_backtest,
)

WARMUP = 520  # bars of signal warmup before each fold's evaluation start

BT_REAL_TAKER = FuturesBacktestConfig(
    initial_capital=10_000.0,
    taker_fee=0.0005,
    slippage=0.0003,
    alt_slippage_mult=1.6,
    vol_slippage_k=0.5,
    execution_delay_bps=1.0,
    funding_rate_8h=0.0001,
    dynamic_funding=True,
)


# name, kind, low, high, step — shared by the Optuna suggester and the coarse
# random sampler so the two layers never drift apart.
_DIST: list[tuple[str, str, float, float, float]] = [
    ("tsmom_min_score", "float", 0.0, 0.5, 0.0),
    ("donchian_window", "int", 96, 672, 48),
    ("atr_mult", "float", 2.5, 6.5, 0.0),
    ("target_daily_vol", "float", 0.012, 0.045, 0.0),
    ("max_gross_leverage", "float", 1.0, 3.5, 0.0),
    ("max_single_weight", "float", 0.4, 1.5, 0.0),
    ("rebalance_every", "int", 6, 72, 6),
    ("turnover_buffer", "float", 0.0, 0.2, 0.0),
    ("w_tsmom", "float", 0.0, 0.4, 0.0),
    ("w_chandelier", "float", 0.0, 0.4, 0.0),
    ("w_supertrend_6h", "float", 0.1, 0.5, 0.0),
    ("w_supertrend_8h", "float", 0.1, 0.6, 0.0),
    ("st_target_daily_vol", "float", 0.008, 0.035, 0.0),
    ("stop_cooldown_bars", "int", 0, 96, 12),
]


def _cfg_from_params(
    params: dict,
) -> tuple[FuturesProConfig, FuturesBacktestConfig]:
    scfg = FuturesProConfig(
        **{k: v for k, v in params.items() if k != "stop_cooldown_bars"}
    )
    bcfg = BT_REAL_TAKER.model_copy(
        update={"stop_cooldown_bars": int(params["stop_cooldown_bars"])}
    )
    return scfg, bcfg


def _sample_params(rng: np.random.Generator) -> dict:
    out: dict = {}
    for name, kind, lo, hi, step in _DIST:
        if kind == "float":
            out[name] = float(rng.uniform(lo, hi))
        else:
            n_steps = int((hi - lo) // step)
            out[name] = int(lo) + int(rng.integers(0, n_steps + 1)) * int(step)
    return out


def _suggest(trial: optuna.Trial) -> tuple[FuturesProConfig, FuturesBacktestConfig]:
    params: dict = {}
    for name, kind, lo, hi, step in _DIST:
        if kind == "float":
            params[name] = trial.suggest_float(name, lo, hi)
        else:
            params[name] = trial.suggest_int(name, int(lo), int(hi), step=int(step))
    scfg, bcfg = _cfg_from_params(params)
    trial.set_user_attr("strategy_cfg", scfg.model_dump(mode="json"))
    trial.set_user_attr("cooldown_bars", bcfg.stop_cooldown_bars)
    return scfg, bcfg


def _score(metrics) -> float:  # noqa: ANN001
    if metrics.liquidated:
        return -10.0
    return (
        metrics.total_return / (metrics.max_drawdown + 0.05)
        - 0.01 * metrics.total_turnover
    )


def _fold_slice(
    ohlcv: dict[str, pd.DataFrame],
    ref_idx: pd.DatetimeIndex,
    fold_len: int,
    f: int,
    eval_only: bool,
) -> tuple[dict[str, pd.DataFrame], pd.Timestamp]:
    """Return (data slice incl. warmup, eval_start). Train = eval_only False."""
    eval_start = ref_idx[WARMUP + f * fold_len]
    if eval_only:
        s_idx = max(0, WARMUP + f * fold_len - WARMUP)
        e_idx = (
            ref_idx.size
            if f == 4
            else WARMUP + (f + 1) * fold_len
        )
        return {k: v.iloc[s_idx:e_idx].copy() for k, v in ohlcv.items()}, eval_start
    return (
        {k: v[v.index < eval_start].copy() for k, v in ohlcv.items()},
        eval_start,
    )


def _oos_fold_return(
    ohlcv: dict[str, pd.DataFrame],
    ref_idx: pd.DatetimeIndex,
    fold_len: int,
    f: int,
    scfg: FuturesProConfig,
    bcfg: FuturesBacktestConfig,
    funding: dict[str, pd.Series],
    constraints: dict,
) -> float:
    sub, eval_start = _fold_slice(ohlcv, ref_idx, fold_len, f, eval_only=True)
    w = generate_futures_pro_weights(sub, scfg)
    _, stops = _chandelier_direction_with_stops(sub, scfg)
    sub_eval = {k: v[v.index >= eval_start].copy() for k, v in sub.items()}
    w_eval = w[w.index >= eval_start].copy()
    stops_eval = {k: s[s.index >= eval_start].copy() for k, s in stops.items()}
    res = run_futures_portfolio_backtest(
        sub_eval,
        w_eval,
        bcfg,
        funding_map=funding,
        stop_levels=stops_eval,
        constraints=constraints,
    )
    return res.metrics.total_return


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=24, help="Optuna trials per fold")
    ap.add_argument("--folds", type=int, default=5, choices=range(1, 6))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=str, default="reports/tune_futures_pro.json")
    ap.add_argument(
        "--coarse",
        type=int,
        default=0,
        help="Vectorized pre-screen candidates per fold (0 = off); Top-N seeded "
        "into the strict Optuna study as trials.",
    )
    ap.add_argument("--coarse-top", type=int, default=8)
    args = ap.parse_args()

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    u18 = _load_aligned(COINS_18, "1h")
    if not u18:
        raise FileNotFoundError("No cached 1h futures data in data/raw/futures/")
    funding = _load_funding(COINS_18)
    constraints = _load_constraints(COINS_18)
    ref_idx = next(iter(u18.values())).index
    fold_len = (len(ref_idx) - WARMUP) // 5
    default_cfg = FuturesProConfig()

    results: dict = {"folds": [], "params_space_trials": args.trials}
    for f in range(args.folds):
        train_map, eval_start = _fold_slice(u18, ref_idx, fold_len, f, eval_only=False)
        print(
            f"\n=== FOLD {f + 1}/{args.folds} "
            f"(train -> {eval_start:%Y-%m-%d}, OOS {fold_len} bars) ==="
        )

        def objective(
            trial: optuna.Trial, _train: dict[str, pd.DataFrame] = train_map
        ) -> float:
            scfg, bcfg = _suggest(trial)
            res = run_futures_pro_backtest(
                _train,
                scfg,
                bcfg,
                funding_map=funding,
                constraints=constraints,
            )
            return _score(res.metrics)

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=args.seed + f),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5),
        )
        if args.coarse > 0:
            t0 = pd.Timestamp.now()
            screener = FuturesProCoarseScreener(
                train_map,
                CoarseCosts(
                    taker_fee=BT_REAL_TAKER.taker_fee,
                    slippage=BT_REAL_TAKER.slippage,
                    execution_delay_bps=BT_REAL_TAKER.execution_delay_bps,
                    funding_rate_8h=BT_REAL_TAKER.funding_rate_8h,
                ),
            )
            rng = np.random.default_rng(args.seed + 100 * f)
            scored = []
            for _ in range(args.coarse):
                p = _sample_params(rng)
                scfg, _ = _cfg_from_params(p)
                scored.append((screener.score_cfg(scfg).score, p))
            scored.sort(key=lambda x: x[0], reverse=True)
            for _s, p in scored[: args.coarse_top]:
                study.enqueue_trial(p)
            print(
                f"  coarse: scanned {args.coarse} in "
                f"{(pd.Timestamp.now() - t0).total_seconds():.1f}s, seeded "
                f"top {min(args.coarse_top, len(scored))} strict trials "
                f"(best coarse score {scored[0][0]:.2f})"
            )
        study.optimize(objective, n_trials=args.trials)
        best = study.best_trial
        tuned_scfg = FuturesProConfig(**best.user_attrs["strategy_cfg"])
        tuned_bcfg = BT_REAL_TAKER.model_copy(
            update={"stop_cooldown_bars": best.user_attrs["cooldown_bars"]}
        )

        r_tuned = _oos_fold_return(
            u18, ref_idx, fold_len, f, tuned_scfg, tuned_bcfg, funding, constraints
        )
        r_default = _oos_fold_return(
            u18,
            ref_idx,
            fold_len,
            f,
            default_cfg,
            BT_REAL_TAKER,
            funding,
            constraints,
        )
        top = {
            k: v
            for k, v in best.params.items()
            if k in ("atr_mult", "stop_cooldown_bars", "max_gross_leverage",
                     "rebalance_every", "w_supertrend_8h")
        }
        print(
            f"  fold {f + 1}: OOS tuned {r_tuned:+.1%} vs default {r_default:+.1%} "
            f"| train score {best.value:.2f} | best params {top}"
        )
        results["folds"].append(
            {
                "fold": f + 1,
                "train_score": best.value,
                "oos_tuned": r_tuned,
                "oos_default": r_default,
                "best_params": best.params,
            }
        )

    t = [x["oos_tuned"] for x in results["folds"]]
    d = [x["oos_default"] for x in results["folds"]]
    print(
        f"\n=== SUMMARY === OOS positive folds: tuned {sum(1 for x in t if x > 0)}/"
        f"{len(t)}, default {sum(1 for x in d if x > 0)}/{len(d)} | "
        f"mean tuned {sum(t) / len(t):+.1%} vs default {sum(d) / len(d):+.1%}"
    )
    results["summary"] = {
        "oos_tuned": t,
        "oos_default": d,
        "generated_at": datetime.now(UTC).isoformat(),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
