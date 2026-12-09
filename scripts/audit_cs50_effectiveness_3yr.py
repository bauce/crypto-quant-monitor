"""CS50 (`cs_neutral` Pure4, production W0) effectiveness audit over 36 months.

Answers "does CS50 actually work" beyond a raw backtest Sharpe:
  1. Cost-model robustness + PnL decomposition (price vs realized funding vs costs).
  2. Market/beta neutrality verification (realized beta & correlation vs BTC).
  3. Block bootstrap Sharpe CI.
  4. Deflated Sharpe Ratio (Bailey & Lopez de Prado) for N_trials in {10, 30, 50}
     (genuinely-distinct CS50 variants tried in repo history: 7 weight presets
     W0..W6, 7 multifactor combos, OLS/Kalman beta, stagger variants ~= 25-35).
  5. CSCV PBO over the 7+2 variant panel on 36m Maker curves.
  6. Production 24m/50-coin panel comparison (survivorship-lighter recent window).

All `src/` files remain untouched.
"""

from __future__ import annotations

import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from audit_cs_factor_weights_2yr import WEIGHT_PRESETS, stitch_two_years  # noqa: E402
from audit_cs_multifactor_50 import block_bootstrap_sharpe_ci  # noqa: E402
from audit_derivatives_alpha import make_cost_configs  # noqa: E402
from audit_market_neutral_alphas import eval_mn  # noqa: E402
from verify_cs_neutral_2025_oos import load_constraints_map, load_vision_dir  # noqa: E402

from quant.strategies.cs_neutral import CSNeutralConfig, generate_cs_neutral_weights  # noqa: E402

DIR_2024 = Path("data/raw/binance_vision_2024")
DIR_2025 = Path("data/raw/binance_vision_2025")
DIR_2026 = Path("data/raw/binance_vision")

WARMUP = 504
N_SEGS = 6


def _cfg_for(weights: tuple[float, float, float, float]) -> CSNeutralConfig:
    wd, wr, wc, wp = weights
    return CSNeutralConfig(
        w_dist_high=wd, w_resid_mom=wr, w_carry=wc, w_prem=wp
    )


def _daily_ret(eq: pd.Series) -> pd.Series:
    return eq.iloc[WARMUP:].resample("1D").last().pct_change().dropna()


def sharpe_daily(r: pd.Series) -> float:
    sd = float(r.std())
    return float(r.mean()) / sd * math.sqrt(252.0) if sd > 1e-12 else 0.0


def deflated_sharpe(r: pd.Series, n_trials: int) -> dict[str, float]:
    """Bailey-Lopez de Prado DSR at daily frequency for a given independent-trial count."""
    t = len(r)
    mu = float(r.mean())
    sd = float(r.std(ddof=1))
    if sd <= 1e-12 or t < 60:
        return {"sr_daily": 0.0, "sr0_daily": 0.0, "dsr": 0.0}
    sr = mu / sd
    skew = float(((r - mu) ** 3).mean() / sd**3)
    kurt = float(((r - mu) ** 4).mean() / sd**4)
    # Expected max SR under N iid null trials (std-normal max approximation)
    gamma_e = 0.5772156649
    z1 = _norm_ppf(1.0 - 1.0 / float(n_trials))
    z2 = _norm_ppf(1.0 - 1.0 / (float(n_trials) * math.e))
    sr0 = ((1.0 - gamma_e) * z1 + gamma_e * z2) / math.sqrt(float(t))
    denom = math.sqrt(max(1e-12, 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr))
    dsr = _norm_cdf((sr - sr0) * math.sqrt(float(t) - 1.0) / denom)
    return {"sr_daily": sr, "sr0_daily": sr0, "dsr": dsr}


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Acklam rational approximation of the inverse standard normal CDF."""
    a = [
        -3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
        1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
        6.680131188771972e01, -1.328068155288572e01,
    ]
    c = [
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
        -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00,
    ]
    d = [
        7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
        3.754408661907416e00,
    ]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        return num / den
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
    den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    return -num / den


def cscv_pbo(daily: pd.DataFrame) -> tuple[float, list[float]]:
    """Probability of backtest overfitting over contiguous segments (C(N, N/2) partitions)."""
    variants = list(daily.columns)
    n_v = len(variants)
    seg_len = len(daily) // N_SEGS
    segs = [
        daily.iloc[i * seg_len : (i + 1) * seg_len if i + 1 < N_SEGS else len(daily)]
        for i in range(N_SEGS)
    ]
    half = N_SEGS // 2
    overfit_cnt = 0
    total = 0
    oos_w0_ranks: list[float] = []
    for is_idx in combinations(range(N_SEGS), half):
        oos_idx = tuple(i for i in range(N_SEGS) if i not in is_idx)
        r_is = pd.concat([segs[i] for i in is_idx])
        r_oos = pd.concat([segs[i] for i in oos_idx])
        sh_is = {v: sharpe_daily(r_is[v]) for v in variants}
        sh_oos = {v: sharpe_daily(r_oos[v]) for v in variants}
        best_is = max(sh_is, key=lambda k: sh_is[k])
        oos_sorted = sorted(variants, key=lambda k: sh_oos[k], reverse=True)
        rank_best = oos_sorted.index(best_is)
        if rank_best >= n_v / 2.0:
            overfit_cnt += 1
        total += 1
        if "W0_Eq_25_25_25_25" in variants:
            rank_w0 = oos_sorted.index("W0_Eq_25_25_25_25")
            oos_w0_ranks.append(float(rank_w0) / float(max(1, n_v - 1)))
    pbo = overfit_cnt / float(max(1, total))
    return pbo, oos_w0_ranks


def main() -> None:
    c0, _, v0, f0 = load_vision_dir(DIR_2024)
    c1, _, v1, f1 = load_vision_dir(DIR_2025)
    c2, _, v2, f2 = load_vision_dir(DIR_2026)
    coins44 = sorted(set(c0) & set(c1) & set(c2))
    v36, f36 = stitch_two_years(v0, f0, v1, f1, coins44)
    v36, f36 = stitch_two_years(v36, f36, v2, f2, coins44)
    idx36 = v36[coins44[0]].index
    print(f"36m panel: {len(coins44)} coins x {len(idx36)} bars [{idx36[0]} -> {idx36[-1]}]")

    cons = load_constraints_map(coins44)
    base_costs = make_cost_configs(24)
    costs = {
        "Maker": base_costs["Maker"],
        "Maker_Cons": base_costs["Maker"].model_copy(
            update={"slippage": 0.0002, "alt_slippage_mult": 1.2}
        ),
        "Taker": base_costs["Taker"],
    }
    o36 = {c: v36[c][["open", "high", "low", "close", "volume"]].copy() for c in coins44}

    # Production W0 first
    cfg_w0 = CSNeutralConfig()
    w_w0 = generate_cs_neutral_weights(v36, cfg_w0, funding_map=f36).reindex(
        columns=coins44, fill_value=0.0
    )

    print("\n=== Section A: Production CS50 (W0) across cost models [36m, 44 coins] ===")
    print(
        f"  {'Cost':<11} | {'Cum':>8} {'CAGR':>6} {'Sh':>5} {'DD':>6} {'Cal':>5} "
        f"{'TO':>5} | {'Price%':>7} {'Fund%':>6} {'Cost%':>6} | {'Gross':>5}"
    )
    eq_store: dict[str, pd.Series] = {}
    for cl, bt_c in costs.items():
        st, res = eval_mn(f"W0_{cl}", o36, w_w0, bt_c, f36, cons)
        eq_store[cl] = res.equity_curve
        eq = res.equity_curve
        yrs = (len(eq) - WARMUP) / 8760.0
        cagr = ((float(eq.iloc[-1]) / float(eq.iloc[WARMUP])) ** (1.0 / yrs) - 1.0) * 100.0
        cal = cagr / st.max_dd if st.max_dd > 1e-9 else 0.0
        print(
            f"  {cl:<11} | {st.ret:>+7.1f}% {cagr:>+5.1f}% {st.sharpe:>5.2f} "
            f"{st.max_dd:>5.1f}% {cal:>5.2f} {st.turnover:>5.0f} | "
            f"{st.price_pct:>+6.1f}% {st.fund_pct:>+5.1f}% {st.cost_pct:>+5.1f}% | "
            f"{st.avg_gross:>5.2f}"
        )

    # Neutrality
    btc = v36["BTC"]["close"].iloc[WARMUP:]
    d_cs = _daily_ret(eq_store["Maker"])
    d_btc = btc.resample("1D").last().pct_change().dropna().reindex(d_cs.index)
    reg = float(np.polyfit(d_btc.fillna(0.0), d_cs, 1)[0])
    corr = float(d_cs.corr(d_btc))
    print(f"\nSection B: Neutrality  -> realized beta vs BTC = {reg:+.3f}, corr = {corr:+.3f}")

    # Bootstrap
    bt = block_bootstrap_sharpe_ci(eq_store["Maker"], warmup=WARMUP)
    bt_cons = block_bootstrap_sharpe_ci(eq_store["Maker_Cons"], warmup=WARMUP)
    print(
        f"Section C: Block bootstrap  Maker Sh_med={bt['sh_med']:.2f} "
        f"CI=[{bt['sh_ci_lo']:.2f},{bt['sh_ci_hi']:.2f}] | "
        f"Maker_Cons Sh_med={bt_cons['sh_med']:.2f} "
        f"CI=[{bt_cons['sh_ci_lo']:.2f},{bt_cons['sh_ci_hi']:.2f}]"
    )

    # DSR for production W0 (Maker daily returns)
    print("\nSection D: Deflated Sharpe (Bailey-LdP, daily, W0 Maker returns)")
    for n_tr in (10, 30, 50):
        d = deflated_sharpe(d_cs, n_tr)
        print(
            f"  N_trials={n_tr:>3}: SR_daily={d['sr_daily']:.3f} "
            f"SR0_expected_max_null={d['sr0_daily']:.3f}  DSR=Pr(edge>0|search)={d['dsr']:.4f}"
        )

    # Variant panel for CSCV PBO: 7 weight presets + OLS-beta + no-stagger variants
    variant_cfgs: dict[str, CSNeutralConfig] = {}
    for nm, wts in WEIGHT_PRESETS.items():
        variant_cfgs[nm] = _cfg_for(wts)
    variant_cfgs["W0_OlsBeta"] = CSNeutralConfig(factor_beta_mode="ols")
    variant_cfgs["W0_Stagger1"] = CSNeutralConfig(stagger_slots=1)
    variant_cfgs["W0_ModeZ"] = CSNeutralConfig(mode="zscore")

    print(f"\nSection E: CSCV PBO over {len(variant_cfgs)} variants x {N_SEGS} segments")
    daily_panel: dict[str, pd.Series] = {}
    for nm, cfg in variant_cfgs.items():
        wv = (
            w_w0
            if nm == "W0_Eq_25_25_25_25"
            else generate_cs_neutral_weights(v36, cfg, funding_map=f36).reindex(
                columns=coins44, fill_value=0.0
            )
        )
        _, res = eval_mn(nm, o36, wv, costs["Maker"], f36, cons)
        daily_panel[nm] = _daily_ret(res.equity_curve)
        print(f"  variant {nm:<20} 36m Sh={sharpe_daily(daily_panel[nm]):.2f}")
    dd = pd.DataFrame(daily_panel).dropna()
    pbo, w0_ranks = cscv_pbo(dd)
    med_rank = float(np.mean(w0_ranks)) if w0_ranks else float("nan")
    print(f"  PBO (IS-winner below-median OOS) = {pbo:.3f}")
    print(f"  Production W0 mean OOS rank-percentile = {med_rank:.2f} (0=best, 1=worst)")

    # Production 50-coin 24m panel (recent, fuller universe)
    print("\n=== Section F: Production 24m / 50-coin panel [Maker] ===")
    coins50 = sorted(set(c1) & set(c2))
    v24, f24 = stitch_two_years(v1, f1, v2, f2, coins50)
    cons50 = load_constraints_map(coins50)
    o24 = {c: v24[c][["open", "high", "low", "close", "volume"]].copy() for c in coins50}
    w50 = generate_cs_neutral_weights(v24, CSNeutralConfig(), funding_map=f24).reindex(
        columns=coins50, fill_value=0.0
    )
    st50, res50 = eval_mn("CS50_50coin_24m", o24, w50, costs["Maker"], f24, cons50)
    eq50 = res50.equity_curve
    bt50 = block_bootstrap_sharpe_ci(eq50, warmup=WARMUP)
    yrs24 = (len(eq50) - WARMUP) / 8760.0
    cagr50 = ((float(eq50.iloc[-1]) / float(eq50.iloc[WARMUP])) ** (1.0 / yrs24) - 1.0) * 100.0
    print(
        f"  Cum={st50.ret:+.1f}% CAGR={cagr50:+.1f}% Sh={st50.sharpe:.2f} "
        f"DD={st50.max_dd:.1f}% TO={st50.turnover:.0f} Price={st50.price_pct:+.1f}% "
        f"Fund={st50.fund_pct:+.1f}% Cost={st50.cost_pct:+.1f}% | "
        f"Boot CI=[{bt50['sh_ci_lo']:.2f},{bt50['sh_ci_hi']:.2f}]"
    )

    # Rolling 6m Sharpe distribution (Maker, 44-coin)
    roll = d_cs.rolling(126).apply(
        lambda x: float(np.mean(x)) / float(np.std(x)) * math.sqrt(252.0), raw=True
    ).dropna()
    q = [0.05, 0.25, 0.5, 0.75, 0.95]
    vals = [float(roll.quantile(x)) for x in q]
    neg_share = float((roll < 0).mean())
    print(
        "\nSection G: Rolling 6m Sharpe quantiles [5/25/50/75/95] = "
        + "/".join(f"{v:.2f}" for v in vals)
        + f" | share of 6m windows with negative Sharpe = {neg_share:.1%}"
    )


if __name__ == "__main__":
    main()
