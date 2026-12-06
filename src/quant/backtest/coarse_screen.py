"""Vectorized coarse parameter screening for FuturesPro (vectorbt-style two-layer eval).

The strict event engine (`run_futures_portfolio_backtest`) stays the ONLY source of
truth for final metrics: intrabar stop fills, funding settlement timing,
liquidation and exchange constraints are path-dependent and cannot be expressed
as matrix products. But that engine is a slow per-bar Python loop, so a tuner can
only afford tens of candidates per walk-forward fold.

This layer inverts the split:

- Expensive signal shapes (TSMOM score, Chandelier direction+stops, Supertrend
  direction) are computed by the real `futures_pro` functions and CACHED per the
  config fields they actually read.
- Only the cheap portfolio algebra (inverse-vol sizing, vol brake, blend,
  rebalance hysteresis, gross caps, BTC regime attenuation) and the PnL
  (`cumprod(w_shift1 * rets - costs - funding)`) are recomputed per candidate.

Net effect: one candidate costs milliseconds instead of seconds, so thousands can
be pre-screened and only the Top-N handed to the strict engine. NEVER report
coarse-layer numbers as backtest results — this is a funnel, not an arbiter.
The companion test pins `FuturesProCoarseScreener.weights()` against
`generate_futures_pro_weights` so the duplicated algebra cannot drift silently.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quant.strategies.futures_pro import (
    FuturesProConfig,
    _aligned_tsmom_score,
    _chandelier_direction_with_stops,
    _portfolio_corr_factor,
    _supertrend_direction,
    apply_oversold_short_filter,
    compute_causal_rsi,
)


@dataclass(frozen=True)
class CoarseCosts:
    """Flat cost model matching the strict engine's realistic taker stack."""

    taker_fee: float = 0.0005
    slippage: float = 0.0003
    execution_delay_bps: float = 1.0
    funding_rate_8h: float = 0.0001
    bars_per_day: int = 24
    annualization_factor: int = 365


@dataclass(frozen=True)
class CoarseMetrics:
    total_return: float
    max_drawdown: float
    sharpe: float
    turnover: float
    score: float
    liquidated: bool


class FuturesProCoarseScreener:
    """Cache signal matrices once; re-blend/re-score candidate configs fast."""

    def __init__(
        self,
        ohlcv_map: dict[str, pd.DataFrame],
        costs: CoarseCosts | None = None,
    ) -> None:
        self.universe = ohlcv_map
        self.costs = costs or CoarseCosts()
        self.closes = (
            pd.DataFrame({k: v["close"] for k, v in ohlcv_map.items()})
            .sort_index()
            .ffill()
        )
        # Signal sleeves build bar_vol from UN-filled pct_change (TSMOM/Chandelier)
        # or FILLED (Supertrend/dd-throttle) exactly like futures_pro; PnL uses fill0.
        self.rets = self.closes.pct_change().fillna(0.0)
        self._rets_raw = self.closes.pct_change()
        epoch = pd.Timestamp("1970-01-01", tz=self.closes.index.tz)
        self.epoch_hours = (
            ((self.closes.index - epoch) // pd.Timedelta(hours=1)).to_numpy(dtype=np.int64)
        )
        self._cache: dict[tuple, object] = {}

    # ---------------- cached primitives ----------------------------------
    def _bar_vol(self, span: int, fill0: bool = False) -> pd.DataFrame:
        key = ("bv", span, fill0)
        if key not in self._cache:
            rets = self.rets if fill0 else self._rets_raw
            self._cache[key] = (
                rets.ewm(span=span, min_periods=24, adjust=False)
                .std()
                .clip(lower=1e-4)
            )
        return self._cache[key]  # type: ignore[return-value]

    def _med_vol(self, span: int, bars_per_day: int, fill0: bool = False) -> pd.Series:
        key = ("med", span, bars_per_day, fill0)
        if key not in self._cache:
            mkt = self._bar_vol(span, fill0) * np.sqrt(float(bars_per_day))
            self._cache[key] = (
                mkt.mean(axis=1)
                .rolling(bars_per_day * 30, min_periods=bars_per_day * 4)
                .median()
                .fillna(0.03)
                .clip(lower=0.01)
            )
        return self._cache[key]  # type: ignore[return-value]

    def _mkt_vol(self, span: int, bars_per_day: int, fill0: bool = False) -> pd.Series:
        return self._bar_vol(span, fill0).mean(axis=1) * np.sqrt(float(bars_per_day))

    def _tsmom_score(self, cfg: FuturesProConfig) -> pd.DataFrame:
        key = (
            "ts", cfg.vol_span, cfg.slow_horizons, cfg.fast_confirm_span,
            cfg.mid_confirm_span, cfg.tsmom_tanh_scale, cfg.tsmom_min_score,
        )
        if key not in self._cache:
            self._cache[key] = _aligned_tsmom_score(self.universe, cfg)
        return self._cache[key]  # type: ignore[return-value]

    def _chand_direction(self, cfg: FuturesProConfig) -> pd.DataFrame:
        key = ("cd", cfg.donchian_window, cfg.atr_window, cfg.atr_mult)
        if key not in self._cache:
            dir_df, _ = _chandelier_direction_with_stops(self.universe, cfg)
            self._cache[key] = dir_df
        return self._cache[key]  # type: ignore[return-value]

    def _st_direction(self, cfg: FuturesProConfig, hours: int, mult: float) -> pd.DataFrame:
        key = ("st", hours, mult, cfg.st_atr_window)
        if key not in self._cache:
            self._cache[key] = _supertrend_direction(self.universe, cfg, hours, mult)
        return self._cache[key]  # type: ignore[return-value]

    def _oversold_rsi(self, hours: int, period: int) -> pd.DataFrame:
        key = ("rsi", hours, period)
        if key not in self._cache:
            self._cache[key] = compute_causal_rsi(
                self.universe, self.closes.index, hours=hours, period=period
            )
        return self._cache[key]  # type: ignore[return-value]

    def _btc_regime(self, cfg: FuturesProConfig) -> tuple[pd.Series, pd.Series]:
        key = ("btc", cfg.btc_fast_span, cfg.btc_slow_span, cfg.btc_strength_scale)
        if key not in self._cache:
            btc_c = (
                self.closes["BTC"] if "BTC" in self.closes.columns else self.closes.mean(axis=1)
            )
            fast = btc_c.ewm(span=cfg.btc_fast_span, adjust=False).mean()
            slow = btc_c.ewm(span=cfg.btc_slow_span, adjust=False).mean()
            direction = np.sign(fast - slow)
            rel_gap = (fast - slow) / slow.replace(0.0, np.nan).abs()
            strength = (rel_gap.abs() / cfg.btc_strength_scale).clip(
                lower=0.0, upper=1.0
            ).fillna(0.0)
            self._cache[key] = (direction, strength)
        return self._cache[key]  # type: ignore[return-value,no-any-return]

    # ---------------- cheap algebra, replicated exactly ------------------
    def _regime_attenuate(self, weights: pd.DataFrame, cfg: FuturesProConfig) -> pd.DataFrame:
        if not cfg.use_btc_regime_filter or cfg.btc_filter_decay <= 0.0:
            return weights.copy()
        btc_dir, btc_strength = self._btc_regime(cfg)
        oppose = (np.sign(weights) * btc_dir.to_numpy()[:, None]) < 0
        scale = ((1.0 - cfg.btc_filter_decay * btc_strength).clip(lower=0.0, upper=1.0))
        return weights.where(~oppose, weights.mul(scale, axis=0))

    def _tsmom_weights(self, cfg: FuturesProConfig) -> pd.DataFrame:
        bar_vol = self._bar_vol(cfg.vol_span)
        daily_vol = bar_vol * np.sqrt(float(cfg.bars_per_day))
        sig = self._tsmom_score(cfg)
        corr_factor = _portfolio_corr_factor(self.closes.shape[1], cfg)
        per_coin_tvol = cfg.target_daily_vol / max(1.0, corr_factor)
        raw_w = (sig * (per_coin_tvol / daily_vol)).fillna(0.0)

        mkt_vol = self._mkt_vol(cfg.vol_span, cfg.bars_per_day)
        med_vol = self._med_vol(cfg.vol_span, cfg.bars_per_day)
        vol_ratio = (mkt_vol / med_vol).clip(lower=1.0)
        brake = np.where(
            vol_ratio > cfg.vol_brake_threshold, cfg.vol_brake_threshold / vol_ratio, 1.0
        )
        raw_w = raw_w.mul(brake, axis=0)
        raw_w = raw_w.clip(lower=-cfg.max_single_weight, upper=cfg.max_single_weight)
        raw_w = self._cap_gross(raw_w, cfg.max_gross_leverage)

        warmup = max(max(cfg.slow_horizons), cfg.mid_confirm_span, cfg.vol_span)
        raw_w = raw_w.copy()
        raw_w.iloc[:warmup] = 0.0

        epoch_hours = self.epoch_hours
        w_arr = raw_w.to_numpy(dtype=float)
        out = np.zeros_like(w_arr)
        cur = np.zeros(w_arr.shape[1], dtype=float)
        for t in range(warmup, len(w_arr)):
            tgt = w_arr[t]
            exit_mask = (tgt == 0.0) & (cur != 0.0)
            if np.any(exit_mask):
                cur = np.where(exit_mask, 0.0, cur)
            if cfg.fast_reduce_every > 0 and int(epoch_hours[t]) % cfg.fast_reduce_every == 0:
                same_sign = (np.sign(tgt) == np.sign(cur)) & (cur != 0.0)
                shrink = same_sign & ((np.abs(cur) - np.abs(tgt)) >= cfg.turnover_buffer)
                if np.any(shrink):
                    cur = np.where(shrink, tgt, cur)
            if int(epoch_hours[t]) % cfg.rebalance_every == 0:
                diff = np.abs(tgt - cur)
                flip = np.sign(tgt) != np.sign(cur)
                cur = np.where((diff >= cfg.turnover_buffer) | flip, tgt, cur)
            out[t] = cur
        return pd.DataFrame(out, index=self.closes.index, columns=self.closes.columns)

    def _chandelier_weights(self, cfg: FuturesProConfig) -> pd.DataFrame:
        daily_vol = self._bar_vol(cfg.vol_span) * np.sqrt(float(cfg.bars_per_day))
        dir_df = self._chand_direction(cfg)
        dvol_mat = daily_vol.to_numpy(dtype=float)
        dir_mat = dir_df.to_numpy(dtype=float)

        n_rows, n_cols = dir_mat.shape
        w_mat = np.zeros((n_rows, n_cols), dtype=float)
        prev_dir = np.zeros(n_cols, dtype=float)
        held_w = np.zeros(n_cols, dtype=float)
        corr_factor = _portfolio_corr_factor(n_cols, cfg)
        per_coin_tvol = cfg.target_daily_vol / max(1.0, corr_factor)
        warmup = max(cfg.donchian_window, cfg.atr_window, cfg.vol_span) + 1
        gross_lev = cfg.max_gross_leverage
        single_cap = cfg.max_single_weight

        for t in range(warmup, n_rows):
            dv_row = dvol_mat[t]
            d_row = dir_mat[t]
            changed = d_row != prev_dir
            ok = ~np.isnan(dv_row) & (dv_row > 1e-6)
            act = changed & ok
            if np.any(act):
                sized = np.minimum(single_cap, per_coin_tvol / dv_row)
                held_w = np.where(act, np.sign(d_row) * sized, held_w)
                prev_dir = np.where(act, d_row, prev_dir)
            if cfg.fast_reduce_every > 0 and int(self.epoch_hours[t]) % cfg.fast_reduce_every == 0:
                stay = (~changed) & ok & (d_row != 0.0)
                if np.any(stay):
                    safe_dv = np.where(ok, dv_row, 1.0)
                    vol_cap_w = np.minimum(single_cap, per_coin_tvol / safe_dv)
                    shrink = stay & ((np.abs(held_w) - vol_cap_w) >= cfg.turnover_buffer)
                    if np.any(shrink):
                        held_w = np.where(shrink, np.sign(d_row) * vol_cap_w, held_w)
            gross = float(np.sum(np.abs(held_w)))
            w_mat[t] = held_w * (gross_lev / gross) if gross > gross_lev else held_w
        return pd.DataFrame(w_mat, index=self.closes.index, columns=self.closes.columns)

    def _supertrend_weights(self, cfg: FuturesProConfig, hours: int, mult: float) -> pd.DataFrame:
        daily_vol = self._bar_vol(cfg.vol_span, fill0=True) * np.sqrt(float(cfg.bars_per_day))
        brake_thr = cfg.st_vol_brake_threshold
        mkt_v = self._mkt_vol(cfg.vol_span, cfg.bars_per_day, fill0=True)
        med_v = self._med_vol(cfg.vol_span, cfg.bars_per_day, fill0=True)
        vr = (mkt_v / med_v).clip(lower=1.0)
        brake = np.where(vr > brake_thr, brake_thr / vr, 1.0)

        s1 = self._st_direction(cfg, hours, mult)
        corr_f = _portfolio_corr_factor(self.closes.shape[1], cfg)
        per_tvol = cfg.st_target_daily_vol / max(1.0, corr_f)
        w_1h = (s1 * (per_tvol / daily_vol)).clip(
            -cfg.max_single_weight, cfg.max_single_weight
        ).fillna(0.0)

        warmup = min(len(w_1h), max(cfg.st_warmup_bars, cfg.btc_slow_span))
        w_1h = w_1h.copy()
        w_1h.iloc[:warmup] = 0.0
        w_1h = w_1h.mul(brake, axis=0)
        w_1h = self._regime_attenuate(w_1h, cfg)

        epoch_hours = self.epoch_hours
        arr = w_1h.to_numpy(dtype=float)
        out = np.zeros_like(arr)
        cur = np.zeros(arr.shape[1], dtype=float)
        for t in range(warmup, len(arr)):
            tgt = arr[t]
            flip = np.sign(tgt) != np.sign(cur)
            if np.any(flip):
                cur = np.where(flip, tgt, cur)
            if cfg.fast_reduce_every > 0 and int(epoch_hours[t]) % cfg.fast_reduce_every == 0:
                same_sign = (np.sign(tgt) == np.sign(cur)) & (cur != 0.0)
                shrink = same_sign & ((np.abs(cur) - np.abs(tgt)) >= cfg.st_rebalance_buffer)
                if np.any(shrink):
                    cur = np.where(shrink, tgt, cur)
            if int(epoch_hours[t]) % cfg.rebalance_every == 0:
                cur = np.where(np.abs(tgt - cur) >= cfg.st_rebalance_buffer, tgt, cur)
            out[t] = cur
        res = pd.DataFrame(out, index=self.closes.index, columns=self.closes.columns)
        return self._cap_gross(res, cfg.max_gross_leverage)

    @staticmethod
    def _cap_gross(weights: pd.DataFrame, cap: float) -> pd.DataFrame:
        gross = weights.abs().sum(axis=1)
        mult = np.where(gross > cap, cap / np.maximum(gross, 1e-12), 1.0)
        return weights.mul(mult, axis=0)

    def weights(self, cfg: FuturesProConfig) -> pd.DataFrame:
        """Blend candidate weights; algebraically identical to generate_futures_pro_weights."""
        w1 = self._tsmom_weights(cfg)
        w2 = self._chandelier_weights(cfg)
        slow_blend = cfg.w_tsmom * w1 + cfg.w_chandelier * w2
        slow_blend = self._regime_attenuate(slow_blend, cfg)

        blended = slow_blend
        if cfg.w_supertrend_6h > 0.0:
            blended = blended + cfg.w_supertrend_6h * self._supertrend_weights(
                cfg, hours=6, mult=cfg.st_6h_mult
            )
        if cfg.w_supertrend_8h > 0.0:
            blended = blended + cfg.w_supertrend_8h * self._supertrend_weights(
                cfg, hours=8, mult=cfg.st_8h_mult
            )

        if cfg.use_dd_throttle:
            port_ret = (blended.shift(1).fillna(0.0) * self.rets).sum(axis=1)
            shadow_eq = (1.0 + port_ret.clip(lower=-0.5)).cumprod()
            peak_eq = shadow_eq.cummax()
            dd = (peak_eq - shadow_eq) / peak_eq.replace(0.0, np.nan)
            throttle = (
                (1.0 - ((dd - 0.15).clip(lower=0.0) / 0.20) * 0.55)
                .clip(lower=0.45, upper=1.0)
            )
            blended = blended.mul(throttle, axis=0)

        capped = self._cap_gross(blended, cfg.max_gross_leverage)
        if cfg.oversold_short_rsi_thr > 0.0 and not capped.empty:
            rsi_df = self._oversold_rsi(cfg.oversold_short_rsi_hours, cfg.oversold_short_rsi_period)
            capped, _ = apply_oversold_short_filter(capped, rsi_df, cfg)
        return capped

    # ---------------- vectorized PnL --------------------------------------
    def metrics(self, weights: pd.DataFrame) -> CoarseMetrics:
        c = self.costs
        w = weights.reindex(self.closes.index).fillna(0.0).to_numpy(dtype=float)
        r = self.rets.to_numpy(dtype=float)
        prev = np.vstack([np.zeros((1, w.shape[1])), w[:-1]])

        gross = (prev * r).sum(axis=1)
        turnover = np.abs(w - prev).sum(axis=1)
        cost = (c.taker_fee + c.slippage + c.execution_delay_bps / 10_000.0) * turnover
        settle = (self.epoch_hours % 8 == 0) & (np.arange(len(w)) > 0)
        funding = np.where(settle, prev.sum(axis=1) * c.funding_rate_8h, 0.0)
        net = gross - cost - funding

        liquidated = bool(np.any(net <= -0.99))
        if liquidated:
            return CoarseMetrics(-1.0, 1.0, 0.0, float(turnover.sum()), -10.0, True)
        eq = np.cumprod(1.0 + net)
        total_return = float(eq[-1] - 1.0)
        peak = np.maximum.accumulate(eq)
        max_dd = float(np.max((peak - eq) / peak))
        std = float(np.std(net))
        sharpe = (
            float(np.mean(net)) / std * np.sqrt(c.annualization_factor * c.bars_per_day)
            if std > 1e-12
            else 0.0
        )
        to_total = float(turnover.sum())
        score = total_return / (max_dd + 0.05) - 0.01 * to_total
        return CoarseMetrics(total_return, max_dd, sharpe, to_total, score, False)

    def score_cfg(self, cfg: FuturesProConfig) -> CoarseMetrics:
        return self.metrics(self.weights(cfg))

    def screen(
        self, cfgs: Iterable[FuturesProConfig], top_n: int = 20
    ) -> list[tuple[CoarseMetrics, FuturesProConfig]]:
        ranked = sorted(
            ((self.score_cfg(cfg), cfg) for cfg in cfgs),
            key=lambda x: x[0].score,
            reverse=True,
        )
        return ranked[:top_n]
