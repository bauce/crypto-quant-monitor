"""Shared whale-radar scoring with activity-normalized dynamic CVD thresholds."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

MAJOR_WHALE_SYMBOLS = frozenset({"BTC/USDT", "ETH/USDT"})
SCORE_BAND_ORDER = ("<60", "60-74", "75-84", "85+")


@dataclass(frozen=True)
class WhaleScoreResult:
    tone: Literal["bull", "bear", "neutral"]
    confidence: int
    bull_score: int
    bear_score: int
    cvd_ratio: float
    cvd_z: float
    dyn_min_cvd: float


def score_band(score: float | None) -> str:
    """Bucket a numeric radar score into standardized audit bands."""
    if score is None:
        return "unscored"
    v = float(score)
    if not math.isfinite(v):
        return "unscored"
    if v >= 85.0:
        return "85+"
    if v >= 75.0:
        return "75-84"
    if v >= 60.0:
        return "60-74"
    return "<60"


def score_whale_signal(
    *,
    symbol: str,
    cvd_15m: float,
    tot_usd_15m: float,
    tbr: float,
    vol_ratio: float,
    oi_chg_pct: float,
    ret_15m_pct: float,
    c_now: float,
    vwap_3h: float,
    top_ls_delta: float,
    obi: float,
    med_vol_15m: float,
    hist_cvd_abs_std: float = 0.0,
    use_dynamic_threshold: bool = True,
) -> WhaleScoreResult:
    """Score 5-pillar whale flow using either dynamic activity-normalized or legacy USD gates."""
    is_major = symbol in MAJOR_WHALE_SYMBOLS
    floor_usd = 50_000.0 if is_major else 15_000.0
    base_vol = (
        max(0.0, float(med_vol_15m))
        if med_vol_15m is not None and math.isfinite(float(med_vol_15m))
        else 0.0
    )
    std_val = (
        max(0.0, float(hist_cvd_abs_std))
        if hist_cvd_abs_std is not None and math.isfinite(float(hist_cvd_abs_std))
        else 0.0
    )
    if use_dynamic_threshold:
        dyn_min_cvd = max(floor_usd, 0.12 * base_vol)
    else:
        dyn_min_cvd = 2_000_000.0 if is_major else 400_000.0

    core_inputs = (
        cvd_15m,
        tot_usd_15m,
        tbr,
        vol_ratio,
        oi_chg_pct,
        ret_15m_pct,
        c_now,
        vwap_3h,
    )
    if not all(x is not None and math.isfinite(float(x)) for x in core_inputs) or c_now <= 0.0:
        return WhaleScoreResult(
            tone="neutral",
            confidence=0,
            bull_score=0,
            bear_score=0,
            cvd_ratio=0.0,
            cvd_z=0.0,
            dyn_min_cvd=dyn_min_cvd,
        )

    top_ls_val = (
        float(top_ls_delta)
        if top_ls_delta is not None and math.isfinite(float(top_ls_delta))
        else 0.0
    )
    obi_val = float(obi) if obi is not None and math.isfinite(float(obi)) else 0.0

    if use_dynamic_threshold:
        cvd_scale = max(std_val, 0.05 * base_vol, floor_usd)
        cvd_z = abs(cvd_15m) / cvd_scale if cvd_scale > 0.0 else 0.0
    else:
        cvd_z = 0.0

    cvd_ratio = abs(cvd_15m) / tot_usd_15m if tot_usd_15m > 0.0 else 0.0
    vol_pts = (
        20
        if vol_ratio >= 2.2
        else (14 if vol_ratio >= 1.5 else (6 if vol_ratio >= 1.2 else 0))
    )
    oi_pts = (
        25
        if oi_chg_pct >= 0.30
        else (20 if oi_chg_pct >= 0.15 else (12 if oi_chg_pct >= 0.10 else 0))
    )

    dir_scores: dict[int, int] = {}
    for d in (+1, -1):
        s_cvd = d * cvd_15m
        s_tbr = tbr if d > 0 else (1.0 - tbr)
        s_ret = d * ret_15m_pct
        s_top = d * top_ls_val
        s_obi = d * obi_val
        z_ok = (not use_dynamic_threshold) or (cvd_z >= 1.5)
        cvd_p = (
            25
            if (s_cvd >= dyn_min_cvd and z_ok and s_tbr >= 0.56)
            else (12 if (s_cvd > 0 and s_tbr >= 0.53) else 0)
        )
        brk_p = 10 if s_ret >= 0.25 else (5 if s_ret >= 0.15 else 0)
        above_vwap = (d > 0 and c_now > vwap_3h) or (d < 0 and c_now < vwap_3h)
        vwap_p = 5 if above_vwap else 0
        top_p = 10 if s_top >= 0.015 else (5 if s_top > 0.0 else 0)
        obi_p = 5 if s_obi >= 0.10 else 0
        sc = cvd_p + vol_pts + oi_pts + brk_p + vwap_p + top_p + obi_p
        if not (oi_chg_pct >= 0.10 and vol_ratio >= 1.5 and s_ret >= 0.20 and s_tbr >= 0.56):
            sc = min(sc, 65)
        dir_scores[d] = sc

    bull_score = dir_scores[+1]
    bear_score = dir_scores[-1]
    if bull_score > bear_score and bull_score >= 60:
        tone: Literal["bull", "bear", "neutral"] = "bull"
        confidence = int(bull_score)
    elif bear_score > bull_score and bear_score >= 60:
        tone = "bear"
        confidence = int(bear_score)
    else:
        tone = "neutral"
        confidence = int(max(bull_score, bear_score))

    return WhaleScoreResult(
        tone=tone,
        confidence=confidence,
        bull_score=bull_score,
        bear_score=bear_score,
        cvd_ratio=cvd_ratio,
        cvd_z=cvd_z,
        dyn_min_cvd=dyn_min_cvd,
    )
