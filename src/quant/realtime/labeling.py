"""Triple-barrier labeling for 1-minute bars (López de Prado style).

Used offline (or by a delayed labeling job) to attach ground-truth outcomes to
signal-ledger rows: given an entry timestamp, a direction hypothesis, and an
ATR-derived barrier width, determine which barrier was touched first within the
horizon. Also records forward returns at 5/15/30/60 minutes for later analysis.

Conservatism rules (no optimistic benefit of the doubt):
- If both barriers are touched inside the SAME 1m bar (high and low both cross
  the barrier), the label is 0 (unknown/ambiguous) rather than guessing.
- If neither barrier is touched by the vertical barrier, the label is the sign
  of the close-vs-entry return, and 0 if exactly flat.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def atr_1m(df: pd.DataFrame, period: int = 14) -> float:
    """Simple ATR over 1m bars. `df` needs high/low/close columns."""
    if len(df) < period + 1:
        return 0.0
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    prev_close = df["close"].astype(float).shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return float(tr.iloc[-period:].mean())


@dataclass(frozen=True)
class BarrierLabel:
    label: int  # +1 up barrier first, -1 down barrier first, 0 ambiguous/flat
    touched: str  # "up" | "down" | "both_same_bar" | "vertical" | "no_data"
    exit_offset_min: int  # minutes from entry to barrier touch (vertical = horizon)
    barrier_width: float  # k * ATR, in price units
    ret_5m: float | None
    ret_15m: float | None
    ret_30m: float | None
    ret_60m: float | None


def label_triple_barrier(
    df: pd.DataFrame,
    entry_ts_ms: int,
    *,
    atr: float,
    k_atr: float = 1.5,
    horizon_min: int = 15,
) -> BarrierLabel | None:
    """Label an entry at `entry_ts_ms` (bar-open epoch ms) against ±k·ATR
    barriers within `horizon_min` minutes.

    `df` must be 1m bars sorted by a DatetimeIndex or an int ms index; the entry
    bar itself is excluded from barrier scanning (position is assumed filled at
    the entry bar close, so scanning starts from the NEXT bar). Returns None
    when there is no data at all around the entry timestamp.
    """
    if atr <= 0.0 or horizon_min <= 0:
        return None
    ms = _index_to_ms(df)
    if ms is None or len(ms) == 0:
        return None
    pos = int(np.searchsorted(ms, entry_ts_ms, side="left"))
    if pos >= len(ms) or ms[pos] != entry_ts_ms:
        # entry bar must exist; refuse to guess
        return None
    entry_price = float(df["close"].iloc[pos])
    if not np.isfinite(entry_price) or entry_price <= 0.0:
        return None

    width = k_atr * atr
    up_bar = entry_price + width
    dn_bar = entry_price - width

    end = pos + horizon_min
    window = df.iloc[pos + 1 : end + 1]

    def _fwd(minutes: int) -> float | None:
        target = entry_ts_ms + minutes * 60_000
        i = int(np.searchsorted(ms, target, side="left"))
        if i >= len(ms) or ms[i] != target:
            return None
        px = float(df["close"].iloc[i])
        if px <= 0.0:
            return None
        return px / entry_price - 1.0

    rets = (_fwd(5), _fwd(15), _fwd(30), _fwd(60))

    highs = window["high"].astype(float).to_numpy()
    lows = window["low"].astype(float).to_numpy()
    for j in range(len(highs)):
        hit_up = highs[j] >= up_bar
        hit_dn = lows[j] <= dn_bar
        if hit_up and hit_dn:
            return BarrierLabel(0, "both_same_bar", j + 1, width, *rets)
        if hit_up:
            return BarrierLabel(1, "up", j + 1, width, *rets)
        if hit_dn:
            return BarrierLabel(-1, "down", j + 1, width, *rets)

    if len(window) < horizon_min:
        return None  # not enough future data yet -> unlabeled, retry later
    final_close = float(window["close"].iloc[-1])
    r = final_close / entry_price - 1.0
    label = 1 if r > 0 else -1 if r < 0 else 0
    return BarrierLabel(label, "vertical", horizon_min, width, *rets)


def _index_to_ms(df: pd.DataFrame) -> np.ndarray | None:
    idx = df.index
    if isinstance(idx, pd.DatetimeIndex):
        return (idx.asi8 // 1_000_000).to_numpy()
    if isinstance(idx, pd.Index) and pd.api.types.is_integer_dtype(idx):
        return idx.to_numpy(dtype=np.int64)
    return None
