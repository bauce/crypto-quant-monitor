"""Causal signal denoising and short-horizon drift estimation.

A lightweight one-dimensional constant-velocity Kalman filter. It smooths a noisy
series (prices, CVD, volume, ...) and estimates the local trend slope (velocity),
which doubles as a one-step-ahead conditional drift forecast. Strictly causal:
observation at index ``t`` only ever influences outputs at index ``>= t``.
"""

from __future__ import annotations

import numpy as np


def kalman_filter(
    series: np.ndarray,
    *,
    q: float = 1e-4,
    r: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Run a 1-D constant-velocity Kalman filter over ``series``.

    State is ``[level, velocity]``: the level tracks the signal, the velocity tracks
    its local slope (per-step drift). Returns ``(level, velocity)`` of the same
    length as the input.

    Parameters
    ----------
    series:
        1-D array of observations (e.g. log prices).
    q:
        Process-noise variance (higher -> filter tracks changes faster but keeps
        more noise).
    r:
        Measurement-noise variance (higher -> smoother, but lags more).
    """
    values = np.asarray(series, dtype=float)
    n = len(values)
    if n == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    level = np.empty(n, dtype=float)
    velocity = np.empty(n, dtype=float)

    # State [level, velocity]; constant-velocity transition, position-only measurement.
    x = np.array([values[0], 0.0], dtype=float)
    p = np.eye(2, dtype=float)
    f = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=float)
    h = np.array([1.0, 0.0], dtype=float)
    q_mat = np.diag([q, q])
    identity = np.eye(2, dtype=float)

    for t in range(n):
        # Predict.
        x = f @ x
        p = f @ p @ f.T + q_mat
        # Update.
        innovation = values[t] - h @ x
        s = float(h @ p @ h.T) + r
        gain = (p @ h.T) / s  # shape (2,)
        x = x + gain * innovation
        p = (identity - np.outer(gain, h)) @ p

        level[t] = x[0]
        velocity[t] = x[1]

    return level, velocity


def kalman_denoise(
    series: np.ndarray,
    *,
    q: float = 1e-4,
    r: float = 1e-3,
) -> np.ndarray:
    """Return only the smoothed level (denoised signal)."""
    level, _ = kalman_filter(series, q=q, r=r)
    return level


def kalman_velocity(
    series: np.ndarray,
    *,
    q: float = 1e-4,
    r: float = 1e-3,
) -> np.ndarray:
    """Return only the estimated local slope (drift), useful as a forecast proxy."""
    _, velocity = kalman_filter(series, q=q, r=r)
    return velocity
