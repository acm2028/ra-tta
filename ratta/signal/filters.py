"""Window-based filtering (plan 5.1).

Each completed window is filtered on its own samples only (zero-phase,
forward-backward), with reflection padding to reduce edge effects. No sample
from a later window is ever used, so a reading is available at the end of its
window plus compute time.
"""
from __future__ import annotations

import numpy as np
from scipy import signal as ss


def butter_band(fs: float, lo: float | None, hi: float | None, order: int = 4):
    nyq = fs / 2.0
    if lo and hi:
        return ss.butter(order, [lo / nyq, hi / nyq], btype="band", output="sos")
    if hi:
        return ss.butter(order, hi / nyq, btype="low", output="sos")
    return ss.butter(order, lo / nyq, btype="high", output="sos")


def filt_window(x: np.ndarray, fs: float, lo: float | None, hi: float | None,
                order: int = 4, causal: bool = False) -> np.ndarray:
    """Filter one window (last axis). causal=True is the ablation (plan 5.1)."""
    sos = butter_band(fs, lo, hi, order)
    if causal:
        return ss.sosfilt(sos, x, axis=-1)
    padlen = min(x.shape[-1] - 1, int(fs))  # up to 1 s reflection padding
    return ss.sosfiltfilt(sos, x, axis=-1, padtype="even", padlen=padlen)


def resample_500_to_125(x: np.ndarray) -> np.ndarray:
    """Anti-aliased decimation by 4 (FIR, zero-phase) along the last axis."""
    return ss.resample_poly(x, up=1, down=4, axis=-1)


def windows(n_samples: int, fs: float, window_s: float) -> np.ndarray:
    """Start indices of non-overlapping windows that fit completely."""
    L = int(round(fs * window_s))
    return np.arange(0, n_samples - L + 1, L, dtype=np.int64)
