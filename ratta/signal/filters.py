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
    return ss.resample_poly(x, up=1, down=4, axis=-1, padtype="edge")   # not zeros: PLETH and ART have a large mean


def windows(n_samples: int, fs: float, window_s: float) -> np.ndarray:
    """Start indices of non-overlapping windows that fit completely."""
    L = int(round(fs * window_s))
    return np.arange(0, n_samples - L + 1, L, dtype=np.int64)


def model_input(ecg: np.ndarray, ppg: np.ndarray, cfg) -> tuple[np.ndarray, np.ndarray]:
    """Model input at 125 Hz from unfiltered windows (..., L): band-pass inside the
    window, then zero mean and unit SD per window and channel, so the units and gain
    of the recording do not matter. Returns (..., 2, L) float32 and an ok mask
    (False where a channel is missing or flat)."""
    m, fs = cfg.model_input, cfg.window.fs_model
    out, ok = [], True
    for x, band in ((ecg, m.ecg_band), (ppg, m.ppg_band)):
        x = np.asarray(x, np.float64)
        fin = np.isfinite(x).all(-1)
        y = filt_window(np.where(fin[..., None], x, 0.0), fs, *band, order=m.filter_order)
        y = y - y.mean(-1, keepdims=True)
        sd = y.std(-1, keepdims=True)
        good = fin & (sd[..., 0] > 1e-6 * (1 + np.abs(np.where(fin[..., None], x, 0)).max(-1)))
        y = np.clip(y / np.where(sd > 0, sd, 1), -m.clip_sd, m.clip_sd)
        out.append(np.where(good[..., None], y, 0.0))
        ok = ok & good
    return np.stack(out, axis=-2).astype(np.float32), np.asarray(ok)
