"""Pulse-wave fiducials within one completed window (plan 5.1, 5.8 feature table).

The same function is applied to PLETH and to ART, so each PPG fiducial is compared
with the corresponding arterial fiducial located by the same method. Only samples
inside the window are used; pulses cut by a window edge are discarded.
"""
from __future__ import annotations

import numpy as np
from scipy import signal as ss

from .filters import filt_window

COLS = ("foot", "upstroke", "peak", "rt", "pw50", "amp")


def pulse_fiducials(x: np.ndarray, fs: float, cfg_p) -> dict[str, np.ndarray]:
    """Times are seconds from the window start. foot: intersecting tangents;
    upstroke: maximum first derivative, parabolic refinement; peak: first local
    maximum after it; rt = peak - foot; pw50: width at half amplitude."""
    empty = {k: np.array([]) for k in COLS}
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all() or np.ptp(x) == 0:
        return empty
    y = filt_window(x, fs, *cfg_p["band_hz"], order=cfg_p["filter_order"])
    d = np.gradient(y) * fs
    pos = d[d > 0]
    if not len(pos):
        return empty
    up, _ = ss.find_peaks(d, distance=max(1, int(cfg_p["min_ibi_s"] * fs)),
                          height=cfg_p["min_slope_frac"] * np.percentile(d, 98))
    out = []
    for i, u in enumerate(up):
        lo = up[i - 1] if i else 0
        hi = up[i + 1] if i + 1 < len(up) else len(y) - 1
        m = lo + int(np.argmin(y[lo:u + 1]))                     # minimum before the upstroke
        if m == 0 or m >= u:                                     # cut by the window edge
            continue
        pk = ss.argrelmax(y[u:hi + 1])[0]
        if not len(pk):
            continue
        p = u + int(pk[0])
        foot = u / fs - (y[u] - y[m]) / d[u]                    # tangent meets the horizontal at the minimum
        a, b, c = d[u - 1], d[u], d[u + 1]
        den = a - 2 * b + c
        ups = (u + (0.5 * (a - c) / den if den != 0 else 0.0)) / fs
        amp = y[p] - y[m]
        if amp <= 0:
            continue
        rt = p / fs - foot
        rt = rt if cfg_p["rt_range_s"][0] <= rt <= cfg_p["rt_range_s"][1] else np.nan
        out.append((foot, ups, p / fs, rt, _pw50(y, m, u, p, hi, fs), amp))
    if not out:
        return empty
    return dict(zip(COLS, np.array(out, float).T))


def _pw50(y, m, u, p, hi, fs) -> float:
    half = y[m] + 0.5 * (y[p] - y[m])
    r = np.flatnonzero((y[m:p] < half) & (y[m + 1:p + 1] >= half))
    f = np.flatnonzero((y[p:hi] >= half) & (y[p + 1:hi + 1] < half))
    if not len(r) or not len(f):
        return np.nan
    i, j = m + r[-1], p + f[0]
    t_up = i + (half - y[i]) / (y[i + 1] - y[i])
    t_dn = j + (y[j] - half) / (y[j] - y[j + 1])
    return float((t_dn - t_up) / fs)


def ppg_quality(x: np.ndarray, fs: float, feet_s: np.ndarray, cfg_p, min_beats: int) -> float:
    """Median correlation of each pulse with the window's average pulse (template
    matching after Orphanidou et al. 2015); NaN with fewer than min_beats pulses."""
    if len(feet_s) < min_beats + 1:
        return np.nan
    y = filt_window(np.asarray(x, float), fs, *cfg_p["band_hz"], order=cfg_p["filter_order"])
    f = np.round(feet_s * fs).astype(int)
    ln = np.diff(f)
    med = np.median(ln)
    ok = np.abs(ln - med) <= cfg_p["max_beat_len_dev"] * med
    ok &= f[:-1] >= 0                                        # a tangent foot can lie before the window: that pulse is cut
    if ok.sum() < min_beats:
        return np.nan
    grid = np.linspace(0, 1, 100)
    P = np.array([np.interp(grid, np.linspace(0, 1, n), y[s:s + n]) for s, n in zip(f[:-1][ok], ln[ok])])
    P -= P.mean(1, keepdims=True)
    sd = np.linalg.norm(P, axis=1)
    T = P.mean(0)
    if (sd == 0).any() or np.linalg.norm(T) == 0:
        return np.nan
    return float(np.median(P @ T / (sd * np.linalg.norm(T))))
