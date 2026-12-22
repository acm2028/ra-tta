"""PAT: delay-aware one-to-one beat matching and timing flags (plan 5.1, fast-track).

Absolute PAT contains the device delay and is never used as evidence; only
within-record changes are.
"""
from __future__ import annotations

import numpy as np


def record_lag(r_t: list[np.ndarray], f_t: list[np.ndarray], bin_s=0.01, max_lag_s=1.5) -> dict:
    """Mode (bin_s bins) of all fiducial-minus-R lags in (0, max_lag_s], pooled over
    windows. `runner_up` is the largest count more than 0.1 s away relative to the
    mode: near 1 means the pulse cycle is ambiguous (a steady heart rate makes
    lag and lag + RR equally sharp)."""
    lags = [((f[None, :] - r[:, None]).ravel()) for r, f in zip(r_t, f_t) if len(r) and len(f)]
    lags = np.concatenate(lags) if lags else np.array([])
    lags = lags[(lags > 0) & (lags <= max_lag_s)]
    if len(lags) < 50:
        return {"lag_s": np.nan, "runner_up": np.nan, "n": int(len(lags))}
    h, e = np.histogram(lags, bins=np.arange(0, max_lag_s + bin_s, bin_s))
    k = int(np.argmax(h))
    c = 0.5 * (e[:-1] + e[1:])
    far = np.abs(c - c[k]) > 0.1
    return {"lag_s": float(c[k]), "runner_up": float(h[far].max() / h[k]), "n": int(len(lags))}


def match_beats(r_t: np.ndarray, f_t: np.ndarray, lag_s: float, tol_s=0.15, tol_rr=0.4) -> np.ndarray:
    """For each R-peak the index of its fiducial, or -1. Nearest to r + lag within
    +-min(tol_s, tol_rr * median RR); a fiducial claimed twice stays with the
    R-peak whose expected time is nearer."""
    out = np.full(len(r_t), -1)
    if len(r_t) < 2 or not len(f_t) or not np.isfinite(lag_s):
        return out
    tol = min(tol_s, tol_rr * float(np.median(np.diff(r_t))))
    D = np.abs(f_t[None, :] - (r_t[:, None] + lag_s))
    j = D.argmin(1)
    d = D[np.arange(len(r_t)), j]
    for i in np.argsort(d):
        if d[i] <= tol and j[i] not in out:
            out[i] = j[i]
    return out


def frame_period(pleth: np.ndarray, fs: float, max_s=0.06, min_strength=0.2) -> dict:
    """Oximeter frame period from the periodicity of sample-to-sample changes in the
    raw PLETH (plan 5.1 step 2). No frame rate is assumed: period is NaN when no
    autocorrelation peak stands at least min_strength above the dip before it."""
    x = np.asarray(pleth, float)
    d = np.abs(np.diff(x[np.isfinite(x)]))
    d = d - np.convolve(d, np.ones(101) / 101, "same")           # remove the slow pulse envelope
    if len(d) < fs * 10 or d.std() == 0:
        return {"period_s": np.nan, "strength": 0.0}
    n = int(max_s * fs)
    ac = np.array([np.mean(d[k:] * d[:len(d) - k]) for k in range(n + 1)]) / np.mean(d * d)
    pk = [k for k in range(2, n) if ac[k] >= ac[k - 1] and ac[k] > ac[k + 1]
          and ac[k] - ac[1:k].min() >= min_strength]             # a smooth signal has no such dip
    if not pk:
        return {"period_s": np.nan, "strength": 0.0}
    top = max(ac[k] for k in pk)
    k = next(k for k in pk if ac[k] >= 0.8 * top)                # fundamental, not a multiple
    den = ac[k - 1] - 2 * ac[k] + ac[k + 1]
    kk = k + (0.5 * (ac[k - 1] - ac[k + 1]) / den if den != 0 else 0)
    return {"period_s": float(kk / fs), "strength": float(ac[k] - ac[1:k].min())}


def pat_steps(pat: np.ndarray, size_range_s, hold=10, z=4.0) -> np.ndarray:
    """Indices i where PAT jumps between beat i-1 and i by a size inside
    size_range_s, sharply, with the new level held for `hold` beats."""
    x = np.asarray(pat, float)
    hits = []
    if len(x) < 2 * hold:
        return np.array([], int)
    for i in range(hold, len(x) - hold + 1):
        a, b = x[i - hold:i], x[i:i + hold]
        ma, mb = np.median(a), np.median(b)
        step = abs(mb - ma)
        if not size_range_s[0] <= step <= size_range_s[1]:
            continue
        noise = 1.4826 * max(np.median(np.abs(a - ma)), np.median(np.abs(b - mb)), 2.5e-4)
        sharp = abs(x[i - 1] - ma) < 0.35 * step and abs(x[i] - mb) < 0.35 * step
        if sharp and step >= z * noise:
            hits.append((i, step / noise))
    keep: list[tuple] = []
    for h in hits:                                               # one hit per step
        if keep and h[0] - keep[-1][0] < hold:
            if h[1] > keep[-1][1]:
                keep[-1] = h
        else:
            keep.append(h)
    return np.array([h[0] for h in keep], int)
