"""Arterial pressure beat detection and BP targets (plan 6.3).

Per beat: SBP = the beat's maximum, DBP = the minimum at its foot.
Per window: medians over valid beats (at least `min_valid_beats`).
Rejection: physiological ranges, pulse pressure, flat-line / flush / zeroing,
saturation, beat-to-beat SBP range. Windows without a reliable target are kept
for label-free adaptation but excluded from training and scoring.
"""
from __future__ import annotations

import numpy as np
from scipy import signal as ss

from .filters import butter_band


def detect_abp_beats(abp: np.ndarray, fs: float, min_ibi_s: float = 0.3) -> dict:
    """Return per-beat sample indices: foot (minimum before the upstroke),
    upstroke (maximum first derivative) and peak (maximum after it), located on
    a 15 Hz low-passed copy; amplitudes are read later from the raw signal."""
    x = np.asarray(abp, dtype=np.float64)
    good = np.isfinite(x)
    if good.sum() < fs * 2:
        return {"foot": np.array([], int), "peak": np.array([], int), "upstroke": np.array([], int)}
    xf = np.where(good, x, np.nanmedian(x))
    lp = ss.sosfiltfilt(butter_band(fs, None, 15.0, 4), xf)
    d1 = np.gradient(lp)
    # upstrokes: peaks of the first derivative
    prom = max(np.nanpercentile(d1, 99) * 0.3, 1e-6)
    up, _ = ss.find_peaks(d1, distance=int(min_ibi_s * fs), prominence=prom)
    feet, peaks, ups = [], [], []
    for i, u in enumerate(up):
        lo = up[i - 1] if i > 0 else max(0, u - int(1.5 * fs))
        hi = up[i + 1] if i + 1 < len(up) else min(len(x), u + int(1.5 * fs))
        f = lo + int(np.argmin(lp[lo:u + 1]))            # foot: minimum before the upstroke
        # peak: maximum in the first 60% of the interval to the next upstroke, so
        # the next beat's (or an artifact's) rise is never taken as this beat's peak
        hi2 = u + max(2, int(0.6 * (hi - u)))
        p = u + int(np.argmax(lp[u:hi2]))
        if not (f < u < p):
            continue
        feet.append(f)
        ups.append(u)
        peaks.append(p)
    return {"foot": np.array(feet, int), "peak": np.array(peaks, int), "upstroke": np.array(ups, int)}


def beat_values(abp: np.ndarray, beats: dict, fs: float, cfg_t) -> dict:
    x = np.asarray(abp, dtype=np.float64)
    f, p = beats["foot"], beats["peak"]
    if len(f) == 0:
        return {"sbp": np.array([]), "dbp": np.array([]), "valid": np.array([], bool), "t": np.array([])}
    # amplitudes from a lightly smoothed copy to avoid single-sample spikes
    k = max(1, int(0.01 * fs))
    sm = np.convolve(np.nan_to_num(x, nan=np.nanmedian(x)), np.ones(k) / k, mode="same")
    sbp, dbp = sm[p], sm[f]
    pp = sbp - dbp
    ibi = np.diff(f, prepend=f[0] - int(fs)) / fs
    valid = (
        (sbp >= cfg_t["sbp_range"][0]) & (sbp <= cfg_t["sbp_range"][1])
        & (dbp >= cfg_t["dbp_range"][0]) & (dbp <= cfg_t["dbp_range"][1])
        & (pp >= cfg_t["min_pulse_pressure"])
        & (ibi >= cfg_t["min_beat_interval_s"]) & (ibi <= cfg_t["max_beat_interval_s"])
        & np.isfinite(x[p]) & np.isfinite(x[f])
    )
    return {"sbp": sbp, "dbp": dbp, "valid": valid, "t": p / fs}


def window_artifacts(seg: np.ndarray, fs: float, cfg_t) -> str | None:
    """Reason string if the window must be rejected, else None."""
    if np.isnan(seg).mean() > 0.01:
        return "missing_samples"
    s = np.nan_to_num(seg, nan=np.nanmedian(seg))
    if (s >= cfg_t["saturation_high"]).any() or (s <= cfg_t["saturation_low"]).any():
        return "saturation"
    run = int(cfg_t["flat_run_s"] * fs)
    if len(s) >= run:
        # sustained non-pulsatile pressure (flat line, flush, zeroing):
        # peak-to-peak below flat_pp over any run of flat_run_s seconds
        n = len(s) // run * run
        blocks = s[:n].reshape(-1, run)
        if (np.ptp(blocks, axis=1) < cfg_t["flat_pp_mmhg"]).any():
            return "flat_or_flush"
        # also check the blocks offset by half a run
        h = run // 2
        if len(s) - h >= run:
            n2 = (len(s) - h) // run * run
            b2 = s[h:h + n2].reshape(-1, run)
            if (np.ptp(b2, axis=1) < cfg_t["flat_pp_mmhg"]).any():
                return "flat_or_flush"
    return None


def window_targets(abp: np.ndarray, fs: float, starts: np.ndarray, L: int, cfg_t,
                   beats: dict | None = None) -> list[dict]:
    """Targets for windows [s, s+L). Beats are detected once on the whole record
    (targets are offline labels, not deployment-time processing)."""
    beats = beats if beats is not None else detect_abp_beats(abp, fs, cfg_t["min_beat_interval_s"])
    bv = beat_values(abp, beats, fs, cfg_t)
    pk = beats["peak"]
    rows = []
    for s in starts:
        e = s + L
        r = {"start": int(s), "sbp": np.nan, "dbp": np.nan, "n_beats": 0, "reject": None}
        reason = window_artifacts(abp[s:e], fs, cfg_t)
        sel = (pk >= s) & (pk < e) & (beats["foot"] >= s)   # beats fully inside the window
        ok = sel & bv["valid"]
        r["n_beats"] = int(ok.sum())
        if reason is None and r["n_beats"] < cfg_t["min_valid_beats"]:
            reason = "too_few_beats"
        if reason is None:
            sb = bv["sbp"][ok]
            if np.ptp(sb) > cfg_t["max_beat_sbp_range"]:
                reason = "sbp_range"
            else:
                r["sbp"] = float(np.median(sb))
                r["dbp"] = float(np.median(bv["dbp"][ok]))
        r["reject"] = reason
        rows.append(r)
    return rows
