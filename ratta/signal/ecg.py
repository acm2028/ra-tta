"""ECG R-peaks and the ECG -> arterial alignment check (plan 6.3)."""
from __future__ import annotations

import numpy as np


def r_peaks(ecg: np.ndarray, fs: float, chunk_s: float = 600.0) -> np.ndarray:
    """R-peak sample indices with NeuroKit2, processed in chunks with 2 s overlap
    so long surgical records fit in memory. NaN stretches are skipped."""
    import neurokit2 as nk

    x = np.asarray(ecg, dtype=np.float64)
    n = len(x)
    step, ov = int(chunk_s * fs), int(2 * fs)
    out = []
    for s in range(0, n, step):
        a, b = max(0, s - ov), min(n, s + step + ov)
        seg = x[a:b]
        if np.isnan(seg).mean() > 0.5 or (b - a) < 5 * fs:
            continue
        seg = np.where(np.isfinite(seg), seg, np.nanmedian(seg))
        try:
            clean = nk.ecg_clean(seg, sampling_rate=int(fs))
            _, info = nk.ecg_peaks(clean, sampling_rate=int(fs), correct_artifacts=False)
        except Exception:
            continue
        pk = np.asarray(info["ECG_R_Peaks"], dtype=np.int64) + a
        out.append(pk[(pk >= s) & (pk < min(n, s + step))])
    if not out:
        return np.array([], np.int64)
    pk = np.unique(np.concatenate(out))
    keep = np.isfinite(x[pk])
    return pk[keep]


def ecg_to_art_lags(rpk: np.ndarray, art_upstroke: np.ndarray, fs: float,
                    max_lag_s: float = 0.8) -> np.ndarray:
    """For each R-peak, the lag (s) to the first arterial upstroke after it
    within max_lag_s; NaN if none. One-to-one: an upstroke is used once."""
    lags = np.full(len(rpk), np.nan)
    j = 0
    used = -1
    for i, r in enumerate(rpk):
        while j < len(art_upstroke) and art_upstroke[j] <= r:
            j += 1
        if j < len(art_upstroke) and j != used:
            lag = (art_upstroke[j] - r) / fs
            nxt = rpk[i + 1] if i + 1 < len(rpk) else np.inf
            if lag <= max_lag_s and art_upstroke[j] < nxt + 0.5 * fs:
                lags[i] = lag
                used = j
    return lags


def alignment_check(rpk: np.ndarray, lags: np.ndarray, fs: float, cfg_a) -> dict:
    """Plausible and stable R->arterial lag: per-minute medians must lie in
    lag_range_s with IQR <= max_lag_iqr_s."""
    ok = np.isfinite(lags)
    frac = float(ok.mean()) if len(lags) else 0.0
    if ok.sum() < 30:
        return {"pass": False, "reason": "too_few_matched_beats", "matched_fraction": frac}
    minute = (rpk[ok] / fs // 60).astype(int)
    lg = lags[ok]
    meds = np.array([np.median(lg[minute == m]) for m in np.unique(minute) if (minute == m).sum() >= 10])
    if len(meds) < 5:
        return {"pass": False, "reason": "too_few_minutes", "matched_fraction": frac}
    med = float(np.median(meds))
    iqr = float(np.subtract(*np.percentile(meds, [75, 25])))
    lo, hi = cfg_a["lag_range_s"]
    passed = (lo <= med <= hi) and iqr <= cfg_a["max_lag_iqr_s"] and frac >= cfg_a["min_matched_fraction"]
    reason = None if passed else (
        "lag_out_of_range" if not (lo <= med <= hi) else
        "lag_unstable" if iqr > cfg_a["max_lag_iqr_s"] else "low_match_fraction")
    return {"pass": bool(passed), "reason": reason, "median_lag_s": med, "minute_lag_iqr_s": iqr,
            "matched_fraction": frac, "n_minutes": int(len(meds))}
