"""Signal-quality level of one completed 10-s window (plan 5.2)."""
from __future__ import annotations

import numpy as np

from .ecg import r_peaks
from .pulse import ppg_quality, pulse_fiducials


def ecg_class(seg, rpk, fs):
    """Zhao and Zhang (2018) class; 'error' is counted in the report, never hidden."""
    import neurokit2 as nk
    if len(rpk) < 3:
        return "Unacceptable"
    try:
        return str(nk.ecg_quality(nk.ecg_clean(seg, sampling_rate=int(fs)), rpeaks=rpk, sampling_rate=int(fs),
                                  method="zhao2018", approach="fuzzy"))
    except Exception:
        return "error"


def longest_gap(x):
    b = np.flatnonzero(np.diff(np.r_[0, ~np.isfinite(x), 0]))
    return int((b[1::2] - b[::2]).max()) if len(b) else 0


def window_quality(e: np.ndarray, x: np.ndarray, fs: float, cfg) -> dict:
    """level: abstain | inference | adaptation. Short gaps are interpolated; a window
    with a longer one is 'gap' and abstains. Also returns the filled signals, R-peaks
    and PPG fiducials so later steps do not recompute them."""
    r = {"level": "abstain", "gap": False}
    if max(longest_gap(e), longest_gap(x)) > cfg.pat.max_gap_s * fs:
        r["gap"] = True
        return r
    e, x = (np.interp(np.arange(len(v)), np.flatnonzero(np.isfinite(v)), v[np.isfinite(v)]) for v in (e, x))
    f = pulse_fiducials(x, fs, cfg.pulse)
    q = ppg_quality(x, fs, f["foot"], cfg.pulse, cfg.quality.min_template_beats)
    rp = r_peaks(e, fs, chunk_s=cfg.window.window_s)
    ec = ecg_class(e, rp, fs)
    r.update(ecg_class=ec, ppg_q=q, ecg=e, ppg_filled=x, rp=rp, fid=f)
    if ec not in ("Unacceptable", "error") and q >= cfg.quality.q1:
        r["level"] = "adaptation" if ec == "Excellent" and q >= cfg.quality.q2 else "inference"
    return r
