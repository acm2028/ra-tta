"""Synthetic signals and fake PulseDB files for tests (no network needed)."""
from __future__ import annotations

import re

import h5py
import numpy as np


def synth_record(dur_s=300, fs=500, hr=72, sbp=120.0, dbp=75.0, lag_s=0.20, ppg_lag_s=0.65,
                 sbp_trend=0.0, seed=0):
    """ECG-like spikes, arterial pulses and PPG pulses with a known R->upstroke lag.
    sbp_trend: mmHg per minute added to SBP (and half to DBP)."""
    rng = np.random.default_rng(seed)
    n = int(dur_s * fs)
    t = np.arange(n) / fs
    rr = 60.0 / hr
    beats = np.arange(0.5, dur_s - 1.5, rr) + rng.normal(0, 0.01, size=len(np.arange(0.5, dur_s - 1.5, rr)))
    ecg = rng.normal(0, 0.02, n)
    art = np.zeros(n)
    ppg = np.zeros(n)
    true = []
    for b in beats:
        i = int(b * fs)
        w = np.arange(-10, 11)
        ecg[np.clip(i + w, 0, n - 1)] += np.exp(-(w / 3.0) ** 2) * 1.0
        s = sbp + sbp_trend * b / 60.0
        d = dbp + 0.5 * sbp_trend * b / 60.0
        true.append((b, s, d))
        # pressure pulse: rise starting at b+lag, decay to next beat
        tt = t - (b + lag_s)
        seg = (tt >= 0) & (tt < rr)
        pulse = np.where(tt[seg] < 0.12, np.sin(np.pi / 2 * tt[seg] / 0.12), np.exp(-(tt[seg] - 0.12) / 0.35))
        taper = np.where(tt[seg] < 0.12, 1.0, np.clip((rr - tt[seg]) / (rr - 0.12), 0, 1) ** 0.3)
        pulse = pulse * taper                                   # returns to DBP by the next beat
        art[seg] = np.maximum(art[seg], d + (s - d) * pulse)
        tp = t - (b + ppg_lag_s)
        segp = (tp >= 0) & (tp < rr)
        ppg[segp] = np.maximum(ppg[segp], np.where(tp[segp] < 0.15, np.sin(np.pi / 2 * tp[segp] / 0.15),
                                                   np.exp(-(tp[segp] - 0.15) / 0.3)))
    art[art == 0] = dbp
    art = art + rng.normal(0, 0.3, n)
    return {"ecg": ecg, "art": art, "ppg": ppg, "fs": fs, "beats": np.array(true)}


def write_fake_subset(path, subjects, segs_per_subject=4, L=1250, seed=0, char_gender=False):
    """Mimic a MATLAB v7.3 Subset struct: numeric N x 1 -> HDF5 (1, N);
    Signals N x 3 x L -> HDF5 (L, 3, N); cellstr -> object references."""
    rng = np.random.default_rng(seed)
    subj = [s for s in subjects for _ in range(segs_per_subject)]
    N = len(subj)
    with h5py.File(path, "w") as f:
        g = f.create_group("Subset")
        g.attrs["MATLAB_class"] = np.bytes_("struct")
        refs = f.create_group("#refs#")

        def cellstr(name, vals):
            rr = []
            for i, v in enumerate(vals):
                ds = refs.create_dataset(f"{name}_{i}", data=np.array([[ord(c)] for c in v], dtype=np.uint16))
                ds.attrs["MATLAB_class"] = np.bytes_("char")
                rr.append(ds.ref)
            d = g.create_dataset(name, data=np.array([rr], dtype=h5py.ref_dtype))
            d.attrs["MATLAB_class"] = np.bytes_("cell")

        cellstr("Subject", subj)
        sig = np.zeros((L, 3, N))
        sbp = np.zeros(N)
        dbp = np.zeros(N)
        for k in range(N):
            r = synth_record(dur_s=L / 125 + 3, fs=125, sbp=110 + k % 20, dbp=70, seed=k)
            sig[:, 0, k] = r["ecg"][:L]
            sig[:, 1, k] = r["ppg"][:L]
            sig[:, 2, k] = r["art"][:L]
            sbp[k], dbp[k] = r["art"][:L].max() - 1, r["art"][:L].min() + 1
        d = g.create_dataset("Signals", data=sig)
        d.attrs["MATLAB_class"] = np.bytes_("double")
        for name, v in (("SBP", sbp), ("DBP", dbp)):
            g.create_dataset(name, data=v[None, :]).attrs["MATLAB_class"] = np.bytes_("double")
        ages = np.array([40 + int(re.findall(r'\d+', s)[-1]) % 30 for s in subj], float)
        g.create_dataset("Age", data=ages[None, :]).attrs["MATLAB_class"] = np.bytes_("double")
        genders = ["M" if i % 2 == 0 else "F" for i, _ in enumerate(subjects) for _ in range(segs_per_subject)]
        if char_gender:
            d = g.create_dataset("Gender", data=np.array([[ord(c) for c in genders]], dtype=np.uint16))
            d.attrs["MATLAB_class"] = np.bytes_("char")
        else:
            cellstr("Gender", genders)
        g.create_dataset("Height", data=np.full((1, N), 170.0)).attrs["MATLAB_class"] = np.bytes_("double")
        g.create_dataset("Weight", data=np.full((1, N), 65.0)).attrs["MATLAB_class"] = np.bytes_("double")
    return subj, sig
