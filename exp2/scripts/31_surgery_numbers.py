"""Experiment 2: the 14 numbers learned on 266 surgery patients who are already used, printed in full, so that every later script starts from the same ones.

Same data, same code and same random numbers as in step O (19_range_and_low.py); nothing new is learned. They are averages over the whole group and go into
exp2method.py as fixed values. Every new place or device starts from them and moves away as far as its own volunteers say."""
import glob
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent))
import exp2lib as X  # noqa: E402

T0 = time.time()


def surgery():
    D = np.load(os.environ.get("EXP2_IN") or glob.glob("/kaggle/input/**/exp2_pilot/minutes.npz", recursive=True)[0])
    L, out = D["length"], []
    off = np.r_[0, np.cumsum(L)]
    for i in range(len(L)):
        Y, R = D["Y"][off[i]:off[i + 1]].astype(float), D["P"][off[i]:off[i + 1]].astype(float).mean(1)
        R = np.stack([np.nanmean(R[max(0, t - 2):t + 1], 0) if np.isfinite(R[max(0, t - 2):t + 1, 0]).any() else [np.nan] * 2 for t in range(len(R))])
        s, q = np.flatnonzero(np.isfinite(Y[:, 0]) & np.isfinite(R[:, 0])), np.flatnonzero(np.isfinite(Y[:, 0]))
        if len(s) and (q > s[0]).sum() >= 45:
            out.append((np.r_[s[0], q[q > s[0]]], Y, R))
    return out


def draws(P, j, rng, sd=8., k=3):
    out = []
    for q, Y, R in P:
        for _ in range(k):
            g = [q[0]]
            while len(g) < 24:
                r = q[q >= g[-1] + max(1, np.exp(rng.uniform(np.log(3), np.log(120))))]
                if not len(r):
                    break
                g.append(r[0])
            g = np.array(g)
            out.append((g.astype(float), Y[g, j] + rng.normal(0, sd, len(g)), R[g, j]))
    return out


rng = np.random.default_rng(20261236)
SUR = surgery()
print(len(SUR), "surgery patients")
for j, bp in enumerate(("SBP", "DBP")):
    th = X.fit(draws(SUR, j, rng), 8.)
    print(f"{bp} = {[float(f'{v:.10g}') for v in th]}")
    print("   " + ", ".join(f"{k} {(float(v) ** .5 if k[0] == 's' else float(v)):.2f}" for k, v in X.unpack(th).items()), flush=True)
print(f"DONE {time.time() - T0:.0f} s")
