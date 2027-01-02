"""Experiment 2, pilot step H (development only): does adaptive trust still work with PPG alone, as in a watch or a ring?

Same people as in step D: 266 surgery patients and 192 ICU development patients, all already used. The frozen network of experiment 1 reads every
window twice: with ECG and PPG, and with the ECG set to zero (it was trained with the ECG missing in 15% of the windows). Cuff readings are taken from the
arterial line with a random error: SD 8 mmHg as in step D, and SD 12 mmHg as seen for real cuffs in surgery in step G."""
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent))
import exp2lib as X  # noqa: E402

T0, OUT = time.time(), Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_ppg"))
OUT.mkdir(parents=True, exist_ok=True)
GAPS, NAME = [30, 60], {30: "one reading every 30 min", 60: "one reading every 60 min"}


def trail(R):
    return np.stack([np.nanmean(R[max(0, t - 2):t + 1], 0) if np.isfinite(R[max(0, t - 2):t + 1, 0]).any() else [np.nan] * 2 for t in range(len(R))])


def pack(rows, step, least):
    """(times in minutes, Y, {signals: network}) from the first moment with a reference and a network value."""
    out = []
    for Y, P in rows:
        R = {k: trail(v.astype(float)) for k, v in P.items()}
        ok, y = np.isfinite(Y[:, 0]) & np.isfinite(R["ECG and PPG"][:, 0]), np.isfinite(Y[:, 0])
        if ok.any():
            q = np.flatnonzero(y)
            q = q[q >= np.flatnonzero(ok)[0]]
            if len(q) > least:
                out.append((q * step, Y[q].astype(float), {k: v[q] for k, v in R.items()}))
    return out


def data():
    if "EXP2_TEST" in os.environ:                                    # artificial people: PPG alone = the same network with more noise
        r, res = np.random.default_rng(0), []
        for f in ("s.npz", "i.npz"):
            D = np.load(Path(os.environ["EXP2_TEST"]) / f)
            o = np.r_[0, np.cumsum(D["length"])]
            res.append([(D["Y"][a:b], {"ECG and PPG": D["P"][a:b].mean(1), "PPG alone": D["P"][a:b].mean(1) + r.normal(0, 6, (b - a, 2))}) for a, b in zip(o[:-1], o[1:])])
        return pack(res[0], 1., 45), pack(res[1], 100 / 60, 100)
    models = [X.load(s) for s in (0, 1, 2)]
    mute = lambda x: np.concatenate([np.zeros_like(x[:, :1]), x[:, 1:]], 1)
    M = np.load(glob.glob("/kaggle/input/**/exp2_pilot/minutes.npz", recursive=True)[0])
    files = {int(Path(f).stem): f for f in glob.glob("/kaggle/input/**/ratta_work/streams/*.npz", recursive=True)}
    o, sur = np.r_[0, np.cumsum(M["length"])], []
    for i, c in enumerate(M["case"]):
        d = np.load(files[int(c)])
        use = np.flatnonzero(d["level"] >= 1)
        p, m, T = X.read(models, mute(d["x"][use].astype(np.float32))).mean(1), d["minute"].astype(int)[use], int(M["length"][i])
        q = np.full((T, 2), np.nan)
        for t in np.unique(m):
            q[t] = np.median(p[m == t], 0)
        sur.append((M["Y"][o[i]:o[i + 1]], {"ECG and PPG": M["P"][o[i]:o[i + 1]].mean(1), "PPG alone": q}))
        if (i + 1) % 70 == 0:
            print(f"  surgery {i + 1} people read, {time.time() - T0:.0f} s", flush=True)
    split = json.loads(Path(glob.glob("/kaggle/input/**/ratta_work/splits/split_27b33bc9.json", recursive=True)[0]).read_text())["patients"]
    icu = []
    with np.load(glob.glob("/kaggle/input/**/ratta_work/train/mimic.npz", recursive=True)[0]) as f:
        sub, seg, y, x = f["subject"].astype(str), f["segment"], f["pulsedb"], f["x"]
    for s in [s for s in np.unique(sub) if split.get(f"mimic:{s}") == "dev"]:
        i = np.flatnonzero(sub == s)
        i = i[np.argsort(seg[i], kind="stable")]
        z = x[i].astype(np.float32)
        icu.append((y[i], {"ECG and PPG": X.read(models, z).mean(1), "PPG alone": X.read(models, mute(z)).mean(1)}))
    return pack(sur, 1., 45), pack(icu, 100 / 60, 100)


def draws(P, j, k, sd, rng, copies=3):
    out = []
    for t, Y, R in P:
        for _ in range(copies):
            g = [0]
            while len(g) < 24:
                r = np.flatnonzero(t >= t[g[-1]] + max(1, np.exp(rng.uniform(np.log(3), np.log(120)))))
                if not len(r):
                    break
                g.append(r[0])
            out.append((t[g] - t[g[0]], Y[g, j] + rng.normal(0, sd, len(g)), R[k][g, j]))
    return out


def table(P, who, types, j, k, g, noise):
    out = {}
    for i in who:
        t, Y, R = P[i]
        r, q = X.spaced(t, g), np.arange(1, len(t))
        out[i] = X.entry(types, t[r], Y[r, j] + noise[i][r, j], R[k][r, j], t[q], R[k][q, j], Y[q, j])
    return out


SUR, ICU = data()
print(f"surgery {len(SUR)} people, ICU {len(ICU)} people ({time.time() - T0:.0f} s)", flush=True)
for where, P in (("surgery", SUR), ("ICU", ICU)):
    for k in ("ECG and PPG", "PPG alone"):
        e = [np.nanmean(np.abs(R[k] - Y), 0) for _, Y, R in P]
        c = [np.corrcoef(R[k][:, 0], Y[:, 0])[0, 1] for _, Y, R in P if np.isfinite(R[k][:, 0]).all() and R[k][:, 0].std() > 0]
        print(f"  the network alone, {where}, {k}: SBP / DBP error {np.nanmean(e, 0)[0]:.1f} / {np.nanmean(e, 0)[1]:.1f}; correlation with SBP inside a person, median {np.median(c):.2f}")
rows = []
for sd in (8., 12.):
    rng = np.random.default_rng(int(sd))
    nS, nI = [rng.normal(0, sd, Y.shape) for _, Y, _ in SUR], [rng.normal(0, sd, Y.shape) for _, Y, _ in ICU]
    fS, fI = rng.permutation(np.arange(len(SUR)) % 5), rng.permutation(np.arange(len(ICU)) % 4)
    for j in (0, 1):
        for k in ("ECG and PPG", "PPG alone"):
            def learn(who):
                th = X.fit(draws([SUR[i] for i in who], j, k, sd, rng), sd)
                ty, lab = X.make_types(th)
                mu, pi = X.hospital(table(SUR, who, ty, j, k, 30, nS), who, th[:2].numpy(), np.full(len(lab), 1 / len(lab)), strength=2)
                return ty, lab, th[:2].numpy(), pi
            quiet = lambda lab, pi: np.where(lab[:, 2] == 0, pi + 1e-4, 0) / (pi + 1e-4)[lab[:, 2] == 0].sum()
            for f in range(5):
                ty, lab, mu, pi = learn(np.flatnonzero(fS != f))
                for g in GAPS:
                    for i, d in table(SUR, np.flatnonzero(fS == f), ty, j, k, g, nS).items():
                        E = {k: X.estimate(d, mu, pi)}
                        if k == "ECG and PPG":
                            E |= {"last reading held": d["held"], "no signals": X.estimate(d, mu, quiet(lab, pi))}
                        rows += [("surgery", sd, g, n, j, i, np.abs(e - d["truth"]).mean()) for n, e in E.items()]
            ty, lab, mu, pi = learn(np.arange(len(SUR)))
            for g in GAPS:
                tab = table(ICU, range(len(ICU)), ty, j, k, g, nI)
                for f in range(4):
                    tr = rng.permutation(np.flatnonzero(fI != f))[:50]
                    a, b = X.hospital(tab, tr, mu, pi), X.hospital(tab, tr, mu, pi + 1e-4, allowed=lab[:, 2] == 0)
                    for i in np.flatnonzero(fI == f):
                        d = tab[i]
                        E = {k: X.estimate(d, *a)}
                        if k == "ECG and PPG":
                            E |= {"last reading held": d["held"], "no signals": X.estimate(d, *b)}
                        rows += [("ICU", sd, g, n, j, i, np.abs(e - d["truth"]).mean()) for n, e in E.items()]
            print(f"  SD {sd:.0f}, {'SBP' if j == 0 else 'DBP'}, {k} done, {time.time() - T0:.0f} s", flush=True)
A = pd.DataFrame(rows, columns=["place", "sd", "gap", "method", "bp", "person", "error"])
A.to_csv(OUT / "errors.csv", index=False)
T = A.pivot_table(index=["place", "sd", "gap", "method", "person"], columns="bp", values="error")
rng = np.random.default_rng(1)
for sd in (8., 12.):
    print(f"\nReadings with a random error of SD {sd:.0f} mmHg. SBP / DBP error (mmHg); in brackets people more than 2 mmHg worse than with the held reading\n| | " + " | ".join(f"{p}, {NAME[g]}" for p in ("surgery", "ICU") for g in GAPS) + " |\n|" + "---|" * 5)
    for m in ("last reading held", "no signals", "PPG alone", "ECG and PPG"):
        c = []
        for p in ("surgery", "ICU"):
            for g in GAPS:
                a, h = T.loc[(p, sd, g, m)], T.loc[(p, sd, g, "last reading held")]
                c.append(f"{a[0].mean():.1f} / {a[1].mean():.1f}" + ("" if m == "last reading held" else f" ({((a - h) > 2).any(axis=1).mean():.0%})"))
        print(f"| {m} | " + " | ".join(c) + " |")
    for m, ref in (("PPG alone", "no signals"), ("PPG alone", "ECG and PPG")):
        c = []
        for p in ("surgery", "ICU"):
            for g in GAPS:
                d = (T.loc[(p, sd, g, m)][0] - T.loc[(p, sd, g, ref)][0]).values
                lo, hi = np.percentile(d[rng.integers(0, len(d), (3000, len(d)))].mean(1), [2.5, 97.5])
                c.append(f"{d.mean():+.2f} ({lo:+.2f} to {hi:+.2f})")
        print(f"| SBP: {m} minus {ref} | " + " | ".join(c) + " |")
print(f"DONE {time.time() - T0:.0f} s")
