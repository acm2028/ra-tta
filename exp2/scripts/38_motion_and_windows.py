"""Experiment 2, data of the 200 development people of Aurora-BP, second part: the motion sensor and the 10-second pulse windows. Nobody else is read.

The motion sensor sits in the wrist unit that people wore on the same arm as the pulse sensor. Its three axes are in the waveform files that experiment 1 already used (15 s per reading
in daily life, 30 s in the visits). For each reading: the direction of gravity (how the forearm lies), and how much it moved. The windows are those of experiment 1 (PPG, 125 Hz);
they are needed to train a whole network. The order of the readings is that of dev.npz. Private output, only averages over groups are printed."""
import glob
import io
import json
import os
import time
import zipfile
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

T0 = time.time()
one = lambda env, pat: os.environ.get(env) or glob.glob(pat, recursive=True)[0]
D = {k: v for k, v in np.load(one("EXP2_DEV", "/kaggle/input/**/exp2_worn/dev.npz")).items() if k != "feature"}
dev = json.loads(Path(one("EXP2_SPLIT", "/kaggle/input/**/exp2_worn/split.json")).read_text())["development"]
assert list(D["pid"]) == dev and len(set(dev)) == len(dev)
ARCHIVE = os.environ.get("EXP2_ZIP") or next((p for p in glob.glob("/kaggle/input/**/measurements_oscillometric.zip", recursive=True)), None) or next(iter(glob.glob("/kaggle/input/**/measurements_oscillometric", recursive=True)))
OUT = Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_worn_more"))
OUT.mkdir(parents=True, exist_ok=True)
MOTION = ["gravity x", "gravity y", "gravity z", "log of the movement (SD of the length)", "log of the shaking (mean step)", "turn within the recording (degrees)", "length of gravity", "first second", "last second"]
_open = {}


def numbers(job):
    """One reading: nine numbers from the motion sensor; NaN where there is none."""
    r, pid, phase, name = job
    if "z" not in _open:
        _open["z"] = zipfile.ZipFile(ARCHIVE) if str(ARCHIVE).endswith(".zip") else None
        names = _open["z"].namelist() if _open["z"] else map(str, Path(ARCHIVE).rglob("*.tsv"))
        _open["at"] = {n.rsplit("/", 1)[-1]: n for n in names if n.endswith(".tsv") and n.rsplit("/", 1)[-1].split(".")[0] in want}
    f = _open["at"].get(f"{pid}.{phase}.{name.replace(' ', '_')}.tsv")
    if f is None:
        return r, [np.nan] * 9
    T = pd.read_csv(io.BytesIO(_open["z"].read(f)) if _open["z"] else f, sep="\t", usecols=["t", "accel_x", "accel_y", "accel_z"], dtype=np.float64)
    a, t = T[["accel_x", "accel_y", "accel_z"]].values, T.t.values
    ok = np.isfinite(a).all(1)
    if ok.sum() < 1000:
        return r, [np.nan] * 9
    a, t = a[ok], t[ok]
    k = len(a) // 50
    b = a[:k * 50].reshape(k, 50, 3).mean(1)                          # ten values a second
    g, size = b.mean(0), np.linalg.norm(b, axis=1)
    n = np.linalg.norm(g)
    if not .3 < n < 3:
        return r, [np.nan] * 9
    p, q = b[:max(k // 3, 1)].mean(0), b[-max(k // 3, 1):].mean(0)
    turn = np.degrees(np.arccos(np.clip(p @ q / max(np.linalg.norm(p) * np.linalg.norm(q), 1e-9), -1, 1)))
    return r, [*(g / n), np.log(size.std() + 1e-3), np.log(np.linalg.norm(np.diff(b, axis=0), axis=1).mean() + 1e-3), turn, n, t[0], t[-1]]


want = set(dev)
if __name__ == "__main__":
    jobs = [(r, dev[p], ph, n) for r, (p, ph, n, w) in enumerate(zip(D["person"], D["phase"], D["name"], D["wave"])) if w]
    A = np.full((len(D["t"]), 9), np.nan, np.float32)
    with get_context("fork").Pool(os.cpu_count()) as pool:
        for k, (r, v) in enumerate(pool.imap_unordered(numbers, jobs, chunksize=50)):
            A[r] = v
            if (k + 1) % 3000 == 0:
                print(f"  {k + 1} of {len(jobs)} recordings, {time.time() - T0:.0f} s", flush=True)
    has = np.isfinite(A[:, 0])
    print(f"motion sensor: {has.sum()} of {len(A)} readings of {len(np.unique(D['person'][has]))} people ({len(jobs)} have a recording); length of gravity {np.nanmedian(A[:, 6]):.2f} (median)")
    life = D["phase"] == "ambulatory"
    print("time of the recording relative to the time of the cuff reading in the table, daily life, median (10% to 90%): " + "; ".join(f"{n} {np.nanmedian(A[life, c]):.1f} s ({np.nanpercentile(A[life, c], 10):.1f} to {np.nanpercentile(A[life, c], 90):.1f})" for n, c in (("start", 7), ("end", 8))))
    print("\nDoes the direction of gravity make sense? Averages over people\n| reading | people | gravity x | y | z | movement (log) | turn (degrees) | SBP | DBP |\n|---|---|---|---|---|---|---|---|---|")
    rows = [("initial", n) for n in ("Sitting arm down", "Sitting arm lap", "Sitting arm up", "Supine 1", "Supine 2", "Standing arm down", "Standing arm up", "Walking", "Running", "Cool down 1", "Cool down 2")] + [("ambulatory", None)]
    for ph, n in rows:
        for part in ((None,) if n else ("day, 8 to 22 h", "night, 0 to 6 h")):
            i = has & (D["phase"] == ph) & ((D["name"] == n) if n else (D["clock"] >= 8) & (D["clock"] <= 22) if part.startswith("day") else D["clock"] < 6)
            if len(np.unique(D["person"][i])) >= 10:
                print(f"| {n or 'daily life, ' + part} | {len(np.unique(D['person'][i]))} | " + " | ".join(f"{np.mean(A[i, c]):+.2f}" for c in (0, 1, 2)) + f" | {np.mean(A[i, 3]):.2f} | {np.mean(A[i, 5]):.0f} | {D['y'][i, 0].mean():.0f} | {D['y'][i, 1].mean():.0f} |")
    # the pulse windows of the 200
    X, at = [], []
    base = Path(os.environ.get("EXP2_NPZ") or str(Path(glob.glob(f"/kaggle/input/**/ratta_work/aurora/{dev[0]}.npz", recursive=True)[0]).parent))
    for i, pid in enumerate(dev):
        d = np.load(base / f"{pid}.npz")
        w = np.flatnonzero((D["person"] == i))
        w = w[D["wave"][w]]
        good = d["level_ppg"] >= 1
        assert len(w) == len(d["y"])
        X.append(d["x"][good][:, 1]); at.append(np.c_[w[d["rec"][good]], d["level_ppg"][good]])
    X, at = np.concatenate(X).astype(np.float16), np.concatenate(at).astype(np.int32)
    assert (np.bincount(at[:, 0], minlength=len(D["t"])) == D["windows"]).all()
    np.savez_compressed(OUT / "more.npz", motion=A, motion_names=np.array(MOTION), x=X, reading=at[:, 0], level=at[:, 1])
    print(f"\nwindows: {len(X)} readable 10-s pulse windows of {len(np.unique(D['person'][at[:, 0]]))} people, {(at[:, 1] == 2).mean():.0%} of them clean; saved {sum(p.stat().st_size for p in OUT.iterdir()) / 1e6:.0f} MB\nDONE {time.time() - T0:.0f} s")
