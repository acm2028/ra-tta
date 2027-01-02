"""Experiment 2, pilot step G (development only): how does a REAL arm-cuff reading age in surgery, judged by the arterial line?

People: surgery patients already used in experiment 1 who had both an arterial line and arm-cuff readings (VitalDB, monitor numbers every 2 s).
No network, no learning: only how far a kept reading is from the truth after 0 to 120 minutes, compared with the same line's own value kept (a perfect reading)
and with the person's average so far. Only totals over many people are printed."""
import glob
import gzip
import io
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT, API, T0 = os.environ.get("EXP2_ROOT", "/kaggle/input"), os.environ.get("EXP2_API", "https://api.vitaldb.net"), time.time()
N = int(os.environ.get("EXP2_N", 900))
NAMES = ["Solar8000/NIBP_SBP", "Solar8000/NIBP_DBP", "Solar8000/ART_SBP", "Solar8000/ART_DBP"]
find = lambda rel: sorted(glob.glob(f"{ROOT}/**/ratta_work/{rel}", recursive=True))[0]
clin, trks = pd.read_csv(find("cache/vitaldb_cases.csv")), pd.read_csv(find("cache/vitaldb_trks.csv"))
used = json.loads(Path(find("splits/split_c6a9016f.json")).read_text())["patients"]
clin["person"] = "vitaldb:" + clin.subjectid.astype(int).astype(str)
tid = trks[trks.tname.isin(NAMES)].drop_duplicates(["caseid", "tname"]).set_index(["caseid", "tname"]).tid
full = trks[trks.tname.isin(NAMES)].groupby("caseid").tname.nunique()
pool = clin[clin.person.isin(used) & clin.caseid.isin(full[full == 4].index) & (clin.caseend - clin.casestart >= 3600)].drop_duplicates("person")
cases = np.random.default_rng(20261229).permutation(pool.caseid.astype(int).values)[:N]
GRID = [0, 1, 2, 3, 5, 10, 15, 20, 30, 45, 60, 90, 120]


def track(case, name):
    for k in range(4):
        try:
            with urllib.request.urlopen(f"{API}/{tid[(case, name)]}", timeout=60) as r:
                raw = r.read()
            raw = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
            d = pd.read_csv(io.BytesIO(raw)).iloc[:, :2].dropna()
            return d.iloc[:, 0].values.astype(float), d.iloc[:, 1].values.astype(float)
        except Exception:
            time.sleep(2 * (k + 1))
    return None


def one(case):
    T = [track(case, n) for n in NAMES]
    if any(t is None or len(t[0]) < 2 for t in T):
        return None
    end = int(max(t[0][-1] for t in T)) + 2
    grid = np.arange(0, end, 2.)                                     # the monitor writes a number every 2 s

    def on_grid(t, v, lo, hi):
        x, k = np.full(len(grid), np.nan), np.round(t / 2).astype(int)
        ok = (k >= 0) & (k < len(grid)) & (v >= lo) & (v <= hi)
        x[k[ok]] = v[ok]
        return x
    cs, cd, s, d = (on_grid(*t, *r) for t, r in zip(T, ((60, 220), (30, 130), (60, 220), (30, 130))))
    bad = ~(s - d >= 15)
    s[bad], d[bad] = np.nan, np.nan
    ok = np.flatnonzero(cs - cd >= 10)
    if not len(ok):
        return None
    new = ok[np.r_[True, (cs[ok][1:] != cs[ok][:-1]) | (cd[ok][1:] != cd[ok][:-1]) | (np.diff(ok) > 30)]]
    new = new[np.r_[True, np.diff(new) >= 30]]                       # at least one minute apart

    def line(x, a, b):
        """Median of the arterial line between two times (seconds), if at least half of it is there."""
        i, j = int(max(a, 0) // 2), int(b // 2)
        w = x[i:j]
        w = w[np.isfinite(w)]
        return np.median(w) if j <= len(x) and j > i and len(w) >= .5 * (j - i) else np.nan
    rows = []
    for k, i in enumerate(new):
        t = grid[i]
        now = [line(s, t - 90, t - 30), line(d, t - 90, t - 30)]     # before the cuff inflates, it may sit on the arm of the line
        if not np.isfinite(now).all():
            continue
        past = [np.nanmean(x[:i]) if np.isfinite(x[:i]).sum() > 150 else np.nan for x in (s, d)]
        for g in GRID:
            a = now if g == 0 else [line(x, t + 60 * g - 30, t + 60 * g + 30) for x in (s, d)]
            if np.isfinite(a).all():
                rows.append((case, t, g, cs[i], cd[i], *now, *a, cs[new[:k + 1]].mean(), cd[new[:k + 1]].mean(), *past))
    return rows


with ThreadPoolExecutor(6) as ex:
    R = [r for r in ex.map(one, cases) if r]
A = pd.DataFrame([x for r in R for x in r], columns=["case", "t", "age", "cs", "cd", "s0", "d0", "s", "d", "ms", "md", "ps", "pd"])
print(f"{len(cases)} used patients asked for, {A.case.nunique()} with a cuff reading while the arterial line was working, {len(A[A.age == 0])} readings ({time.time() - T0:.0f} s)")
Z = A[A.age == 0]
for a, b, n in (("cs", "s0", "SBP"), ("cd", "d0", "DBP")):
    e = (Z[a] - Z[b])
    w = e.groupby(Z.case).agg(["mean", "var", "size"])
    w3 = w[w["size"] >= 3]
    print(f"  {n}, cuff minus arterial line at the same time: mean {w['mean'].mean():+.1f}, SD {e.std():.1f}; people with 3 or more: {len(w3)}, SD between people {np.sqrt(max(w3['mean'].var() - (w3['var'] / w3['size']).mean(), 0)):.1f}, within a person {np.sqrt(w3['var'].mean()):.1f}; share beyond 15 mmHg {(e.abs() > 15).mean():.0%}")
per = lambda col, m: A.assign(e=(A[col] - A[m]).abs()).groupby(["age", "case"]).e.mean().groupby("age").mean()
n = A.groupby("age").case.nunique()
print("\nMean distance from the arterial line (mmHg), SBP / DBP, by the age of the reading; every person counts once per column\n| | " + " | ".join(f"{g} min" for g in GRID) + " |\n|" + "---|" * (len(GRID) + 1))
for name, c1, c2 in (("cuff reading kept", "cs", "cd"), ("average of the cuff readings so far", "ms", "md"), ("perfect reading kept (the line itself)", "s0", "d0"), ("the line's own average so far", "ps", "pd")):
    x, y = per(c1, "s"), per(c2, "d")
    print(f"| {name} | " + " | ".join(f"{x[g]:.1f} / {y[g]:.1f}" for g in GRID) + " |")
print("| people | " + " | ".join(str(n[g]) for g in GRID) + " |")
c = A[A.age.between(1, 1000)]
print("\nSD of the change of the arterial line since the reading (mmHg), SBP / DBP: " + ", ".join(f"{g} min {np.sqrt(((q.s - q.s0) ** 2).groupby(q.case).mean().mean()):.1f} / {np.sqrt(((q.d - q.d0) ** 2).groupby(q.case).mean().mean()):.1f}" for g, q in c.groupby("age")))
print(f"DONE {time.time() - T0:.0f} s")
