"""Experiment 2, numbers for one chart of the plan (no new analysis): SBP error with its 95% interval over people, by number of own cuff readings, from the saved errors of
steps M (399 people of step J) and N (376 people of step E). Prints means over people only."""
import glob
import os

import numpy as np
import pandas as pd

rng = np.random.default_rng(20261235)
find = lambda env, pat: os.environ.get(env) or glob.glob(pat, recursive=True)[0]


def table(name, T, rows):
    who = T.index.unique("person")
    boot = rng.integers(0, len(who), (10000, len(who)))
    print(f"\n{name}: {len(who)} people, SBP error in mmHg (95% interval), sixth reading and later")
    for r in rows:
        v = T.loc[r].loc[who].values
        b = v[boot].mean(1)
        print(f"  {r}: {v.mean():.2f} ({np.percentile(b, 2.5):.2f} to {np.percentile(b, 97.5):.2f})")


M = pd.read_csv(find("EXP2_M", "/kaggle/input/**/exp2_no_cuff/start.csv.gz"))
M = M[M.bp == 0].groupby(["method", "person"]).a.mean()
c = "constant value of the place"
table("Step M, first version of the method, PPG alone", M, [c, "network as trained", *[f"method, {k} readings" for k in (0, 1, 2, 3, 5)], *[f"mean of the first {k}" for k in (1, 2, 3, 5)], *[f"last of the first {k}" for k in (1, 2, 3, 5)],
                                          "every reading so far: method", "every reading so far: mean", "every reading so far: last one held"])
N = pd.read_csv(find("EXP2_N", "/kaggle/input/**/exp2_small_version/start.csv.gz")).rename(columns={"i": "person"})
N = N[N.bp == 0].groupby(["v", "person"]).a.mean()
table("Step N, ECG and PPG", N, [c, *[f"{n}, {k} readings" for n in ("full", "small", "small + 14 numbers") for k in (0, 1, 2, 3, 5)], *[f"mean of the first {k}" for k in (1, 2, 3, 5)]])
