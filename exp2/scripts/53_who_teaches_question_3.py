"""Experiment 2, before the registration: who teaches the start level of main question 3?

The rehearsal of 62_locked_two_visits.py let 50 people of the two-visit group teach everything, also the formula of the simple guess (answers and time of day). The plan (section 4) says that this
formula is learned on development people. This script compares both ways on development people, exactly as the locked group would be treated, and measures how much the gain differs between people
in one single run, which decides how small a gain the locked test can find."""
import glob
import os
import re
import sys
import time
import warnings
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2final as Z  # noqa: E402
import exp2lib as X  # noqa: E402
import exp2method as M  # noqa: E402

warnings.filterwarnings("ignore")
RULES = """RULE, written down before the run (exp2/log.md). Four repeats, five folds by person, networks that have not seen the tested people, readings at rest of both study visits. In every fold 50 of the
training people play the new group, the others play the development people.
A  the 50 teach everything (as in the rehearsal of 62_locked_two_visits.py);
B  the formulas and the 14 numbers come from the development people; the 50 only move the average of blood pressure and that of the network's value.
B is taken if, with B, both the simple guess and the method have a lower error of the person's average systolic pressure than with A. The gain of the method over the simple guess is printed, but it is
no reason for the choice: it is the question that the locked people have to answer."""
T0, TEACH, VERSIONS = time.time(), int(os.environ.get("EXP2_TEACH", 50)), ["A: the 50 teach everything", "B: development people teach, the 50 move the averages", "(B without moving the averages)"]
one = lambda env, pat: os.environ.get(env) or glob.glob(pat, recursive=True)[0]


def moved(d, people, values):
    """The frozen numbers with the averages of blood pressure and of the network's value moved by the people of a new group; nothing else changes."""
    F = Z.Frozen(d)
    y = np.mean([(p["y"] - F.start(p)).mean(0) for p in people], 0)
    m = np.mean([(v - F.own(p))[np.isfinite(v).all(1)].mean(0) for p, v in zip(people, values) if np.isfinite(v).all(1).any()], 0)
    return {**d, "start_mean": d["start_mean"] + y, "own_mean": d["own_mean"] + m}


def fold(a):
    X.torch.set_num_threads(1)
    N = dict(np.load(FILES[a]))
    rest = lambda i: N["rest"][RBASE[i]:RBASE[i + 1]]
    able = [i for i in N["train"] if len(R[i]["t"]) >= 3]
    new, dev, rows = able[:TEACH], able[TEACH:], []
    get = lambda who: ([R[i] for i in who], [rest(i) for i in who])
    learned = Z.settle("two visits", *get(dev), np.arange(min(TEACH, len(dev))))
    for name, d in zip(VERSIONS, (Z.settle("two visits", *get(new), np.arange(len(new))), moved(learned, *get(new)), learned)):
        F = Z.Frozen(d)
        rows += [(a[0], i, name, *Z.no_reading(F, R[i], rest(i))) for i in N["test"] if len(R[i]["t"]) >= 3]
    return rows


DEV = one("EXP2_DEV", "/kaggle/input/**/exp2_worn/dev.npz")
P, D, R = M.worn(DEV), dict(np.load(DEV)), []
for d in P:                                                           # the readings at rest of both visits, as in 50_rehearsal.py
    k = np.flatnonzero((D["person"] == d["id"]) & np.isin(D["name"], ["Sitting arm down", "Sitting arm lap", "Sitting arm up", "Supine 1", "Supine 2"]) & (D["phase"] != "ambulatory"))
    k = k[np.argsort(D["t"][k], kind="stable")]
    R.append({"t": D["t"][k], "clock": D["clock"][k], "home": np.zeros(len(k), bool), "y": D["y"][k].astype(float), "answers": d["answers"]})
RBASE = np.r_[0, np.cumsum([len(d["t"]) for d in R])]
FILES = {tuple(map(int, re.search(r"r(\d+)_f(\d+)\.npz$", v).groups())): v for v in glob.glob((os.environ.get("EXP2_NETWORKS") or "/kaggle/input/**/exp2_networks2") + "/r*_f*.npz", recursive=True)}

if __name__ == "__main__":
    print(RULES + "\n", flush=True)
    rows = []
    with get_context("fork").Pool(int(os.environ.get("EXP2_CORES", os.cpu_count()))) as pool:
        for k, r in enumerate(pool.imap_unordered(fold, sorted(FILES)), 1):
            rows += r
            print(f"  {k} of {len(FILES)} folds done, {time.time() - T0:.0f} s", flush=True)
    A = pd.DataFrame(rows, columns=["rep", "person", "version", "method", "method_dbp", "guess", "guess_dbp", "inside", "inside_dbp"])
    mean = A.groupby(["version", "person"]).mean(numeric_only=True)
    boot = M.redraws(np.random.default_rng(20261230), len(mean.loc[VERSIONS[0]]))
    first = mean.loc[VERSIONS[0]]
    print(f"\n{len(first)} people at rest, error of the person's average in mmHg (four repeats averaged); in brackets: minus version A (95% interval)")
    print("| who teaches | simple guess, SBP | method, SBP | simple guess, DBP | method, DBP | inside the 90% range, SBP |\n|---|---|---|---|---|---|")
    for v in VERSIONS:
        m = mean.loc[v]
        print(f"| {v} | " + " | ".join(f"{m[c].mean():.2f}" + ("" if v == VERSIONS[0] else f" ({M.say((m[c] - first[c]).values, boot)})") for c in ("guess", "method", "guess_dbp", "method_dbp")) + f" | {m.inside.mean():.1%} |")
    b = mean.loc[VERSIONS[1]]
    print(f"\nRULE: {'B is taken' if b.guess.mean() < first.guess.mean() and b.method.mean() < first.method.mean() else 'A stays'}")
    print("\nThe gain of the method over the simple guess (no reason for the choice), and how much it differs between people in ONE run")
    print("| who teaches | gain, SBP (95% interval) | gain, DBP | SD between people in one run, SBP: repeat by repeat |\n|---|---|---|---|")
    for v in VERSIONS:
        m, s = mean.loc[v], A[A.version == v]
        sd = [(g.method - g.guess).std(ddof=1) for _, g in s.groupby("rep")]
        print(f"| {v} | {M.say((m.method - m.guess).values, boot)} | {M.say((m.method_dbp - m.guess_dbp).values, boot)} | {', '.join(f'{x:.2f}' for x in sd)} |")
    if os.environ.get("EXP2_COMPARISON") or glob.glob("/kaggle/input/**/exp2_comparison/comparison.csv.gz", recursive=True):
        C = pd.read_csv(one("EXP2_COMPARISON", "/kaggle/input/**/exp2_comparison/comparison.csv.gz"))
        C = C[(C.plan == "schedule") & (C.bp == 0)]
        w = C.pivot_table(index=["rep", "person"], columns="method", values="error")
        for ref in (Z.BEST["Aurora-BP"], M.RULES[0]):
            g = (w["the method"] - w[ref]).unstack("rep")
            print(f"\nQuestion 2, gain over '{ref}': SD between people in one run {', '.join(f'{x:.2f}' for x in g.std(ddof=1))}; of the average of the four repeats {g.mean(1).std(ddof=1):.2f} ({len(g)} people)")
    print(f"DONE {time.time() - T0:.0f} s")
