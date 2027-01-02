"""Experiment 2, development: are the 120 experts needed? The same question as in 34_parts_and_rivals.py, asked in intensive care on the 376 and 399 patients who were already used
(steps E and J), PPG and network of experiment 1, real cuff readings."""
import glob
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2lib as X  # noqa: E402
import exp2method as M  # noqa: E402

RULES = """RULES, written down before the run. Three simpler versions of the method against the full one: (a) without personal weights: 120 experts whose weights never change after the volunteers;
(b) without the 12 experts that keep the last reading; (c) one expert: the 14 numbers as they are, one trust for everybody. Everything else is the same, the 14 numbers too.
Schedule of Boston: a reading that teaches at the start and then after at least 60 minutes; also one every 4 hours, and 1 or 3 at the start. Four folds, 50 volunteers, four times.
A simpler version is GOOD ENOUGH in a group if its SBP error is at most 0.1 mmHg higher (upper end of the 95% interval at most 0.2) in each of the four cases, and if the share of people
who are more than 2 mmHg worse than with the last reading kept (SBP or DBP, one an hour) rises by at most 2 points.
If a version is good enough here in both groups AND on the worn sensor, the simplest such version becomes the method, because fewer parts are easier to check and to explain.
If not, the 120 experts stay, and the paper shows what they are worth in each place."""
PLANS = {"one an hour": (60, None), "one every 4 hours": (240, None), "1 at the start": (60, 1), "3 at the start": (60, 3)}
KINDS = ["the method", "without personal weights", "without the 12 keep experts", "one expert"]
REPEATS, FOLDS, VOLUNTEERS = [int(v) for v in os.environ.get("EXP2_SMALL", "4,4,50").split(",")]
T0 = time.time()


def people(path):
    D = np.load(path)
    off = np.r_[0, np.cumsum(D["n"])]
    return [{k: D[k][a:b].astype(float) for k in ("t", "y", "m")} for a, b in zip(off[:-1], off[1:])]


def job(a):
    tag, rep, f = a
    X.torch.set_num_threads(1)
    P, out = ALL[tag], []
    fold = np.random.default_rng([20261230, rep]).permutation(np.arange(len(P)) % FOLDS)
    tr, te = np.random.default_rng([20261230, rep, f]).permutation(np.flatnonzero(fold != f))[:VOLUNTEERS], np.flatnonzero(fold == f)
    for j in (0, 1):
        seqs = [(P[i]["t"] - P[i]["t"][0], P[i]["y"][:, j], P[i]["m"][:, j]) for i in tr]
        full = M.Model(seqs, X.torch.tensor(M.SURGERY[j], dtype=X.D64))
        models = [(full, True), (full, False), (M.Model(seqs, None, th=full.th, experts="moving"), True), (M.Model(seqs, None, th=full.th, experts="one"), True)]
        for i in te:
            t, y, m = P[i]["t"] - P[i]["t"][0], P[i]["y"][:, j], P[i]["m"][:, j]
            for p, (gap, first) in enumerate(PLANS.values()):
                teach, judge = M.schedule("Boston", t, first=first)
                if first is None and gap != 60:
                    teach = np.isin(np.arange(len(t)), X.spaced(t, gap)) & (t <= 960)
                if not judge.any():
                    continue
                kept = M.simple(y, teach, np.zeros(len(t)))
                for k, (model, learn) in enumerate(models):
                    c, h, _ = model.run(t, y, m, teach, learn)
                    e, q = np.abs(c - y)[judge], np.abs(kept[0] - y)[judge]
                    out.append((rep, i, j, p, k, e.mean(), q.mean(), np.abs(kept[1] - y)[judge].mean(), np.mean(e <= h[judge])))
    return tag, out


one = lambda env, pat: os.environ.get(env) or glob.glob(pat, recursive=True)[0]
ALL = {"376 people (step E)": people(one("EXP2_OLD", "/kaggle/input/**/exp2_real_icu/people.npz")), "399 people (step J), PPG alone": people(one("EXP2_ALONE", "/kaggle/input/**/exp2_fresh_icu_ppg/people.npz"))}
if __name__ == "__main__":
    print(RULES + "\n", flush=True)
    R = {tag: [] for tag in ALL}
    jobs = [(tag, r, f) for tag in ALL for r in range(REPEATS) for f in range(FOLDS)]
    with get_context("fork").Pool(int(os.environ.get("EXP2_CORES", os.cpu_count()))) as pool:
        for k, (tag, a) in enumerate(pool.imap_unordered(job, jobs)):
            R[tag] += a
            if (k + 1) % 8 == 0:
                print(f"  {k + 1} of {len(jobs)} folds done, {time.time() - T0:.0f} s", flush=True)
    good = {k: True for k in KINDS[1:]}
    for tag, a in R.items():
        A = pd.DataFrame(a, columns=["rep", "person", "bp", "plan", "kind", "e", "kept", "three", "inside"])
        Z = A.groupby(["bp", "plan", "kind", "person"])[["e", "kept", "three", "inside"]].mean()
        print(f"\n{tag}: mean SBP error in mmHg; in brackets: minus the method (95% interval)\n| | " + " | ".join(PLANS) + " | more than 2 mmHg worse than the last reading kept, one an hour | raw 90% range, one an hour |\n|" + "---|" * 7)
        rows = {}
        for name, col in (("last reading kept", "kept"), ("mean of the last three", "three")):
            print(f"| {name} | " + " | ".join(f"{Z.loc[(0, p, 0)][col].mean():.2f}" for p in range(4)) + " | | |")
        W = A[A.plan == 0].assign(d=lambda z: z.e - z.kept).pivot_table(index=["kind", "rep", "person"], columns="bp", values="d")
        worse = (W > 2).any(axis=1).groupby(level="kind").mean()
        for k, name in enumerate(KINDS):
            cells = []
            for p in range(4):
                d, base = Z.loc[(0, p, k)].e, Z.loc[(0, p, 0)].e
                boot = M.redraws(np.random.default_rng(p), len(d))
                m, lo, hi = M.interval((d - base).values, boot)
                cells.append(f"{d.mean():.2f}" + ("" if k == 0 else f" ({m:+.2f} ({lo:+.2f} to {hi:+.2f}))"))
                if k and (m > .1 or hi > .2):
                    good[name] = False
            if k and worse[k] - worse[0] > .02:
                good[name] = False
            print(f"| {name} | " + " | ".join(cells) + f" | {worse[k]:.1%} | {Z.loc[(0, 0, k)].inside.mean():.1%} |")
    print("\nGOOD ENOUGH in both groups: " + (", ".join(k for k, v in good.items() if v) or "none of the three"))
    print(f"DONE {time.time() - T0:.0f} s")
