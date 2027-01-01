"""Experiment 2, after the answers: a description of the locked people for the table of the paper. Totals only, no error is calculated, nothing is compared.

Reads the stored files of the locked runs: 61 (24 hours), 62 (two visits), 63 (Boston), 66 (Seoul). The people are those who were judged."""
import glob
import os
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2method as M  # noqa: E402
import exp2raw as R  # noqa: E402

IN = os.environ.get("EXP2_IN", "/kaggle/input")
find = lambda pat: sorted(glob.glob(f"{IN}/**/{pat}", recursive=True))
ms = lambda v, k=0: f"{np.nanmean(v):.{k}f} ({np.nanstd(v, ddof=1):.{k}f})"
mid = lambda v: f"{np.nanmedian(v):.0f}"


def hospital(pattern):
    """The judged people of a hospital group, as 64_judge_boston.py orders them: the first 50 of the drawn order teach."""
    P = []
    for f in find(pattern):
        D = np.load(f)
        off = np.r_[0, np.cumsum(D["n"])]
        P += [{"place": int(D["drawn"][i]), "t": D["t"][a:b].astype(float) - float(D["t"][a]), "y": D["y"][a:b].astype(float)} for i, (a, b) in enumerate(zip(off[:-1], off[1:]))]
    return sorted(P, key=lambda d: d["place"])[50:]


def describe(name, P, plans, answers=None):
    """plans: teaching and judging readings of each person, or None where nobody has an own reading."""
    y = [d["y"] if j is None else d["y"][j[1]] for d, j in zip(P, plans)]
    usual = np.array([v.mean(0) for v in y])
    row = {"people": f"{len(P)}", "judged readings": f"{sum(map(len, y))}", "per person, median": mid([len(v) for v in y]),
           "hours from the first to the last reading, median": f"{np.median([(d['t'][-1] - d['t'][0]) / 60 for d in P]):.1f}", "minutes between two readings, median": mid(np.concatenate([np.diff(d["t"]) for d in P])),
           "usual SBP, mean (SD)": ms(usual[:, 0]), "usual DBP, mean (SD)": ms(usual[:, 1]), "SD of SBP inside a person, mean": f"{np.mean([v[:, 0].std(ddof=1) for v in y if len(v) > 2]):.1f}",
           "own readings, mean": "0" if plans[0] is None else f"{np.mean([t.sum() for t, _ in plans]):.1f}", "own readings, median": "0" if plans[0] is None else mid([t.sum() for t, _ in plans])}
    if answers is not None:
        row |= {"age, mean (SD)": ms(answers[:, 0]), "women": f"{np.nanmean(answers[:, 1]):.0%}", "body mass index, mean (SD)": ms(answers[:, 2], 1), "known high blood pressure": f"{np.nanmean(answers[:, 3]):.0%}",
                "medicine for the heart or blood pressure": f"{np.nanmean(answers[:, 4]):.0%}"}
    print(f"\n{name}\n" + "\n".join(f"  {k}: {v}" for k, v in row.items()), flush=True)


if __name__ == "__main__":
    print("Locked people, described after the answers were known. Totals only.")
    Q = hospital("exp2_boston/people_*.npz")
    describe("Question 1: Boston, intensive care", Q, [M.schedule("Boston", d["t"]) for d in Q])
    P = [d for d in M.worn(find("exp2_24_hours/people.npz")[0]) if d["home"].sum() >= 8]
    describe("Question 2: Aurora-BP, 24 hours", P, [M.schedule("Aurora-BP", d["t"], d["clock"], d["home"]) for d in P], np.array([d["answers"] for d in P], float))
    f = find("exp2_two_visits/people.npz")[0]
    D = dict(np.load(f))
    V = R.visits(D, D["answers"])[50:]
    describe("Question 3: Aurora-BP, two visits, at rest", V, [None] * len(V), np.array([d["answers"][:5] for d in V], float))
    S = hospital("exp2_seoul/people_*.npz")
    describe("Supporting: Seoul, surgery", S, [M.schedule("Seoul", d["t"]) for d in S])
