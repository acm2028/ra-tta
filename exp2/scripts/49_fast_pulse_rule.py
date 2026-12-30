"""Experiment 2, development on the 200 of Aurora-BP: 48_when_things_change.py showed that the 90% range does not hold right after exercise. Can a fast pulse tell the device to show no number then?
Reads the estimates of 48 and the pulse rates of the 200. Only the display is concerned: every estimate still counts in the main questions."""
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2method as M  # noqa: E402

RULES = """RULE, written down before the run (exp2/log.md). The rise of the pulse is the pulse rate now minus the average pulse rate at the own readings so far. The device shows no number, but 'rest first,
then measure', if the rise is D beats a minute or more. D is the smallest of 10, 15, 20, 25 and 30 that hides at most 5% of the moments of daily life on the schedule that would show a number
otherwise. The rule is taken if this D hides at least 80% of the numbers right after running. Without a pulse rate the rule says nothing."""
ORDER = ["Sitting arm up", "Supine 1", "Supine 2", "Standing arm down", "Standing arm up", "Walking", "Running", "Cool down 1", "Cool down 2"]
one = lambda env, pat: os.environ.get(env) or glob.glob(pat, recursive=True)[0]


def table(head, lines):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for v in lines:
        print("| " + " | ".join(str(x) for x in v) + " |")


if __name__ == "__main__":
    print(RULES + "\n")
    DEV = one("EXP2_DEV", "/kaggle/input/**/exp2_worn/dev.npz")
    P, D = M.worn(DEV), dict(np.load(DEV))
    Z = np.load(one("EXP2_CHANGE", "/kaggle/input/**/exp2_change/change.npz"))
    A = pd.DataFrame(Z["A"], columns=str(Z["names"]).split(" "))
    A = A[A.bp == 0].reset_index(drop=True)
    rise = np.full(len(A), np.nan)
    for (i, kind), g in A.groupby(["person", "kind"]):
        d = P[int(i)]
        if kind < 2:
            rate = d["rate"][:, 0]
            teach = np.arange(len(rate)) == 0 if kind == 0 else M.schedule("Aurora-BP", d["t"], d["clock"], d["home"])[0]
        else:                                                         # the first visit from the own reading on, in the order of 48_when_things_change.py
            k = np.flatnonzero((D["person"] == d["id"]) & (D["phase"] != "ambulatory"))
            k = k[np.argsort(D["t"][k], kind="stable")]
            k = k[D["phase"][k] == "initial"]
            lap = k[D["name"][k] == "Sitting arm lap"]
            rate = D["rate"][np.r_[lap[0], k[D["t"][k] > D["t"][lap[0]]]]].astype(float)
            teach = np.arange(len(rate)) == 0
        before = np.array([np.nanmean(rate[:q][teach[:q]]) if np.isfinite(rate[:q][teach[:q]]).any() else np.nan for q in range(len(rate))])
        rise[g.index] = (rate - before)[g.k.astype(int).values]
    A["rise"] = rise
    shown = (A.est - A.wide >= 90) & (A.wide <= 25)
    inside, off = (A.est - A.truth).abs() <= A.wide, (A.est - A.truth).abs()
    name = lambda *n: (A.kind == 2) & A.name.isin([ORDER.index(v) for v in n])
    ROWS = [("daily life, schedule", A.kind == 1), ("daily life, one reading at the start", A.kind == 0), ("sitting, arm up", name("Sitting arm up")), ("lying", name("Supine 1", "Supine 2")), ("standing", name("Standing arm down", "Standing arm up")),
            ("right after walking", name("Walking")), ("right after running", name("Running")), ("3 minutes later", name("Cool down 1")), ("6 minutes later", name("Cool down 2"))]
    print("Rise of the pulse in beats a minute, and what the two rules so far do (SBP)")
    table(["", "readings", "rise: median (10% to 90%)", "rise known", "a number is shown", "of these inside the 90% range", "mean error of the numbers shown"],
          [[n, int(f.sum() / 2), "{:.0f} ({:.0f} to {:.0f})".format(*np.nanpercentile(A.rise[f], [50, 10, 90])), f"{A.rise[f].notna().mean():.0%}", f"{shown[f].mean():.0%}", f"{inside[f & shown].mean():.0%}", f"{off[f & shown].mean():.1f}"] for n, f in ROWS if f.any()])
    day, run, hide = (A.kind == 1) & shown, name("Running") & shown, {}
    print("\nShare of the numbers that a rule on the rise would hide")
    lines = []
    for lim in (10, 15, 20, 25, 30, 40):
        fast = A.rise >= lim
        hide[lim] = (fast[day].mean(), fast[run].mean() if run.any() else np.nan)
        lines.append([f"{lim} beats or more", *(f"{fast[f & shown].mean():.1%}" if (f & shown).sum() >= 20 else "-" for n, f in ROWS)])
    table(["rise", *[n for n, _ in ROWS]], lines)
    best = next((v for v in (10, 15, 20, 25, 30) if hide[v][0] <= .05), None)
    if best is None:
        print("\nRULE: no limit hides at most 5% of the moments of daily life; the rule is NOT taken")
    else:
        fast = A.rise >= best
        print(f"\nRULE: D = {best} beats a minute hides {hide[best][0]:.1%} of the numbers of daily life and {hide[best][1]:.0%} of those right after running: {'TAKEN' if hide[best][1] >= .8 else 'NOT taken'}")
        table(["with this rule", "a number is shown", "of these inside the 90% range", "mean error of the numbers shown", "numbers followed by a reading below 90"],
              [[n, f"{(shown & ~fast)[f].mean():.0%}", f"{inside[f & shown & ~fast].mean():.0%}", f"{off[f & shown & ~fast].mean():.1f}", f"{(A.truth[f & shown & ~fast] < 90).mean():.1%}"] for n, f in ROWS if (f & shown & ~fast).sum() >= 20])
        q = day & fast
        print(f"In daily life the hidden numbers had an error of {off[q].mean():.1f} mmHg ({inside[q].mean():.0%} inside the range), the others {off[day & ~fast].mean():.1f} ({inside[day & ~fast].mean():.0%})")
    print("DONE")
