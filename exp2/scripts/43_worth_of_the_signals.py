"""Experiment 2: what are the pulse and the motion sensor worth, alone and together? From the saved errors of 32_first_worn_test.py (no signal) and 40_arm_and_steps_test.py (pulse, arm and
steps, both); same people, folds, volunteers and method. Nothing is learned again, decides nothing."""
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2method as M  # noqa: E402

one = lambda env, pat: np.load(os.environ.get(env) or glob.glob(pat, recursive=True)[0])
W, A = one("EXP2_FIRST", "/kaggle/input/**/exp2_first_worn/first_worn.npz"), one("EXP2_ARM", "/kaggle/input/**/exp2_arm_steps/arm_steps.npz")
R, S = (pd.DataFrame(W[k], columns=W["names"][i].replace("own average and time of day", "own_time").replace("mean of the last three", "three").replace("last reading kept", "last").replace("own average", "average").split(" ")) for i, k in enumerate(("R", "S")))
A = pd.DataFrame(A["A"], columns=str(A["names"]).split(" "))
key = ["rep", "person", "bp", "plan", "k"]
R = R[R.version.isin([0, 4])].merge(S[[*key, "truth", "judge"]], on=key)
NAMES = ["no signal", "pulse", "arm, movement and steps", "both"]
PLANS = ["schedule", "no own reading", "1 at the start", "3 at the start"]            # the same order in both scripts
part = [R[R.version == 0], A[A.signal == 0], A[A.signal == 1], A[A.signal == 2]]
Z = {(n, j, p): (lambda q: (q.c - q.truth).abs().groupby(q.person).mean())(v[(v.bp == j) & (v.plan == p) & (v.judge == 1)]) for n, v in zip(NAMES, part) for j in (0, 1) for p in range(4)}
people = np.sort(Z["pulse", 0, 0].index)
assert all(len(v) == len(people) and (np.sort(v.index) == people).all() for v in Z.values())
known = A[(A.bp == 0) & (A.plan == 0) & (A.signal == 0) & (A.home == 1)].groupby("person").steps.apply(lambda v: v.notna().mean()).reindex(people).values > .5
again = (lambda q: (q.c - q.truth).abs().groupby(q.person).mean())(R[(R.version == 4) & (R.bp == 0) & (R.plan == 0) & (R.judge == 1)]).reindex(people).values
print(f"{len(people)} people, {known.sum()} with steps for more than half of the readings. The pulse in both scripts (SBP, schedule): {again.mean():.2f} and {Z['pulse', 0, 0].reindex(people).mean():.2f} mmHg")
for title, who in (("all", people), ("steps known", people[known])):
    boot = M.redraws(np.random.default_rng(20261230), len(who))
    val = lambda n, j, p: Z[n, j, p].reindex(who).values
    for j, bp in enumerate(("SBP", "DBP")):
        print(f"\n{bp}, {title} ({len(who)} people): mean error in mmHg; differences with 95% interval\n| | {' | '.join(PLANS)} |\n|" + "---|" * 5)
        for n in NAMES:
            print(f"| {n} | " + " | ".join(f"{val(n, j, p).mean():.2f}" for p in range(4)) + " |")
        for text, a, b in (("pulse instead of no signal", "pulse", "no signal"), ("arm and steps instead of no signal", NAMES[2], "no signal"), ("both instead of no signal", "both", "no signal"), ("what the pulse adds to arm and steps", "both", NAMES[2]), ("what arm and steps add to the pulse", "both", "pulse")):
            print(f"| {text} | " + " | ".join(M.say(val(a, j, p) - val(b, j, p), boot) for p in range(4)) + " |")
print("DONE")
