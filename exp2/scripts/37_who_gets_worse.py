"""Experiment 2: how many people get worse with each method on the worn sensor? From the saved errors of 34_parts_and_rivals.py; nothing is learned again, decides nothing.

In intensive care one expert had the same mean error as the 120, but 15% instead of 8 to 9% of the people got more than 2 mmHg worse than with the last reading kept
(36_experts_in_icu.py). Here the same count for daily life: SBP, schedule, 194 people, one error per person and repeat, then the mean over the four repeats."""
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2method as M  # noqa: E402

A = pd.read_csv(os.environ.get("EXP2_ERRORS") or glob.glob("/kaggle/input/**/exp2_parts/parts_and_rivals.csv.gz", recursive=True)[0])
Z = A[A.plan == "schedule"].pivot_table(index=["rep", "person"], columns="method", values="error")
people = np.sort(A.person.unique())
boot = M.redraws(np.random.default_rng(20261230), len(people))
order = ["the method", "one expert, one trust for everybody", "without personal weights", "without the 12 keep experts", "without the signal", "without the time of day", "0 volunteers (surgery numbers)", "own average and time of day",
         "own average pulled to the simple guess", "the same with the signal (linear mixed model)", "last layer fine-tuned on own readings", "boosting that knows the age of the reading", "simple guess"]
print(f"{len(people)} people. More than 2 / more than 5 mmHg worse than with the last reading kept; than with own average and time of day; and the share minus that of the method (95% interval)")
print("| method | mean error | worse than last kept by > 2 | by > 5 | minus the method (> 2) | worse than own average and time of day by > 2 |\n|---|---|---|---|---|---|")
share = lambda m, ref, lim: (Z[m] - Z[ref] > lim).groupby(level="person").mean().reindex(people).values
for m in order:
    a = share(m, M.RULES[0], 2)
    d = a - share("the method", M.RULES[0], 2)
    lo, hi = M.interval(100 * d, boot)[1:]
    print(f"| {m} | {Z[m].mean():.2f} | {a.mean():.1%} | {share(m, M.RULES[0], 5).mean():.1%} | {100 * d.mean():+.1f} points ({lo:+.1f} to {hi:+.1f}) | {share(m, M.RULES[3], 2).mean():.1%} |")
e = A.groupby(["method", "plan", "person"])[["error", "average"]].mean()
val = lambda m, p, c="error": e.loc[(m, p)][c].reindex(people).values
sd = lambda a, b, p, c="error": (val(a, p, c) - val(b, p, c)).std(ddof=1)
print("spread of the difference between people (SD, mmHg), for the power table of the plan: method minus best simple rule {:.2f}, minus last reading kept {:.2f}, no own reading, error of the average, minus simple guess {:.2f}".format(
    sd("the method", M.RULES[3], "schedule"), sd("the method", M.RULES[0], "schedule"), sd("the method", "simple guess", "no own reading", "average")))
