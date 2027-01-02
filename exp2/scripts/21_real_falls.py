"""Experiment 2, second detail to step O (no new estimates, decides nothing): what the rule for low pressure does NOT catch. Asked for by the review of version 3 of the plan.
Saved estimates of 19_range_and_low.py, SBP, repair 'smooth', people already used. A number is shown if the lower end of the range is at least 90 mmHg (rule for low pressure),
or if in addition the range is at most 30 mmHg wide to each side (both rules).
F1  of all cuff readings below 90 mmHg: how many came while a number was shown (missed), split by the last own reading; what did the device show then?
F2  of all moments without a number because of low pressure: how many were followed by a reading below 90 or below 100 (is the request justified)?
F3  falls of 20 or 30 mmHg and more below the last own reading, wherever they end: is a number shown, how wrong is it?
F4  people: how many of those with a reading below 90 had at least one of them while a number was shown?
Prints totals over at least 10 people only."""
import glob
import os

import numpy as np
import pandas as pd

find = lambda env, pat: os.environ.get(env) or glob.glob(pat, recursive=True)[0]
PLANS = {60: "one an hour", 240: "one every four hours", 3: "3 at the start", 1: "1 at the start"}


def share(x):
    return f"{x.mean():.0%} ({int(x.sum())} of {len(x)})"


for tag, env in (("choice", "EXP2_CHOICE"), ("check", "EXP2_CHECK")):
    E = pd.read_csv(find(env, f"/kaggle/input/**/exp2_range/{tag}.csv.gz"))
    E = E[(E.bp == 0) & E.plan.isin(list(PLANS))].copy()
    E["low"] = E.c - E.smooth >= 90
    E["both"] = E.low & (E.smooth <= 30)
    print(f"\n===== {tag}: {E.i.nunique()} people, SBP =====")
    for plan, name in PLANS.items():
        Z = E[E.plan == plan]
        B = Z[Z.truth < 90]
        print(f"\n{name}: {len(Z)} moments, {len(B)} readings below 90 of {B.i.nunique()} people")
        print("F1 readings below 90 | missed with the rule for low pressure | missed with both rules | shown then: device, cuff, last own reading (means)")
        for lab, f in (("all", B.truth > 0), ("last own reading below 90", B.held < 90), ("last own reading 90 to 99", (B.held >= 90) & (B.held < 100)), ("last own reading 100 to 119", (B.held >= 100) & (B.held < 120)),
                       ("last own reading 120 or more", B.held >= 120), ("last own reading 100 or more (a real fall)", B.held >= 100)):
            s = B[f]
            if s.i.nunique() >= 10:
                w = s[s.low]
                print(f"  {lab}: {len(s)} readings, {s.i.nunique()} people | {share(s.low)} | {share(s.both)} | " + (f"{w.c.mean():.0f}, {w.truth.mean():.0f}, {w.held.mean():.0f}" if w.i.nunique() >= 10 else "fewer than 10 people"))
        H = Z[~Z.low]
        print(f"F2 moments without a number because of low pressure: {len(H)}, followed by a reading below 90: {share(H.truth < 90)}; below 100: {share(H.truth < 100)}")
        for d in (20, 30):
            s = Z[Z.held - Z.truth >= d]
            if s.i.nunique() >= 10:
                print(f"F3 falls of {d} mmHg or more below the last own reading: {len(s)}, {s.i.nunique()} people; a number is shown at {share(s.low)}, with both rules {share(s.both)}; the device is {(s.c - s.truth).mean():.0f} mmHg too high on average, the last reading kept {(s.held - s.truth).mean():.0f}; inside the range {share((s.c - s.truth).abs() <= s.smooth)}")
        g = B.groupby("i").low.any()
        g2 = B.groupby("i").both.any()
        print(f"F4 people with a reading below 90: {len(g)}; at least one of them while a number was shown: {share(g)}, with both rules {share(g2)}")
