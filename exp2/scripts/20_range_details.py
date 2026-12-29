"""Experiment 2, details to step O (no new estimates, decides nothing): the saved estimates of 19_range_and_low.py, SBP, repair 'smooth'.
D1  both display rules together: no number if the lower end of the range is below 90 mmHg, or if the range is wider than a limit to each side.
D2  what the low-pressure rule costs people by their usual pressure (average of all their readings), to know what to expect outside intensive care.
D3  does the range hold in groups that are known when the estimate is made (last reading low, middle, high), and on which side do readings fall outside?
D4  the share inside when every reading counts the same instead of every person (steps M and N counted partly that way).
Prints totals over people only."""
import glob
import os

import numpy as np
import pandas as pd

find = lambda env, pat: os.environ.get(env) or glob.glob(pat, recursive=True)[0]
PLANS = {60: "one an hour", 240: "one every four hours", 1: "1 at the start", 2: "2 at the start", 3: "3 at the start", 5: "5 at the start"}
per = lambda x, i: x.groupby(i).mean().mean()                        # every person counts the same

for tag, env in (("choice", "EXP2_CHOICE"), ("check", "EXP2_CHECK")):
    E = pd.read_csv(find(env, f"/kaggle/input/**/exp2_range/{tag}.csv.gz"))
    E = E[E.bp == 0].copy()
    E["err"], E["low"] = (E.c - E.truth).abs(), E.c - E.smooth
    E["inside"] = E.err <= E.smooth
    print(f"\n===== {tag}: {E.i.nunique()} people, SBP =====")
    print("D1. no number if the lower end is below 90, or if the range is wider than the limit to each side\n"
          "| schedule | limit of the width | without a number, all reasons | because of the lower end | because of the width alone | error shown | error not shown | error of the last reading kept, same moments as shown | shown and followed by a reading below 90 |\n|" + "---|" * 9)
    for plan, name in PLANS.items():
        Z = E[E.plan == plan]
        for lim in (25, 30, 35, 999):
            low, wide = Z.low < 90, Z.smooth > lim
            show = ~(low | wide)
            if show.sum() < 50:
                print(f"| {name} | {lim} | {per(~show, Z.i):.0%} | fewer than 50 numbers shown |")
                continue
            print(f"| {name} | {lim if lim < 999 else 'none'} | {per(~show, Z.i):.0%} | {per(low, Z.i):.0%} | {per(wide & ~low, Z.i):.0%} | {Z.err[show].mean():.1f} ({show.sum()}) | {Z.err[~show].mean():.1f} | "
                  f"{(Z.held - Z.truth).abs()[show].mean():.1f} | {(Z.truth[show] < 90).mean():.1%} |")
    print("The width alone, every schedule with own readings: error where the range is at most 30 to each side against wider ones")
    Z = E[E.n > 0]
    for name, s in (("at most 30", Z[Z.smooth <= 30]), ("wider", Z[Z.smooth > 30])):
        print(f"  {name}: {len(s)} moments, {s.i.nunique()} people, error {s.err.mean():.1f}, within 10 / 15 / 20 mmHg {(s.err <= 10).mean():.0%} / {(s.err <= 15).mean():.0%} / {(s.err <= 20).mean():.0%}")
    usual = E[E.plan == 60].groupby("i").truth.mean()
    print("D2. by the usual pressure of the person: moments without a number because of the lower end (every person counts the same), shown numbers followed by a reading below 90, readings below 90 without any rule")
    for plan in (60, 240):
        Z = E[E.plan == plan].assign(u=lambda x: x.i.map(usual))
        for a, b in ((0, 100), (100, 110), (110, 120), (120, 130), (130, 140), (140, 400)):
            s = Z[(Z.u >= a) & (Z.u < b)]
            if s.i.nunique() >= 10:
                v = s.low >= 90
                print(f"  {PLANS[plan]}, usual {a} to {b}: {s.i.nunique()} people; without a number {per(~v, s.i):.0%}; shown and then below 90 {(s.truth[v] < 90).mean() if v.sum() >= 50 else float('nan'):.1%} of {v.sum()}; below 90 at all {(s.truth < 90).mean():.1%}")
    print("D3. share inside, below the lower end, above the upper end, by the last own reading")
    for plan in (60, 240, 1, 3):
        Z = E[E.plan == plan]
        for name, f in (("last below 100", Z.held < 100), ("last 100 to 139", (Z.held >= 100) & (Z.held < 140)), ("last 140 or more", Z.held >= 140), ("all", Z.held > 0)):
            s = Z[f]
            if s.i.nunique() >= 10:
                print(f"  {PLANS[plan]}, {name}: {s.i.nunique()} people; inside {per(s.inside, s.i):.1%}; below {per(s.truth < s.c - s.smooth, s.i):.1%}; above {per(s.truth > s.c + s.smooth, s.i):.1%}")
    print("D4. inside, every person / every reading counts the same, before and after the repair")
    for plan, name in {0: "no own reading", **PLANS}.items():
        s = E[E.plan == plan]
        print(f"  {name}: before {per(s.err <= s.h, s.i):.1%} / {(s.err <= s.h).mean():.1%}; after {per(s.inside, s.i):.1%} / {s.inside.mean():.1%}")
