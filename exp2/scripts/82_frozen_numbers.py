"""Experiment 2, for the supplement of the paper: the frozen numbers of every place in plain units (TRIPOD+AI, item 22). Each was learned from 49 or more people; nothing of a single person is printed.
Read from the files of the registered runs; nothing is calculated anew except the change of units."""
import glob
import os
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2final as Z  # noqa: E402
import exp2lib as X  # noqa: E402
import exp2method as M  # noqa: E402

IN = os.environ.get("EXP2_IN", "/kaggle/input")
find = lambda pat: sorted(glob.glob(f"{IN}/**/{pat}", recursive=True))[0]
NAMES = ["average of b (mmHg)", "average of m (mmHg)", "sigma_A (mmHg)", "sigma_1 (mmHg)", "tau_1 (min)", "sigma_2 (mmHg)", "tau_2 (min)", "g_A", "g_D", "sigma_O (mmHg)", "sigma_E (mmHg)", "tau_E (min)", "sigma_W (mmHg)", "sigma_R (mmHg)"]
plain = lambda v: [float(x) if i in (0, 1, 7, 8) else float(np.exp(x)) for i, x in enumerate(np.asarray(v, float))]           # spreads and times are stored as logarithms

if __name__ == "__main__":
    F = {name: dict(np.load(find(f))) for name, f in (("intensive care", "exp2_boston_judged/frozen_boston.npz"), ("worn, 24 hours", "exp2_frozen/frozen_worn.npz"), ("worn, two visits", "exp2_two_visits/frozen_two_visits.npz"), ("surgery", "exp2_seoul_judged/frozen_seoul.npz"))}
    for name, d in F.items():
        print(f"fingerprint of {name}: {Z.fingerprint(d)}")
    for j, bp in ((0, "SBP"), (1, "DBP")):
        print(f"\nThe 14 numbers, {bp}\n| number | start (266 surgery patients) | " + " | ".join(F) + " |\n|" + "---|" * (len(F) + 2))
        col = [plain(M.SURGERY[j])] + [plain(d[f"numbers_{j}"]) for d in F.values()]
        for k, v in enumerate(F.values(), 1):                         # the two averages that the experts use
            col[k][:2] = [float(x) for x in v[f"averages_{j}"]]
        for i, n in enumerate(NAMES):
            print(f"| {n} | " + " | ".join(f"{c[i]:.0f}" if "min" in n and c[i] >= 100 else f"{c[i]:.1f}" if "min" in n or "mmHg" in n else f"{c[i]:.2f}" for c in col) + " |")
        print(f"\nStart weight of the 12 keep experts together, {bp}: " + "; ".join(f"{n} {d[f'shares_{j}'][-12:].sum():.0%}" for n, d in F.items()))
        print(f"\nFactor of the range, {bp}: natural logarithm = number of its class + slope x ln(1 + hours since the last own reading), never below factor 1\n| place | no own reading | 1 | 2 | 3 or 4 | 5 or more | slope |\n|---|---|---|---|---|---|---|")
        for n, d in F.items():
            print(f"| {n} | " + " | ".join(f"{v:+.3f}" for v in d[f"range_{j}"]) + " |")
    for n in ("worn, 24 hours", "worn, two visits"):
        d = F[n]
        for part, text in (("start", "start level (simple guess)"), ("own", "the same formula for the network's value")):
            print(f"\n{n}, {text}: constant + sum of (answer - average) / spread x weight + time of day\n| term | average of the answer | spread of the answer | SBP | DBP |\n|---|---|---|---|---|")
            g, b, c = d[f"{part}_gamma"], d[f"{part}_beta"], d[f"{part}_mean"]
            print(f"| constant |  |  | {c[0]:.2f} | {c[1]:.2f} |")
            for i, a in enumerate(M.ASKED):
                print(f"| {a} | {d[f'{part}_at'][i]:.2f} | {d[f'{part}_sd'][i]:.2f} | {g[i, 0]:+.2f} | {g[i, 1]:+.2f} |")
            for i, a in enumerate(("cos(2 pi h / 24)", "sin(2 pi h / 24)", "cos(4 pi h / 24)", "sin(4 pi h / 24)", "at the study visit")):
                print(f"| {a} |  |  | {b[i, 0]:+.2f} | {b[i, 1]:+.2f} |")
    print("DONE")
