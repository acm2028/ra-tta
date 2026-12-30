"""Experiment 2: the 90% range and the display on the worn sensor again (development, the 200 of Aurora-BP), now with the whole network as the signal (change 8). Plan, section 7. The same
script as 33_worn_range.py; only the signal is another one, from 44_networks_all_repeats.py."""
import glob
import os
import re
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2lib as X  # noqa: E402
import exp2method as M  # noqa: E402

VERSION = "whole network"
RULES = f"""RULES, those of the first range test, written down again before the networks were trained (exp2/log.md, commit ace6bf6). Same people, stream, schedule and folds; signal: '{VERSION}'.
The width of the range is multiplied by a factor that the volunteers teach: each of the 50 is predicted by a model that 40 others taught. The factor depends on the number of own
readings and on the age of the last one, and it never makes the range narrower ('smooth' of step O).
A The range holds 85 to 95% of the SBP readings in every group: 0, 1, 2, 3 and 5 readings at the start, the schedule, last own reading under 1 h, 1 to 4 h and over 4 h old.
B Width limit: the smallest of 25, 30 and 35 mmHg to each side that leaves a number in at least half of the moments on the schedule; if none does, 35.
C With 'no number if the lower end is below 90 mmHg' at most 5% of the numbers shown on the schedule are followed by a reading below 90. The four numbers of the plan are reported
together: shown numbers followed by low pressure, low readings missed, real falls missed (last own reading 100 or more), needless requests."""
PLANS = {"no own reading": 0, "1 at the start": 1, "2 at the start": 2, "3 at the start": 3, "5 at the start": 5, "schedule": None}
REPEATS, FOLDS, VOLUNTEERS = [int(v) for v in os.environ.get("EXP2_SMALL", "4,5,50").split(",")]
T0, OUT = time.time(), Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_range_again"))
COLS = ["rep", "person", "bp", "plan", "k", "c", "h", "truth", "n", "age", "judge", "home", "held"]


def every(model, d, s, e, j, rep):
    """All plans of one person: one row per moment."""
    out = []
    for p, k in enumerate(PLANS.values()):
        teach, judge = M.schedule("Aurora-BP", d["t"], d["clock"], d["home"], k)
        c, h, n = model.run(d["t"], d["y"][:, j] - s, e, teach)
        at = np.maximum(n - 1, 0)
        own = np.flatnonzero(teach)
        last = own[at] if len(own) else np.zeros(len(n), int)
        out.append(np.c_[np.full((len(c), 4), (rep, d["id"], j, p)), np.arange(len(c)), c + s, h, d["y"][:, j], n, np.where(n > 0, d["t"] - d["t"][last], np.nan), judge, d["home"], np.where(n > 0, d["y"][last, j], np.nan)])
    return np.concatenate(out)


def job(a):
    rep, f = a
    X.torch.set_num_threads(1)
    fold = np.random.default_rng([20261230, rep]).permutation(np.arange(len(P)) % FOLDS)
    r = np.random.default_rng([20261230, rep, f])
    tr, te = r.permutation(np.flatnonzero(fold != f)), np.flatnonzero(fold == f)
    T, E = [P[i] for i in tr], [P[i] for i in te if P[i]["home"].sum() >= 8]
    start = M.Start(T, [d["y"] for d in T])
    N = dict(np.load(FILES[a]))
    assert (N["train"] == tr).all()
    cut = lambda i: N["A"][BASE[i]:BASE[i + 1]]
    own = M.Start(T, [cut(i) for i in tr])                            # freed from answers and time of day, as every signal
    a, b = [cut(i) - own(P[i]) for i in tr], [cut(i) - own(P[i]) for i in te if P[i]["home"].sum() >= 8]
    rows, part = [], np.arange(VOLUNTEERS) % 5
    for j in (0, 1):
        th0 = X.torch.tensor(M.SURGERY[j], dtype=X.D64)
        seq = lambda i: (T[i]["t"], (T[i]["y"] - start(T[i]))[:, j], a[i][:, j])
        R = []
        for q in range(5):
            m = M.Model([seq(i) for i in np.flatnonzero(part != q)], th0, zero=True)
            R += [every(m, T[i], start(T[i])[:, j], a[i][:, j], j, rep) for i in np.flatnonzero(part == q)]
        R = pd.DataFrame(np.concatenate(R), columns=COLS)
        R = R[(R.home == 1) & (R.k > 0)]
        F = M.learn_range(R.person.values, R.n.values, R.age.values, ((R.c - R.truth).abs() / R.h).values)
        m = M.Model([seq(i) for i in range(VOLUNTEERS)], th0, zero=True)
        Z = np.concatenate([every(m, d, start(d)[:, j], x[:, j], j, rep) for d, x in zip(E, b)])
        rows.append(np.c_[Z, Z[:, 6] * F(Z[:, 8], Z[:, 9])])
    return np.concatenate(rows)


def table(head, lines):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for v in lines:
        print("| " + " | ".join(v) + " |")


P = M.worn(os.environ.get("EXP2_DEV") or glob.glob("/kaggle/input/**/exp2_worn/dev.npz", recursive=True)[0])
BASE = np.r_[0, np.cumsum([len(d["t"]) for d in P])]
FILES = {tuple(map(int, re.search(r"r(\d+)_f(\d+)\.npz$", v).groups())): v for v in glob.glob((os.environ.get("EXP2_NETWORKS") or "/kaggle/input/**/exp2_networks2") + "/r*_f*.npz", recursive=True)}
if __name__ == "__main__":
    print(RULES + "\n", flush=True)
    R = []
    with get_context("fork").Pool(int(os.environ.get("EXP2_CORES", os.cpu_count()))) as pool:
        for k, a in enumerate(pool.imap_unordered(job, [(r, f) for r in range(REPEATS) for f in range(FOLDS)])):
            R.append(a)
            print(f"  {k + 1} of {REPEATS * FOLDS} folds done, {time.time() - T0:.0f} s", flush=True)
    A = pd.DataFrame(np.concatenate(R), columns=[*COLS, "wide"])
    A = A[A.judge == 1].reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "range_again.npz", A=A.values.astype("f4"), names=" ".join(A.columns))
    A["a"], plan = (A.c - A.truth).abs(), {p: i for i, p in enumerate(PLANS)}
    G = {**{p: A.plan == i for p, i in plan.items()}, "last own reading under 1 h": (A.n > 0) & (A.age <= 60), "1 to 4 h": (A.n > 0) & (A.age > 60) & (A.age <= 240), "over 4 h": A.age > 240,
         "over 8 h": A.age > 480, "schedule, day": (A.plan == plan["schedule"]) & (A.age < 480), "schedule, night (last over 8 h)": (A.plan == plan["schedule"]) & (A.age >= 480)}
    one = lambda s, q: s.groupby([q.rep, q.person]).mean().groupby(level=1).mean()                                  # one value per person
    asked = [*PLANS, "last own reading under 1 h", "1 to 4 h", "over 4 h"]
    for j, bp in ((0, "SBP"), (1, "DBP")):
        lines, held = [], {}
        for g, f in G.items():
            q = A[f & (A.bp == j)]
            x, y = one((q.a <= q.h).astype(float), q), one((q.a <= q.wide).astype(float), q)
            held[g] = y.mean()
            lines.append([g, str(len(y)), f"{x.mean():.1%}, {one(q.h, q).mean():.0f}", f"{y.mean():.1%}, {one(q.wide, q).mean():.0f}", f"{(y < .75).mean():.0%}"])
        print(f"\n{'A. ' if j == 0 else ''}{bp}: share of readings inside the 90% range, and its mean half width in mmHg")
        table(["group", "people", "before", "after", "people with fewer than 75% inside"], lines)
        if j == 0:
            v = [held[g] for g in asked]
            print(f"   RULE A {'PASSES' if min(v) >= .85 and max(v) <= .95 else 'fails'}: {min(v):.1%} to {max(v):.1%} in the {len(v)} groups")
    S = A[A.bp == 0]
    print("\nB. Moments with a number, SBP, by the limit on the width alone, and together with 'lower end 90 or higher'")
    lines, share = [], {}
    for lim in (20, 25, 30, 35, 40, 999):
        row = [f"{lim} mmHg" if lim < 999 else "no limit"]
        for p in ("schedule", "1 at the start", "3 at the start", "5 at the start"):
            q = S[S.plan == plan[p]]
            share[lim, p] = one((q.wide <= lim).astype(float), q).mean()
            row.append(f"{share[lim, p]:.0%}, {one(((q.wide <= lim) & (q.c - q.wide >= 90)).astype(float), q).mean():.0%}")
        lines.append(row)
    table(["at most, to each side", "schedule", "1 at the start", "3 at the start", "5 at the start"], lines)
    limit = next((v for v in (25, 30, 35) if share[v, "schedule"] >= .5), 35)
    print(f"   RULE B: the limit is {limit} mmHg")
    some = lambda show, f, q: f"{show[f].mean():.0%} of {f.sum() / REPEATS:.0f}" if q.person[f].nunique() >= 10 else "fewer than 10 people"
    print("\nC. Low pressure (SBP below 90)")
    lines = []
    for p in ("schedule", "1 at the start", "3 at the start"):
        q = S[S.plan == plan[p]]
        low, fall = q.truth < 90, (q.truth < 90) & (q.held >= 100)
        for name, show in (("no rule", q.wide > 0), ("lower end 90 or higher", q.c - q.wide >= 90), (f"and at most {limit} to each side", (q.c - q.wide >= 90) & (q.wide <= limit))):
            ask = q.c - q.wide < 90
            lines.append([p, name, f"{show.mean():.0%}", f"{(q.truth[show] < 90).mean():.1%} of {show.sum() / REPEATS:.0f}", some(show, low, q), some(show, fall, q),
                          "-" if name == "no rule" else f"{1 - low[ask].mean():.0%} of {ask.sum() / REPEATS:.0f}", f"{q.a[show].mean():.1f}, last kept {(q.held - q.truth).abs()[show].mean():.1f}"])
            if p == "schedule" and name == "lower end 90 or higher":
                ok = (q.truth[show] < 90).mean()
    table(["schedule", "rule", "moments with a number", "numbers followed by a reading below 90", "low readings while a number was shown", "real falls while a number was shown", "needless requests because of low pressure", "error at the numbers shown"], lines)
    print(f"   RULE C {'PASSES' if ok <= .05 else 'fails'}: {ok:.1%}")
    q = S[S.plan == plan["schedule"]]
    lines = [[f"{a} to {b}", str(int(len(z) / REPEATS)), f"{z.a.mean():.1f}", f"{(z.held - z.truth).abs().mean():.1f}", f"{(z.a <= 10).mean():.0%} / {(z.a <= 15).mean():.0%} / {(z.a <= 20).mean():.0%}"]
             for a, b in ((0, 15), (15, 20), (20, 25), (25, 30), (30, 35), (35, 99)) for z in [q[(q.wide >= a) & (q.wide < b)]] if len(z) >= 50 * REPEATS]
    print("\nD. Does the width tell how good a number is? Schedule, SBP")
    table(["half width", "moments", "error of the method", "error of the last reading kept", "within 10 / 15 / 20 mmHg"], lines)
    print(f"DONE {time.time() - T0:.0f} s")
