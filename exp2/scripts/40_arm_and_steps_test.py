"""Experiment 2, development on the 200 of Aurora-BP: do arm position, movement and steps help beside the pulse? Change 5 of the plan."""
import glob
import os
import sys
import time
import warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2lib as X  # noqa: E402
import exp2method as M  # noqa: E402

warnings.filterwarnings("ignore")
RULES = """RULES, written down before the run (change 5). Same people, stream, schedule, folds, volunteers and method as in the first test. Three signals: the pulse as now (new last layer with the
pulse rate) | arm angle, movement and the steps of the last 5 and 30 minutes, without the pulse | both, the pulse on what arm and steps leave open. Where one source is missing the
other one still speaks.
Arm and steps are taken into the method if, together with the pulse, they lower the SBP error on the schedule by at least 0.1 mmHg against the pulse as now, 95% interval below 0.
If they are taken, every rival gets them too, and the comparison with the rivals is run again."""
SIGNALS = ["pulse as now", "arm, movement and steps", "pulse, arm, movement and steps"]
PLANS = {"schedule": None, "no own reading": 0, "1 at the start": 1, "3 at the start": 3}
REPEATS, FOLDS, VOLUNTEERS = [int(v) for v in os.environ.get("EXP2_SMALL", "4,5,50").split(",")]
T0, OUT = time.time(), Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_arm_steps"))
pulse = lambda d: np.c_[d["F"], d["rate"]]
arm = lambda d: d["arm"]


def job(a):
    rep, f = a
    X.torch.set_num_threads(1)
    fold = np.random.default_rng([20261230, rep]).permutation(np.arange(len(P)) % FOLDS)
    r = np.random.default_rng([20261230, rep, f])
    tr, te = r.permutation(np.flatnonzero(fold != f)), np.flatnonzero(fold == f)
    T, E = [P[i] for i in tr], [P[i] for i in te if P[i]["home"].sum() >= 8]
    start, rows, note = M.Start(T, [d["y"] for d in T]), [], []
    for v, parts in enumerate(([pulse], [arm], [arm, pulse])):
        mt, me = M.stacked(parts, T, E, start, np.random.default_rng([20261230, rep, f, 40]))
        for d, m in zip(E, me):
            k = d["home"] & np.isfinite(m[:, 0])
            if k.sum() >= 8:
                e = (d["y"] - start(d))[k]
                note.append((d["id"], v, *[np.corrcoef(m[k, j], e[:, j])[0, 1] for j in (0, 1)]))
        for j in (0, 1):
            model = M.Model([(d["t"], (d["y"] - start(d))[:, j], m[:, j]) for d, m in list(zip(T, mt))[:VOLUNTEERS]], X.torch.tensor(M.SURGERY[j], dtype=X.D64), zero=True)
            for d, m in zip(E, me):
                s = start(d)[:, j]
                for p, k in enumerate(PLANS.values()):
                    teach, judge = M.schedule("Aurora-BP", d["t"], d["clock"], d["home"], k)
                    c, h, n = model.run(d["t"], d["y"][:, j] - s, m[:, j], teach)
                    kept = M.simple(d["y"][:, j], teach, start.time(d)[:, j])[0]
                    rows.append(np.c_[np.full((len(c), 5), (rep, d["id"], j, v, p)), np.arange(len(c)), c + s, h, d["y"][:, j], judge, kept, d["home"], d["steps5"]])
    return np.concatenate(rows), np.array(note)


P = M.worn(os.environ.get("EXP2_DEV") or glob.glob("/kaggle/input/**/exp2_worn/dev.npz", recursive=True)[0])
S = np.load(os.environ.get("EXP2_STEPS") or glob.glob("/kaggle/input/**/exp2_worn_steps/steps.npz", recursive=True)[0])["steps"].astype(float)
for d in P:
    s = S[d["row"]]
    s[~d["home"], 2:4] = np.where(np.isfinite(s[~d["home"], 2:4]), s[~d["home"], 2:4], 0.)                       # at the visit people had been sitting for ten minutes
    a = np.radians(s[:, 0])
    d["arm"], d["steps5"] = np.c_[np.sin(a), np.cos(a), np.log(s[:, 1] + 1e-3), np.log1p(s[:, 2]), np.log1p(s[:, 3])], s[:, 2]


def table(head, lines):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for v in lines:
        print("| " + " | ".join(v) + " |")


if __name__ == "__main__":
    print(RULES + "\n", flush=True)
    has = np.concatenate([np.isfinite(d["arm"]).all(1)[d["home"]] for d in P])
    print(f"{len(P)} people; arm, movement and steps known for {has.mean():.0%} of the daily-life readings, for no reading at all in {np.mean([not np.isfinite(d['arm']).all(1)[d['home']].any() for d in P]):.0%} of the people")
    R, N = [], []
    with get_context("fork").Pool(int(os.environ.get("EXP2_CORES", os.cpu_count()))) as pool:
        for k, (a, b) in enumerate(pool.imap_unordered(job, [(r, f) for r in range(REPEATS) for f in range(FOLDS)])):
            R.append(a); N.append(b)
            print(f"  {k + 1} of {REPEATS * FOLDS} folds done, {time.time() - T0:.0f} s", flush=True)
    A = pd.DataFrame(np.concatenate(R), columns=["rep", "person", "bp", "signal", "plan", "k", "c", "h", "truth", "judge", "kept", "home", "steps"])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "arm_steps.npz", A=A.values.astype("f4"), names=" ".join(A.columns))
    A["a"], A["b"] = (A.c - A.truth).abs(), (A.kept - A.truth).abs()
    J = A[A.judge == 1]
    Z = J.groupby(["bp", "signal", "plan", "person"]).a.mean()
    people = np.sort(J.person.unique())
    boot = M.redraws(np.random.default_rng(20261230), len(people))
    val = lambda j, v, p: Z.loc[(j, v, p)].reindex(people).values
    for j, bp in ((0, "SBP"), (1, "DBP")):
        print(f"\n{bp}: mean error in mmHg, {len(people)} people; in brackets: minus the pulse as now (95% interval)")
        table(["signal", *PLANS], [[n, *[f"{val(j, v, p).mean():.2f}" + ("" if v == 0 else f" ({M.say(val(j, v, p) - val(j, 0, p), boot)})") for p in range(4)]] for v, n in enumerate(SIGNALS)])
    N = pd.DataFrame(np.concatenate(N), columns=["person", "signal", "sbp", "dbp"]).groupby(["signal", "person"]).mean()
    print("\nAverage correlation with blood pressure inside a person, beyond answers and time of day (people with at least 8 readings): " + "; ".join(f"{n} SBP {N.loc[v].sbp.mean():.2f}, DBP {N.loc[v].dbp.mean():.2f} ({len(N.loc[v])} people)" for v, n in enumerate(SIGNALS)))
    q = J[(J.bp == 0) & (J.plan == 0)]
    lines = []
    for name, i in (("no step in the last 5 minutes", q.steps == 0), ("1 to 100 steps", (q.steps > 0) & (q.steps <= 100)), ("more than 100 steps", q.steps > 100), ("steps not known", q.steps.isna())):
        g = q[i].groupby(["signal", "person"])[["a", "b"]].mean()
        if len(g.loc[0]) >= 10:
            lines.append([name, str(int(i.sum() / 3 / REPEATS)), f"{g.loc[0].b.mean():.1f}", *[f"{g.loc[v].a.mean():.1f}" for v in range(3)]])
    print("\nSBP on the schedule by the steps before the reading")
    table(["group", "readings", "last reading kept", *SIGNALS], lines)
    w = q.assign(d=q.a - q.b).groupby(["signal", "rep", "person"]).d.mean()
    print("people whose SBP error is more than 2 mmHg above that of the last reading kept: " + ", ".join(f"{n} {(w.loc[v] > 2).mean():.1%}" for v, n in enumerate(SIGNALS)))
    m, lo, hi = M.interval(val(0, 2, 0) - val(0, 0, 0), boot)
    print(f"\nRULE: {'TAKEN' if m <= -.1 and hi < 0 else 'NOT taken'}: with arm, movement and steps beside the pulse {m:+.2f} mmHg ({lo:+.2f} to {hi:+.2f}) on the schedule")
    print(f"DONE {time.time() - T0:.0f} s")
