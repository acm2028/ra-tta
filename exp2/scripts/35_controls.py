"""Experiment 2, checks of the first test on the worn sensor (development, the 200 of Aurora-BP). Decides nothing, looks for mistakes.

1 The schedule, the simple rules and their errors are calculated again with other, very plain code straight from the saved readings, and compared with the numbers of the first test.
2 Negative control: in the test people the pulse signals are put into random order inside each person, everything else stays. A gain that remains would point to a mistake.
3 The pulse of the reading before instead of the pulse of now: how much of the gain comes from the moment itself?
Expected, written down before the run: 1 the same numbers to 0.001 mmHg; 2 no gain over the method without signal (interval not below 0); 3 a smaller gain than with the pulse of now."""
import glob
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2lib as X  # noqa: E402
import exp2method as M  # noqa: E402

T0, VERSION = time.time(), "new last layer and pulse rate"
one = lambda env, pat: os.environ.get(env) or glob.glob(pat, recursive=True)[0]
PATH = one("EXP2_DEV", "/kaggle/input/**/exp2_worn/dev.npz")

# ------------------------------------------------------------------ 1. plain code
D, F = np.load(PATH), np.load(one("EXP2_FIRST", "/kaggle/input/**/exp2_first_worn/first_worn.npz"))
cols = F["names"][1].split()                                         # rep person bp plan k truth judge n age home guess, then the four rules (names with spaces)
S = F["S"]
errors = {}
for i in range(len(D["pid"])):
    mine = [r for r in range(len(D["t"])) if D["person"][r] == i]
    life = sorted((r for r in mine if D["phase"][r] == "ambulatory"), key=lambda r: D["t"][r])
    if len(life) < 8:
        continue
    lap = [r for r in mine if D["phase"][r] == "initial" and D["name"][r] == "Sitting arm lap"] or [r for r in mine if D["phase"][r] == "initial" and D["name"][r] == "Sitting arm up"] \
        or [r for r in mine if D["phase"][r] == "initial" and D["name"][r] == "Sitting arm down"]
    known, when, last3, avg, kept = [], None, [], [], []
    for r in lap[:1] + life:
        now, hour, bp = float(D["t"][r]), float(D["clock"][r]), float(D["y"][r][0])
        if D["phase"][r] == "ambulatory" and known:
            kept.append(abs(bp - known[-1])); last3.append(abs(bp - sum(known[-3:]) / len(known[-3:]))); avg.append(abs(bp - sum(known) / len(known)))
        if when is None or (D["phase"][r] == "ambulatory" and now - when >= 240 - 1e-6 and 8 <= hour <= 22):
            known.append(bp); when = now
    errors[i] = [sum(v) / len(v) for v in (kept, last3, avg)]
z = S[(S[:, 2] == 0) & (S[:, 3] == 0) & (S[:, 6] == 1) & (S[:, 0] == 0)]
new = np.array([errors[i] for i in sorted(errors)])
old = np.array([[np.abs(q[:, 11 + c] - q[:, 5]).mean() for c in range(3)] for i in sorted(errors) for q in [z[z[:, 1] == i]]])
print(f"1. plain code, {len(new)} people: last kept {new[:, 0].mean():.3f}, last three {new[:, 1].mean():.3f}, own average {new[:, 2].mean():.3f} mmHg; largest difference to the first test in any person {np.abs(new - old).max():.5f}", flush=True)

# ------------------------------------------------------------------ 2 and 3. wrong pulse signals
REPEATS, FOLDS, VOLUNTEERS = [int(v) for v in os.environ.get("EXP2_SMALL", "2,5,50").split(",")]
P = M.worn(PATH)
KINDS = ["no signal", "pulse of now", "random order inside the person", "pulse of the reading before"]


def job(a):
    rep, f = a
    X.torch.set_num_threads(1)
    fold = np.random.default_rng([20261230, rep]).permutation(np.arange(len(P)) % FOLDS)
    r = np.random.default_rng([20261230, rep, f])
    tr, te = r.permutation(np.flatnonzero(fold != f)), np.flatnonzero(fold == f)
    T, E = [P[i] for i in tr], [P[i] for i in te if P[i]["home"].sum() >= 8]
    start = M.Start(T, [d["y"] for d in T])
    mt, me = M.signal(VERSION, T, E, start, r)
    th0, q, out = X.torch.tensor(M.SURGERY[0], dtype=X.D64), np.random.default_rng([7, rep, f]), []
    seqs = lambda m: [(d["t"], (d["y"] - start(d))[:, 0], v[:, 0]) for d, v in list(zip(T, m))[:VOLUNTEERS]]
    with_, without = M.Model(seqs(mt), th0, zero=True), M.Model(seqs([np.full_like(v, np.nan) for v in mt]), th0, zero=True)
    for d, v in zip(E, me):
        v, s = v[:, 0], start(d)[:, 0]
        teach, judge = M.schedule("Aurora-BP", d["t"], d["clock"], d["home"])
        for k, (model, m) in enumerate(((without, np.full(len(v), np.nan)), (with_, v), (with_, q.permutation(v)), (with_, np.r_[np.nan, v[:-1]]))):
            c = model.run(d["t"], d["y"][:, 0] - s, m, teach)[0] + s
            out.append((rep, d["id"], k, np.abs(c - d["y"][:, 0])[judge].mean()))
    return out


if __name__ == "__main__":
    with get_context("fork").Pool(int(os.environ.get("EXP2_CORES", os.cpu_count()))) as pool:
        R = np.array([v for a in pool.imap_unordered(job, [(r, f) for r in range(REPEATS) for f in range(FOLDS)]) for v in a])
    who = np.unique(R[:, 1])
    E = np.array([[R[(R[:, 1] == i) & (R[:, 2] == k), 3].mean() for k in range(4)] for i in who])
    boot = M.redraws(np.random.default_rng(3), len(who))
    for k, name in enumerate(KINDS):
        print(f"{'2' if k == 2 else '3' if k == 3 else ' '}. {name}: {E[:, k].mean():.2f} mmHg" + ("" if k == 0 else f"; minus no signal {M.say(E[:, k] - E[:, 0], boot)}"))
    print(f"DONE {time.time() - T0:.0f} s")
