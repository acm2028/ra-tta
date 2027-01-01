"""Experiment 2, AFTER THE ANSWERS, exploratory (not registered; rules in exp2/log.md, 1 January 2027, 16:45): without an own cuff reading, how many volunteers does the model need?

At rest (two-visit group): 50, 100, 200 and 300 people teach, twenty random groups of each size, all others are judged. In daily life, before any own reading (the 342 people of question 2): the
twenty other groups of 50 development people of 81_other_volunteers.py, and all 197 together. Error of the person's average SBP, model against the simple guess. Networks, method and code stay the
same. Totals only."""
import glob
import json
import os
import sys
import time
import warnings
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2final as Z  # noqa: E402
import exp2lib as X  # noqa: E402
import exp2method as M  # noqa: E402
import exp2net as N  # noqa: E402
import exp2raw as R  # noqa: E402

warnings.filterwarnings("ignore")
IN, T0, DRAWS, SIZES = os.environ.get("EXP2_IN", "/kaggle/input"), time.time(), int(os.environ.get("EXP2_DRAWS", 20)), [int(v) for v in os.environ.get("EXP2_SIZES", "50,100,200,300").split(",")]
say = lambda *a: print(f"[{time.time() - T0:5.0f} s]", *a, flush=True)
one = lambda pat: sorted(glob.glob(f"{IN}/**/{pat}", recursive=True))[0]
X.torch.set_num_threads(1)
others = lambda draw, n, first, size: np.random.default_rng(20270100 + draw).permutation(np.arange(first, n))[:size]                             # with size 50 the groups of 81


def signal(people, windows, P, root):
    """Mean value of the three final networks for every reading, one array per person (as in 81_other_volunteers.py)."""
    D = N.Data(P, people, windows, "cpu", N.nets("cpu", root))
    each = np.full((3, D.base[-1], 2), np.nan)
    for s, p in enumerate(X.torch.load(one("exp2_change_final/final_networks.pt"), map_location="cpu", weights_only=False)):
        r, v = N.unpack(p, D, s, "cpu").tell(range(len(P)))
        each[s, r] = v
    return [each.mean(0)[a:b] for a, b in zip(D.base[:-1], D.base[1:])]


def sizes(F, d, v, judge):
    """Size of the error of the person's average SBP: model, simple guess."""
    s, t = F.start(d)[:, 0], d["t"] - d["t"][0]
    e = F.models[0].run(t, np.zeros(len(t)), v[:, 0] - F.own(d)[:, 0], np.zeros(len(t), bool))[0] + s
    return abs((e - d["y"][:, 0])[judge].mean()), abs((s - d["y"][:, 0])[judge].mean())


def result(e):
    e = np.array(e)
    return (len(e), e[:, 0].mean(), e[:, 1].mean(), *M.interval(e[:, 0] - e[:, 1], M.redraws(np.random.default_rng(20261230), len(e)), 98.333))


def at_rest(job):
    size, draw = job
    who = np.arange(size) if draw == 0 else others(draw, len(V), 50, size)
    F = Z.Frozen(Z.settle("two visits", [V[i] for i in who], [VV[i] for i in who], np.arange(size)))
    return size, draw, result([sizes(F, V[i], VV[i], slice(None)) for i in np.setdiff1d(np.arange(len(V)), who)])


def daily(draw):
    who = np.arange(len(DEV)) if draw < 0 else W_TEACH if draw == 0 else others(draw, len(DEV), 0, 50)
    F = Z.Frozen(Z.settle("Aurora-BP", DEV, DEVV, who))
    return draw, result([sizes(F, d, v, M.schedule("Aurora-BP", d["t"], d["clock"], d["home"], 0)[1]) for d, v in zip(W, WV)])


def table(title, lines):
    print(f"\n{title}\n| volunteers | group | people judged | the method | simple guess | difference (98.333% interval) |\n|---|---|---|---|---|---|")
    for n, g, (k, m, s, *d) in lines:
        print(f"| {n} | {g} | {k} | {m:.2f} | {s:.2f} | {d[0]:+.2f} ({d[1]:+.2f} to {d[2]:+.2f}) |")


def total(name, d, draws):
    d = np.array(d)
    print(f"    {name}: gain over the simple guess {-d[:, 0].max():+.2f} to {-d[:, 0].min():+.2f}, middle {-np.median(d[:, 0]):+.2f} mmHg; above 0 in {(d[:, 0] < 0).sum()} of {draws} groups, interval below 0 in {(d[:, 2] < 0).sum()}, interval above 0 (worse) in {(d[:, 1] > 0).sum()}, at least 0.5 mmHg in {(d[:, 0] <= -.5).sum()}")


if __name__ == "__main__":
    DEV, pid = M.worn(one("exp2_worn/dev.npz")), np.load(one("exp2_worn/dev.npz"))["pid"].astype(str)
    split, A, off = json.loads(Path(one("exp2_worn/split.json")).read_text()), np.load(one("exp2_change_final/final.npz"))["A"], np.r_[0, np.cumsum([len(d["t"]) for d in DEV])]
    DEVV, at = [A[a:b] for a, b in zip(off[:-1], off[1:])], {pid[d["id"]]: i for i, d in enumerate(DEV)}
    W_TEACH, root = np.array([at[p] for p in split["teach"] if p in at]), os.environ.get("EXP2_MODELS", IN)
    f = [one("exp2_24_hours/people.npz"), one("exp2_24_hours/windows.npz")]
    W = M.worn(f[0])
    WV, use = signal(*f, W, root), [i for i, d in enumerate(W) if d["home"].sum() >= 8 and M.schedule("Aurora-BP", d["t"], d["clock"], d["home"], 0)[1].any()]
    W, WV = [W[i] for i in use], [WV[i] for i in use]
    f = [one("exp2_two_visits/people.npz"), one("exp2_two_visits/windows.npz")]
    D = dict(np.load(f[0]))
    V = R.visits(D, D["answers"])
    VV = signal(*f, V, root)
    say(f"worn sensor: {len(DEV)} development people with a stream, {len(W)} judged in daily life, {len(V)} with two visits; {DRAWS} groups of each size")
    with get_context("fork").Pool(int(os.environ.get("EXP2_CORES", os.cpu_count()))) as pool:
        life = sorted(pool.imap_unordered(daily, range(-1, DRAWS + 1)))
        say("daily life done")
        jobs = [(50, 0)] + [(n, k) for n in sorted(SIZES, reverse=True) for k in range(1, DRAWS + 1)]
        rest = sorted(pool.imap_unordered(at_rest, jobs))
        say("at rest done")
    name = lambda k: "registered" if k == 0 else f"group {k}" if k > 0 else "all"
    table("AT REST, two visits, no own reading. Error of the person's average SBP", [(n, name(k), r) for n, k, r in rest])
    for n in SIZES:
        total(f"{n} volunteers", [r[3:] for m, k, r in rest if m == n and k], DRAWS)
    table("DAILY LIFE, 342 people of question 2, before any own reading. Error of the person's average SBP", [(50 if k >= 0 else len(DEV), name(k), r) for k, r in life])
    total("50 volunteers", [r[3:] for k, r in life if k > 0], DRAWS)
    say("DONE")
