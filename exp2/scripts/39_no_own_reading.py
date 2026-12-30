"""Experiment 2, development on the 200 of Aurora-BP: can the pulse say something about the usual level of a person who has no own cuff reading? Main question 3, change 6 of the plan."""
import glob
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2method as M  # noqa: E402

RULES = """RULES, written down before the run (change 6). No own cuff reading is ever used. Two situations: (A) at rest, as in main question 3: the sitting and lying readings of both study visits,
people with at least 3; (B) daily life, people with at least 8 readings. Measure: the error of the person's average (average of the estimates against average of the readings), SBP.
Five folds by person, four times; everything is learned from the other people. The pulse may use only the moments up to now.
Five ways to add the pulse to the simple guess (questions and clock): the network's value as it is (SBP and DBP) | the pulse rate | both | a level layer: ridge between people on the 384
frozen features and the pulse rate | the level layer and the network's value.
The way with the lowest error in (A) is taken if its error is below that of the simple guess, 95% interval below 0, and if in (B) it is not above it. Otherwise the start level stays without
the pulse, and a person without an own reading gets a range and the request for a reading.
Five ways are tried on the same people, so the best one looks a little too good. Only the locked people decide."""
WAYS = ["network's value as it is", "pulse rate", "network's value and pulse rate", "level layer", "level layer and network's value"]
REST = ["Sitting arm down", "Sitting arm lap", "Sitting arm up", "Supine 1", "Supine 2"]
REPEATS, FOLDS = [int(v) for v in os.environ.get("EXP2_SMALL", "4,5").split(",")]
T0 = time.time()
print(RULES + "\n", flush=True)
D = {k: v for k, v in np.load(os.environ.get("EXP2_DEV") or glob.glob("/kaggle/input/**/exp2_worn/dev.npz", recursive=True)[0]).items()}


def stream(kind, least):
    P = []
    for i in range(len(D["pid"])):
        k = np.flatnonzero(D["person"] == i)
        k = k[(np.isin(D["name"][k], REST) & (D["phase"][k] != "ambulatory")) if kind == "rest" else D["phase"][k] == "ambulatory"]
        k = k[np.argsort(D["t"][k], kind="stable")]
        if len(k) >= least:
            P.append({"id": i, "t": D["t"][k], "clock": D["clock"][k], "home": np.ones(len(k), bool), "y": D["y"][k].astype(float), "answers": D["answers"][i, :5], "net": D["net"][k].mean(1).astype(float),
                      "F": D["feature"][k].astype(float), "rate": D["rate"][k].astype(float)[:, None]})
    return P


GET = {WAYS[0]: lambda d: d["net"], WAYS[1]: lambda d: d["rate"], WAYS[2]: lambda d: np.c_[d["net"], d["rate"]], WAYS[3]: lambda d: np.c_[d["F"], d["rate"]]}
result = {}
for kind, least, name in (("rest", 3, "A. at rest, both visits"), ("day", 8, "B. daily life")):
    P = stream(kind, least)
    err = {m: np.zeros((REPEATS, len(P), 2)) for m in ("one value for everybody", "simple guess", *WAYS)}
    single, told = {m: np.zeros((REPEATS, len(P), 2)) for m in err}, {m: [] for m in WAYS}
    for rep in range(REPEATS):
        fold = np.random.default_rng([20261230, 39, rep]).permutation(np.arange(len(P)) % FOLDS)
        for f in range(FOLDS):
            T, E = [P[i] for i in np.flatnonzero(fold != f)], np.flatnonzero(fold == f)
            start = M.Start(T, [d["y"] for d in T])
            fixed = np.mean([d["y"].mean(0) for d in T], 0)
            add = {m: M.Level(T, [d["y"] for d in T], [g(d) for d in T], start) for m, g in GET.items()}
            for m in GET:
                told[m].append(add[m].told)
            # both together: the network's value on what the level layer leaves in people who were left out (five inner parts)
            part, left = np.random.default_rng(f).permutation(np.arange(len(T)) % 5), [None] * len(T)
            for q in range(5):
                inner = [T[i] for i in np.flatnonzero(part != q)]
                s2 = M.Start(inner, [d["y"] for d in inner])
                l2 = M.Level(inner, [d["y"] for d in inner], [GET[WAYS[3]](d) for d in inner], s2)
                for i in np.flatnonzero(part == q):
                    left[i] = T[i]["y"] - s2(T[i]) - l2(T[i], GET[WAYS[3]](T[i])) + start(T[i])
            second = M.Level(T, left, [GET[WAYS[0]](d) for d in T], start)
            told[WAYS[4]].append(second.told)
            for i in E:
                d = P[i]
                s = start(d)
                est = {"one value for everybody": np.repeat(fixed[None], len(s), 0), "simple guess": s, **{m: s + add[m](d, g(d)) for m, g in GET.items()}}
                est[WAYS[4]] = est[WAYS[3]] + second(d, d["net"])
                for m, e in est.items():
                    err[m][rep, i], single[m][rep, i] = np.abs((e - d["y"]).mean(0)), np.abs(e - d["y"]).mean(0)
    boot = M.redraws(np.random.default_rng(39), len(P))
    print(f"\n{name}: {len(P)} people, {sum(len(d['y']) for d in P)} readings. Mean error in mmHg; in brackets: minus the simple guess (95% interval)\n| | SBP, person's average | DBP, person's average | SBP, single readings | share of the level explained in people left out, SBP / DBP |\n|---|---|---|---|---|")
    for m in err:
        a, b = err[m].mean(0), single[m].mean(0)
        g, h = err["simple guess"].mean(0), single["simple guess"].mean(0)
        note = "" if m not in told else " / ".join(f"{v:.1%}" for v in np.mean(told[m], 0))
        say = lambda x, y: f"{x.mean():.2f}" + ("" if m == "simple guess" else f" ({M.say(x - y, boot)})")
        print(f"| {m} | {say(a[:, 0], g[:, 0])} | {say(a[:, 1], g[:, 1])} | {say(b[:, 0], h[:, 0])} | {note} |", flush=True)
    result[kind] = {m: (err[m].mean(0)[:, 0].mean(), *M.interval((err[m] - err["simple guess"]).mean(0)[:, 0], boot)) for m in WAYS}
best = min(WAYS, key=lambda m: result["rest"][m][0])
ok = result["rest"][best][3] < 0 and result["day"][best][1] <= 0
print(f"\nRULE: lowest error at rest: '{best}'. {'TAKEN' if ok else 'NOT taken'}: at rest {result['rest'][best][1]:+.2f} ({result['rest'][best][2]:+.2f} to {result['rest'][best][3]:+.2f}), daily life {result['day'][best][1]:+.2f} mmHg against the simple guess")
print(f"DONE {time.time() - T0:.0f} s")
