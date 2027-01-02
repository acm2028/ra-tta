"""Experiment 2, AFTER THE ANSWERS, exploratory (not registered; rules in exp2/log.md, 1 January 2027, 14:50): the other learning methods in intensive care, on the 2,632 judged patients of main
question 1, with the same own readings at the same moments. The model itself does not run again: its stored estimates are read.

The methods are those of 45_comparison_again.py. Without a clock and without answers the start level is the average of the people who teach, and the best simple rule is the mean of the last three own
readings. Each method is taught twice: by the 399 development patients and the 50 volunteers together (more than the model got), and by the 50 volunteers alone (what the model got). All settings are
chosen on the people who teach. SBP, one value per person. Totals only."""
import glob
import hashlib
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2method as M  # noqa: E402

warnings.filterwarnings("ignore")
IN, T0, TEACH = os.environ.get("EXP2_IN", "/kaggle/input"), time.time(), 50
OUT = Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_boston_rivals"))
find = lambda pat: sorted(glob.glob(f"{IN}/**/{pat}", recursive=True))
say = lambda *a: print(f"[{time.time() - T0:5.0f} s]", *a, flush=True)
PULLED, MIXED, TUNED, TAUGHT, BOOST = ["own average pulled to the start level", "linear mixed model with the signal", "last layer fine-tuned on own readings", "whole network taught by the own readings", "boosting that knows the age of the reading"]
TRIES = [dict(learning_rate=a, max_iter=b, min_samples_leaf=c, max_leaf_nodes=d) for a, b, c, d in ((.05, 60, 40, 15), (.05, 120, 40, 15), (.05, 120, 100, 7), (.03, 120, 100, 7), (.1, 60, 100, 7), (.05, 250, 100, 7))]


def before(teach):
    own = np.flatnonzero(teach)
    return [own[own < i] for i in range(len(teach))]


def mixed(d, x, k):
    """Start level + scaled value of the network + average rest of the own readings, pulled to 0 as if k more readings had shown no rest."""
    out, r = level + x, d["s"] - level - x
    for i, o in enumerate(d["before"]):
        if len(o):
            out[i] += r[o].sum() / (len(o) + k)
    return out


def tuned(d, F, w, lam, k):
    """The last layer is learned again on the person's own readings (ridge around the general layer w), after the average rest."""
    ok = np.isfinite(F).all(1)
    Z = np.where(ok[:, None], F, 0.)
    base, out = Z @ w, np.full(len(F), level)
    rest = d["s"] - level - base
    for i, o in enumerate(d["before"]):
        out[i] += base[i]
        if len(o):
            out[i] += rest[o].sum() / (len(o) + k)
            q = o[ok[o]]
            if len(q) > 1 and ok[i]:
                C, c = Z[q] - Z[q].mean(0), rest[q]
                out[i] += (Z[i] - Z[q].mean(0)) @ C.T @ np.linalg.solve(C @ C.T + lam * np.eye(len(q)), c - c.mean())
    return out


def rows(d, v):
    """What boosting sees at every moment: the network's value now, the last three own readings and their ages, averages, number of readings, the network's value at the own readings, time since the
    start; and the best simple rule, whose error it learns."""
    y, t, out, base = d["s"], d["t"], [], np.full(len(d["t"]), np.nan)
    for i, o in enumerate(d["before"]):
        if not len(o):
            out.append([np.nan] * 16)
            continue
        base[i] = y[o[-3:]].mean()
        last, age = np.full(3, np.nan), np.full(3, np.nan)
        for k, j in enumerate(o[::-1][:3]):
            last[k], age[k] = y[j], t[i] - t[j]
        out.append([v[i], *last, *age, y[o].mean(), base[i], len(o), v[o[-1]], np.nanmean(v[o]) if np.isfinite(v[o]).any() else np.nan, v[i] - v[o[-1]], t[i], y[o].std(), base[i] - level])
    return np.array(out, float), base


def boost(x, z, w, setting):
    b = HistGradientBoostingRegressor(**setting, l2_regularization=1., random_state=0).fit(x, z, sample_weight=w)
    return b.predict


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    N = {}
    for f in find("exp2_boston_networks/networks.npz"):               # one file, or the shares of several notebooks
        for k, v in np.load(f).items():
            if k.startswith("network_") and k in N:
                N[k] = np.where(np.isnan(N[k]), v, N[k])
            else:
                assert k not in N or np.array_equal(N[k], v, equal_nan=True), k
                N[k] = v
    off = np.r_[0, np.cumsum(N["n"])]
    P = []
    for i, (a, b) in enumerate(zip(off[:-1], off[1:])):
        t, y = N["t"][a:b].astype(float) - float(N["t"][a]), N["y"][a:b].astype(float)
        teach, judge = M.schedule("Boston", t)
        P.append({"used": bool(N["used"][i]), "t": t, "y": y, "s": y[:, 0], "v": N["m"][a:b, 0].astype(float), "F": N["features"][a:b].reshape(b - a, -1).astype(float), "teach": teach, "judge": judge, "before": before(teach), "at": (a, b)})
    used, new = [d for d in P if d["used"]], [d for d in P if not d["used"]]
    Q = new[TEACH:]

    # the stored estimates of the registered run: the same people, readings and moments
    f = find("exp2_boston_judged/estimates.npz")[0]
    old, raw = np.load(f), np.concatenate([d["y"] for d in Q])
    people = []
    for g in find("exp2_boston/people_*.npz"):
        D = np.load(g)
        o = np.r_[0, np.cumsum(D["n"])]
        people += [(int(D["drawn"][i]), D["y"][a:b].astype(float)) for i, (a, b) in enumerate(zip(o[:-1], o[1:]))]
    people = [v for _, v in sorted(people, key=lambda v: v[0])][TEACH:]
    assert old["n"].tolist() == [len(d["t"]) for d in Q] and np.abs(np.concatenate(people) - raw).max() < 1e-6, "not the same people and readings"
    print(f"{len(used)} development patients, {TEACH} volunteers, {len(Q)} judged patients of main question 1\nstored estimates of the model: {hashlib.sha256(Path(f).read_bytes()).hexdigest()}\nfingerprint of the teaching and judging readings: {M.fingerprint([(d['teach'], d['judge']) for d in Q])}", flush=True)
    model = np.split(old["estimate"][:, 0], np.cumsum(old["n"])[:-1])
    size = lambda e, d: np.abs(e - d["s"])[d["judge"]].mean()
    kept = np.array([size(M.simple(d["s"], d["teach"], np.zeros(len(d["t"])))[0], d) for d in Q])
    main, boot = np.array([size(e, d) for e, d in zip(model, Q)]), M.redraws(np.random.default_rng(20261230), len(Q))
    say(f"the model again from its stored estimates: {main.mean():.2f} mmHg, {np.mean(main - kept > 2):.1%} of the people more than 2 mmHg worse than with the last reading kept")

    keep = {"model": main, "kept": kept}
    for title, T, name in ((f"Other versions on the schedule, taught by the {len(used)} development patients and the {TEACH} volunteers", used + new[:TEACH], "449"), (f"The same, taught by the {TEACH} volunteers alone", new[:TEACH], "50")):
        T = [d for d in T if d["judge"].any()]
        level, mean = np.mean([d["s"].mean() for d in T]), np.mean([np.nanmean(d["v"]) for d in T if np.isfinite(d["v"]).any()])
        a = [(d["s"][k] - d["s"][k].mean(), d["v"][k] - d["v"][k].mean()) for d in T for k in [np.isfinite(d["v"])] if k.sum() > 1]
        slope = sum((u * v).mean() for u, v in a) / sum((v ** 2).mean() for _, v in a)
        x = lambda d, c: np.nan_to_num(d["v"] - mean) * slope * c
        res, note = {}, {}

        def rival(name_, grid, make):
            e = {g: np.mean([size(make(d, *g), d) for d in T]) for g in grid}
            g = min(e, key=e.get)
            res[name_], note[name_] = np.array([size(make(d, *g), d) for d in Q]), (g, e[g])

        rival(PULLED, [(k,) for k in (.25, .5, 1, 2, 4)], lambda d, k: mixed(d, x(d, 0.), k))
        rival(MIXED, [(c, k) for c in (.5, .75, 1., 1.25) for k in (.25, .5, 1, 2, 4)], lambda d, c, k: mixed(d, x(d, c), k))
        middle = np.mean([np.nanmean(d["F"], 0) for d in T if np.isfinite(d["F"]).any()], 0)
        scale = np.sqrt(np.nanmean(np.concatenate([(d["F"] - middle) ** 2 for d in T]), 0))
        w = N["W"][:, :, 0].reshape(-1) * scale * slope / len(N["W"])
        rival(TUNED, [(lam, k) for lam in (100., 300., 1000., 3000., 1e5) for k in (.5, 1, 2)], lambda d, lam, k: tuned(d, (d["F"] - middle) / scale, w, lam, k))
        net = np.split(N[f"network_{name}"][:, 0].astype(float), np.cumsum([len(d["t"]) for d in Q])[:-1])
        res[TAUGHT], note[TAUGHT] = np.array([size(e, d) for e, d in zip(net, Q)]), (tuple(float(v) for v in N[f"chosen_{name}"]), np.nan)

        A = [(*rows(d, d["v"]), d["judge"], d["s"]) for d in T]
        X_, z, wt = np.concatenate([v[0][v[2]] for v in A]), np.concatenate([(v[3] - v[1])[v[2]] for v in A]), np.concatenate([np.full(v[2].sum(), 1 / v[2].sum()) for v in A])
        part, best = np.concatenate([np.full(v[2].sum(), c) for c, v in enumerate(A)]) % 3, None
        for s in TRIES:
            e = np.zeros(len(z))
            for q in range(3):
                e[part == q] = boost(X_[part != q], z[part != q], wt[part != q], s)(X_[part == q])
            e = (np.abs(e - z) * wt).sum() / wt.sum()
            if best is None or e < best[0]:
                best = (e, s)
        B, e = boost(X_, z, wt, best[1]), []
        for d in Q:
            r, base = rows(d, d["v"])
            p = np.full(len(base), np.nan)
            p[1:] = base[1:] + B(r[1:])
            e.append(size(p, d))
        res[BOOST], note[BOOST] = np.array(e), (tuple(best[1].values()), best[0])
        say(f"{title}: average {level:.1f} mmHg, slope {slope:.2f}; chosen on the people who teach: " + "; ".join(f"{k}: {v[0]}" + (f", error there {v[1]:.2f}" if np.isfinite(v[1]) else "") for k, v in note.items()))
        print(f"\n{title}: mean error in mmHg, one value per person; in brackets: minus the method (95% interval)")
        print("| version | SBP | DBP | people more than 2 mmHg worse than with the last reading kept (SBP) | minus the method |\n|---|---|---|---|---|")
        print(f"| the method | {main.mean():.2f} | - | {np.mean(main - kept > 2):.1%} | |")
        for k, v in res.items():
            print(f"| {k} | {v.mean():.2f} ({M.say(v - main, boot)}) | - | {np.mean(v - kept > 2):.1%} | {M.say(100. * ((v - kept > 2).astype(float) - (main - kept > 2)), boot, ' points')} |")
            keep[f"{k}, {name}"] = v
        low = min(res, key=lambda k: M.interval(res[k] - main, boot)[1])
        g = M.interval(res[low] - main, boot)
        print(f"nearest: {low} {g[0]:+.2f} ({g[1]:+.2f} to {g[2]:+.2f}). " + ("Every other method has a higher error, all intervals above 0" if g[1] > 0 else "NOT every other method has a higher error with an interval above 0") + "\n", flush=True)
    np.savez_compressed(OUT / "errors.npz", **{k.replace(" ", "_"): v.astype(np.float32) for k, v in keep.items()})
    say("DONE")
