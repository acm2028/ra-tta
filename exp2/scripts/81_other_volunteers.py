"""Experiment 2, AFTER THE ANSWERS, exploratory (not registered; rules in exp2/log.md, 1 January 2027, 15:30): do the three answers depend on WHICH 50 volunteers taught the place?

Twenty other random groups of 50 take the place of the registered volunteers, one after the other. Question 1: drawn from the 2,632 judged patients, and the registered volunteers are judged in their
place. Question 3: the same with the 617 judged people. Question 2: 50 of the 197 development people with a stream; the start level comes from all 197, as before, and the same 342 locked people are
judged. Networks, method and code stay the same. The first row of each table must give the registered numbers again. SBP only. Totals only."""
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
IN, T0, DRAWS, TEACH = os.environ.get("EXP2_IN", "/kaggle/input"), time.time(), int(os.environ.get("EXP2_DRAWS", 20)), int(os.environ.get("EXP2_TEACH", 50))
say = lambda *a: print(f"[{time.time() - T0:5.0f} s]", *a, flush=True)
find = lambda pat: sorted(glob.glob(f"{IN}/**/{pat}", recursive=True))
one = lambda pat: find(pat)[0]
X.torch.set_num_threads(1)
others = lambda draw, n, first: np.random.default_rng(20270100 + draw).permutation(np.arange(first, n))[:TEACH]


def signal(people, windows, P, root):
    """Values of the three final networks for every reading: (runs, readings, 2), and where each person begins."""
    D = N.Data(P, people, windows, "cpu", N.nets("cpu", root))
    each = np.full((3, D.base[-1], 2), np.nan)
    for s, p in enumerate(X.torch.load(one("exp2_change_final/final_networks.pt"), map_location="cpu", weights_only=False)):
        r, v = N.unpack(p, D, s, "cpu").tell(range(len(P)))
        each[s, r] = v
    return lambda v: [v[a:b] for a, b in zip(D.base[:-1], D.base[1:])], each


def follow(F, d, v, teach):
    """SBP at every moment: the method and the four simple rules."""
    s, m = (F.start(d)[:, 0], v[:, 0] - F.own(d)[:, 0]) if F.level else (np.zeros(len(d["t"])), v[:, 0])
    clock = F.start.time(d)[:, 0] if F.level else np.zeros(len(d["t"]))
    return F.models[0].run(d["t"] - d["t"][0], np.where(teach, d["y"][:, 0], 0.) - s, m, teach)[0] + s, M.simple(d["y"][:, 0], teach, clock)


def with_readings(job):
    """Questions 1 and 2 for one group of volunteers."""
    place, draw = job
    if place == "Boston":
        who = np.arange(TEACH) if draw == 0 else others(draw, len(B), TEACH)
        F = Z.Frozen(Z.settle("Boston", [B[i] for i in who], [BV[i] for i in who], np.arange(TEACH), level=False))
        Q = [(B[i], BV[i]) for i in np.setdiff1d(np.arange(len(B)), who)]
        plan = [M.schedule(place, d["t"]) for d, _ in Q]
    else:
        who = W_TEACH if draw == 0 else others(draw, len(DEV), 0)
        F = Z.Frozen(Z.settle("Aurora-BP", DEV, DEVV, who))
        Q = list(zip(W, WV))
        plan = [M.schedule(place, d["t"], d["clock"], d["home"]) for d, _ in Q]
    err, diff, best = [], [], M.RULES.index(Z.BEST[place])
    for (d, v), (teach, judge) in zip(Q, plan):
        est, s = follow(F, d, v, teach)
        y = d["y"][:, 0]
        err.append([np.abs(est - y)[judge].mean(), np.abs(s[best] - y)[judge].mean(), np.abs(s[0] - y)[judge].mean()])
        diff.append((np.abs(est - y) - np.abs(s[0] - y))[judge])
    e, boot = np.array(err), M.redraws(np.random.default_rng(20261230), len(err))
    a, b = (M.interval(e[:, 0] - e[:, k], boot, 98.333) for k in (1, 2))
    worse, chance = M.harm(np.concatenate(diff), np.repeat(np.arange(len(diff)), [len(x) for x in diff]), np.random.default_rng(20261230), rounds=50)
    return draw, len(e), e[:, 0].mean(), a, b, worse, chance, a[2] < 0 and b[0] <= -.5 and b[2] < 0 and worse - chance <= .05


def without_reading(draw):
    """Question 3 for one group of volunteers: the average of the three training runs, then each run alone."""
    who = np.arange(TEACH) if draw == 0 else others(draw, len(V), TEACH)
    F = Z.Frozen(Z.settle("two visits", [V[i] for i in who], [VV[i] for i in who], np.arange(TEACH)))
    rest, out = np.setdiff1d(np.arange(len(V)), who), []
    for v in (VV, *VE):
        e = np.array([(lambda est, d: (abs((est - d["y"][:, 0]).mean()), abs((F.guess(d)[:, 0] - d["y"][:, 0]).mean())))(follow(F, V[i], v[i], np.zeros(len(V[i]["t"]), bool))[0], V[i]) for i in rest])
        out.append((e[:, 0].mean(), e[:, 1].mean(), *M.interval(e[:, 0] - e[:, 1], M.redraws(np.random.default_rng(20261230), len(e)), 98.333)))
    return draw, len(rest), out


def spread(name, v, unit=" mmHg", form="{:+.2f}"):
    f = lambda x: form.format(x)
    print(f"    {name}: registered {f(v[0])}; other draws {f(np.min(v[1:]))} to {f(np.max(v[1:]))}, middle {f(np.median(v[1:]))}{unit}")


if __name__ == "__main__":
    # intensive care
    B = []
    for f in find("exp2_boston/people_*.npz"):
        D = np.load(f)
        off = np.r_[0, np.cumsum(D["n"])]
        B += [{"place": int(D["drawn"][i]), "t": D["t"][a:b].astype(float) - float(D["t"][a]), "y": D["y"][a:b].astype(float), "v": D["m"][a:b].astype(float).mean(1)} for i, (a, b) in enumerate(zip(off[:-1], off[1:]))]
    B.sort(key=lambda d: d["place"])
    BV = [d["v"] for d in B]
    # the worn sensor: development people with values of networks that have not seen them, locked people, people of the two visits
    DEV, pid = M.worn(one("exp2_worn/dev.npz")), np.load(one("exp2_worn/dev.npz"))["pid"].astype(str)
    split, A, off = json.loads(Path(one("exp2_worn/split.json")).read_text()), np.load(one("exp2_change_final/final.npz"))["A"], np.r_[0, np.cumsum([len(d["t"]) for d in DEV])]
    DEVV = [A[a:b] for a, b in zip(off[:-1], off[1:])]
    at = {pid[d["id"]]: i for i, d in enumerate(DEV)}
    W_TEACH = np.array([at[p] for p in split["teach"] if p in at])
    root, f = os.environ.get("EXP2_MODELS", IN), [one("exp2_24_hours/people.npz"), one("exp2_24_hours/windows.npz")]
    W = M.worn(f[0])
    cut, each = signal(*f, W, root)
    WV, use = cut(each.mean(0)), [i for i, d in enumerate(W) if d["home"].sum() >= 8]
    W, WV = [W[i] for i in use], [WV[i] for i in use]
    f = [one("exp2_two_visits/people.npz"), one("exp2_two_visits/windows.npz")]
    D = dict(np.load(f[0]))
    V = R.visits(D, D["answers"])
    cut, each = signal(*f, V, root)
    VV, VE = cut(each.mean(0)), [cut(each[s]) for s in range(3)]
    say(f"{len(B)} patients in intensive care; worn sensor: {len(DEV)} development people with a stream, {len(W)} judged in daily life, {len(V)} with two visits; {DRAWS} other draws of {TEACH} volunteers for every question")

    with get_context("fork").Pool(int(os.environ.get("EXP2_CORES", os.cpu_count()))) as pool:
        three = sorted(pool.map(without_reading, range(DRAWS + 1), chunksize=1))
        say("question 3 done")
        two = sorted(pool.map(with_readings, [("Aurora-BP", k) for k in range(DRAWS + 1)], chunksize=1), key=lambda v: v[0])
        say("question 2 done")
        first = sorted(pool.map(with_readings, [("Boston", k) for k in range(DRAWS + 1)], chunksize=1), key=lambda v: v[0])
        say("question 1 done")
    for name, rows, best in (("QUESTION 1, intensive care", first, Z.BEST["Boston"]), ("QUESTION 2, worn sensor", two, Z.BEST["Aurora-BP"])):
        print(f"\n{name}, {rows[0][1]} people judged. SBP, one value per person\n| volunteers | the method | minus '{best}' (98.333% interval) | minus the last reading kept | more than 2 mmHg worse than with the last reading kept | by chance | all three rules |\n|---|---|---|---|---|---|---|")
        for k, _, m, a, b, worse, chance, yes in rows:
            print(f"| {'registered' if k == 0 else f'draw {k}'} | {m:.2f} | {a[0]:+.2f} ({a[1]:+.2f} to {a[2]:+.2f}) | {b[0]:+.2f} ({b[1]:+.2f} to {b[2]:+.2f}) | {worse:.1%} | {chance:.1%} | {'yes' if yes else 'NO'} |")
        spread("error", [r[2] for r in rows], form="{:.2f}")
        spread("gain over the best simple rule", [-r[3][0] for r in rows])
        spread("gain over the last reading kept", [-r[4][0] for r in rows])
        spread("people more than 2 mmHg worse", [100 * r[5] for r in rows], "%", "{:.1f}")
        print(f"    all three rules hold in {sum(r[7] for r in rows[1:])} of {DRAWS} other draws", flush=True)
    print(f"\nQUESTION 3, worn sensor without an own reading, {three[0][1]} people judged. Error of the person's average SBP\n| volunteers | the method | simple guess | difference (98.333% interval) | run 1 alone | run 2 alone | run 3 alone |\n|---|---|---|---|---|---|---|")
    for k, _, o in three:
        print(f"| {'registered' if k == 0 else f'draw {k}'} | {o[0][0]:.2f} | {o[0][1]:.2f} | {o[0][2]:+.2f} ({o[0][3]:+.2f} to {o[0][4]:+.2f}) | " + " | ".join(f"{v[0]:.2f} ({v[2]:+.2f})" for v in o[1:]) + " |")
    spread("error", [o[0][0] for *_, o in three], form="{:.2f}")
    spread("simple guess", [o[0][1] for *_, o in three], form="{:.2f}")
    spread("gain over the simple guess", [-o[0][2] for *_, o in three])
    for s in (1, 2, 3):
        spread(f"gain with training run {s} alone", [-o[s][2] for *_, o in three])
    print(f"    the rule holds in {sum(o[0][4] < 0 for k, _, o in three if k)} of {DRAWS} other draws; the gain is above 0 in {sum(o[0][2] < 0 for k, _, o in three if k)}, and at least 0.5 mmHg in {sum(o[0][2] <= -.5 for k, _, o in three if k)}")
    say("DONE")
