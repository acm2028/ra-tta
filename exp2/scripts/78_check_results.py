"""Experiment 2, AFTER THE ANSWERS: the locked results calculated a second time, by code that shares nothing with the scripts of the locked runs. Written from the formulas of the paper.

A. THE MODEL. Every stored estimate and range of the schedule is calculated again from the frozen numbers with the covariances (2), the experts and the weights (3) of the paper: for each moment one
   system of equations with exactly the values that are known then. For the worn sensor the network's values are also made again from the pulse windows.
B. THE ANSWERS. Who teaches, who judges, errors, simple rules, intervals, people who get worse.
C. CHANCE. How many people would get more than 2 mmHg worse by chance alone? Registered: the two errors of every single reading change places at random. Neighbouring readings are judged by the same own
   reading, so their errors go together. Therefore also: whole blocks between two own readings change places, and all errors of a person change places at once.
D. The same against the best simple rule, and the share of people who gain.

Nothing is estimated anew for the paper: C and D are additions after the answers (exploratory), A and B must give the printed numbers. Totals only."""
import glob
import json
import os
import time
import warnings
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings("ignore")
IN, T0 = os.environ.get("EXP2_IN", "/kaggle/input"), time.time()
find = lambda pat: sorted(glob.glob(f"{IN}/**/{pat}", recursive=True))
say = lambda *a: print(f"[{time.time() - T0:5.0f} s]", *a, flush=True)
NAMES = ["mu_b", "mu_m", "sA", "s1", "t1", "s2", "t2", "gA", "gD", "sO", "sE", "tE", "sW", "sR"]                      # order of the 14 numbers in the file; spreads and times are stored as logarithms


# ------------------------------------------------------------------ A. the personal model, from the text of the paper
def numbers(v):
    p = dict(zip(NAMES, map(float, v)))
    return {k: x if k in ("mu_b", "mu_m", "gA", "gD") else float(np.exp(x)) for k, x in p.items()}


def experts(p):
    """108 variants: six levels of restlessness, three speeds, three levels of trust in the network, two levels of cuff noise; in the order of the file of weights."""
    out = []
    for noise in (.25, 1.):
        for trust in (0., .5, 1.):
            for speed in (1 / 3, 1., 3.):
                for restless in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1., 2.):
                    out.append((p["s1"] ** 2 * restless, p["t1"] * speed, p["s2"] ** 2 * restless, p["t2"] * speed, p["gA"] * trust, p["gD"] * trust, p["sR"] ** 2 * noise))
    return np.array(out).T[..., None, None]


def person(a):
    """All moments of one person: estimate and half width. t minutes; y own pressure (only teaching readings are looked at); m value of the network, NaN without a pulse; all freed from the start level."""
    t, y, m, teach, th, weight, mu, b = a
    p = numbers(th)
    v1, t1, v2, t2, gA, gD, vR = experts(p)
    K, A, rest = v1.shape[0], p["sA"] ** 2, lambda x: p["sE"] ** 2 * np.exp(-x / p["tE"])
    d = lambda x: v1 * np.exp(-x / t1) + v2 * np.exp(-x / t2)
    keep = [(r, q) for q in (.25, 1.) for r in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1., 2.)]
    grow = lambda x, r: 2 * r * (p["s1"] ** 2 * (1 - np.exp(-x / p["t1"])) + p["s2"] ** 2 * (1 - np.exp(-x / p["t2"])))
    first = A + p["s1"] ** 2 + p["s2"] ** 2 + p["sR"] ** 2
    lw, est, half, own = np.log(np.maximum(weight, 1e-300)), np.zeros(len(t)), np.zeros(len(t)), []
    for i in range(len(t)):
        see = [k for k in range(i + 1) if np.isfinite(m[k])]
        tm, to = t[see], t[own]
        n, z = len(see), np.r_[m[see] - mu[1], y[own] - mu[0]]
        C = np.zeros((K, n + len(own), n + len(own)))
        D = np.abs(tm[:, None] - tm[None])
        C[:, :n, :n] = gA ** 2 * A + gD ** 2 * d(D) + p["sO"] ** 2 + rest(D) + p["sW"] ** 2 * np.eye(n)
        D = np.abs(tm[:, None] - to[None])
        C[:, :n, n:] = gA * A + gD * d(D)
        C[:, n:, :n] = np.swapaxes(C[:, :n, n:], 1, 2)
        D = np.abs(to[:, None] - to[None])
        C[:, n:, n:] = A + d(D) + vR * np.eye(len(own))
        now = t[i]
        k = np.concatenate([(gA * A + gD * d(np.abs(tm - now)[None]))[:, 0], (A + d(np.abs(to - now)[None]))[:, 0]], 1)
        if k.shape[1]:
            q = np.linalg.solve(C, np.stack([np.broadcast_to(z, k.shape), k], 2))
            f, s = mu[0] + (k * q[..., 0]).sum(1), A + v1[:, 0, 0] + v2[:, 0, 0] - (k * q[..., 1]).sum(1)
        else:
            f, s = np.full(K, mu[0]), A + v1[:, 0, 0] + v2[:, 0, 0]
        noise = vR[:, 0, 0]
        if own:
            f = np.r_[f, np.full(12, y[own[-1]])]
            s = np.r_[s, [grow(now - t[own[-1]], r) + q * p["sR"] ** 2 for r, q in keep]]
            w = np.exp(lw - lw.max())
        else:                                                         # nothing to keep yet
            f, s = np.r_[f, np.full(12, mu[0])], np.r_[s, np.full(12, first - p["sR"] ** 2)]
            w = np.r_[weight[:K], np.zeros(12)]
        w = w / w.sum()
        noise = np.r_[noise, [q * p["sR"] ** 2 for _, q in keep]]
        est[i] = (w * f).sum()
        raw = 1.645 * np.sqrt((w * (s + noise + f ** 2)).sum() - est[i] ** 2)
        c = [0, 1, 2, 3, 3][len(own)] if len(own) < 5 else 4
        half[i] = raw * max(1., np.exp(b[c] + (b[5] * np.log1p((now - t[own[-1]]) / 60) if own else 0.)))
        if teach[i]:                                                  # the reading is opened: every expert is judged by its forecast
            spread = s + noise
            if not own:
                spread[K:] = first
            u2 = (y[i] - f) ** 2 / spread
            lw = lw - .5 * np.minimum(u2, 16.) - .5 * np.log(spread)
            own.append(i)
    return est, half


# ------------------------------------------------------------------ B. schedule, rules, errors
def plan(t, gap, life=None, clock=None, most=None, hours=None):
    use = np.ones(len(t), bool)
    if hours:
        use &= t <= 60 * hours
    if most:
        use &= np.arange(len(t)) < most
    life = np.ones(len(t), bool) if life is None else life
    own = [0]
    for i in range(1, len(t)):
        if use[i] and life[i] and t[i] - t[own[-1]] > gap - 1e-4 and (clock is None or 8 <= clock[i] <= 22):
            own.append(i)
    return np.isin(np.arange(len(t)), own), use & life & (np.arange(len(t)) > 0)


def rules(y, teach, clock=None):
    """last | mean of the last three | own average | own average and time of day, at every moment after the first own reading."""
    out = np.full((4, len(y)), np.nan)
    for i in range(1, len(y)):
        o = np.flatnonzero(teach[:i])
        if len(o):
            c = np.zeros(len(y)) if clock is None else clock
            out[:, i] = y[o[-1]], y[o[-3:]].mean(), y[o].mean(), (y[o] - c[o]).mean() + c[i]
    return out


def mean_ci(d, level, seed=7, n=20000):
    d, r = np.asarray(d, float), np.random.default_rng(seed)
    m = np.concatenate([d[r.integers(0, len(d), (1000, len(d)))].mean(1) for _ in range(n // 1000)])
    return d.mean(), *np.percentile(m, [(100 - level) / 2, (100 + level) / 2])


def wilson(k, n, z=1.96):
    p, c = k / n, 1 + z * z / n
    h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n)
    return f"{100 * k / n:.1f}% ({100 * (p + z * z / 2 / n - h) / c:.1f} to {100 * (p + z * z / 2 / n + h) / c:.1f})"


def chance(D, blocks, limit=2., times=1000, seed=11):
    """D: one array of differences (method minus other) per person. Share of people above the limit, and what chance gives when readings, blocks or whole people change places."""
    r, n = np.random.default_rng(seed), np.array([len(d) for d in D])
    who, d = np.repeat(np.arange(len(D)), n), np.concatenate(D)
    first = np.r_[0, np.cumsum([b.max() + 1 for b in blocks])]
    block = np.concatenate([b + f for b, f in zip(blocks, first)])
    above = lambda x: (np.bincount(who, x) / n > limit).mean()
    mean = np.array([v.mean() for v in D])
    return {"above": (mean > limit).sum(), "below": (mean < -limit).mean(), "better": (mean < 0).mean(), "readings": np.mean([above(d * r.choice([-1., 1.], len(d))) for _ in range(times)]),
            "blocks": np.mean([above(d * r.choice([-1., 1.], first[-1])[block]) for _ in range(times)]), "people": .5 * ((mean > limit).mean() + (mean < -limit).mean())}


def together(D):
    """Do neighbouring differences go together? Average correlation of a difference with the next one inside people who have at least ten."""
    return np.nanmean([np.corrcoef(d[:-1], d[1:])[0, 1] for d in D if len(d) >= 10 and d.std() > 0])


def report(title, Y, E, S, plans, best, printed):
    """Y, E: readings and stored estimates (SBP), one array per person; S: the four rules."""
    err = np.array([np.abs(e - y)[j].mean() for y, e, (_, j) in zip(Y, E, plans)])
    rule = np.array([[np.abs(s - y)[j].mean() for s in r] for y, r, (_, j) in zip(Y, S, plans)])
    own = [np.cumsum(t) - t for t, _ in plans]                        # how many own readings came before each moment: one block for each number
    bl = [np.unique(o[j], return_inverse=True)[1] for o, (_, j) in zip(own, plans)]
    print(f"\n{title}: {len(Y)} people, {sum(j.sum() for _, j in plans)} judged readings, {np.mean([t.sum() for t, _ in plans]):.1f} own readings per person")
    names, found = ["last reading kept", "mean of the last three", "own average", "own average and time of day"], [err.mean()]
    for k in (best, 0):
        a, b = mean_ci(err - rule[:, k], 98.333), (err - rule[:, k])
        se = b.std(ddof=1) / np.sqrt(len(b))
        found += [rule[:, k].mean(), *a]
        print(f"  against '{names[k]}': {err.mean():.2f} against {rule[:, k].mean():.2f}; 98.333% interval {a[0]:+.2f} ({a[1]:+.2f} to {a[2]:+.2f}), by the formula of the normal curve ({a[0] - 2.394 * se:+.2f} to {a[0] + 2.394 * se:+.2f}); median gain {-np.median(b):.2f}; lower error in {np.mean(b < 0):.0%} of the people")
    for k in (0, best):
        D = [(np.abs(e - y) - np.abs(r[k] - y))[j] for y, e, r, (_, j) in zip(Y, E, S, plans)]
        for limit in ((1., 2., 3., 5.) if k == 0 else (2.,)):
            c = chance(D, bl, limit)
            if k == 0 and limit == 2:
                found.append(100 * c["above"] / len(D))
            print(f"  more than {limit:g} mmHg worse than with the {names[k]}: {wilson(c['above'], len(D))}; by chance alone, if single readings change places {c['readings']:.1%}, blocks between two own readings {c['blocks']:.1%}, whole people {c['people']:.1%}"
                  + (f"; more than {limit:g} mmHg better {c['below']:.1%}; any gain {c['better']:.1%}" if limit == 2 else ""))
        print(f"    neighbouring differences inside a person: correlation {together(D):.2f}")
    far = max(abs(round(a, 2) - b) if i < len(printed) - 1 else abs(round(a, 1) - b) for i, (a, b) in enumerate(zip(found, printed)))
    print(f"  the printed numbers of the locked run: {'ALL FOUND AGAIN' if far < .0151 else 'NOT found again'} (largest difference {far:.2f}; the bootstrap draws are others)")


# ------------------------------------------------------------------ the groups
def hospital(data, judged, name):
    P = []
    for f in find(data):
        D = np.load(f)
        off = np.r_[0, np.cumsum(D["n"])]
        P += [(int(D["drawn"][i]), D["t"][a:b].astype(float) - float(D["t"][a]), D["y"][a:b].astype(float), D["m"][a:b].astype(float).mean(1)) for i, (a, b) in enumerate(zip(off[:-1], off[1:]))]
    P = [v[1:] for v in sorted(P, key=lambda v: v[0])][50:]
    old, F = np.load(find(f"{judged}/estimates.npz")[0]), np.load(find(f"{judged}/frozen_{name}.npz")[0])
    cut = lambda v: np.split(v, np.cumsum(old["n"])[:-1])
    assert old["n"].tolist() == [len(t) for t, *_ in P]
    return P, cut(old["estimate"]), cut(old["half"]), F


def again(title, jobs, est, half, pool, most=None):
    """A: compares the second calculation with the stored estimates, for all people or a random sample."""
    who = np.arange(len(jobs)) if most is None or len(jobs) <= most else np.sort(np.random.default_rng(3).permutation(len(jobs))[:most])
    a, b = 0., 0.
    for i, (e, h) in zip(who, pool.imap(person, [jobs[i] for i in who], chunksize=4)):
        a, b = max(a, np.abs(e - est[i]).max()), max(b, np.abs(h - half[i]).max())
    say(f"{title}: {len(who)} of {len(jobs)} people, {sum(len(jobs[i][0]) for i in who)} moments calculated again from the formulas of the paper; largest difference from the stored estimate {a:.1e} mmHg, from the half width {b:.1e} mmHg: {'THE SAME' if max(a, b) < .01 else 'NOT THE SAME'}")


def formula(F, name, answers, clock, home):
    """The linear formula of the five answers, the time of day (two harmonics) and the study visit."""
    g = lambda k: F[f"{name}_{k}"] if f"{name}_{k}" in F else F[k]
    a = 2 * np.pi * clock / 24
    time_ = np.c_[np.cos(a), np.sin(a), np.cos(2 * a), np.sin(2 * a), 1. - home] @ g("beta")
    return g("mean") + np.nan_to_num((answers - g("at")) / g("sd")) @ g("gamma") + time_, time_


if __name__ == "__main__":
    small = int(os.environ.get("EXP2_SMALL", 0)) or None
    pool = get_context("fork").Pool(os.cpu_count())
    for title, data, folder, name, gap, kw, printed in (
            ("QUESTION 1, intensive care", "exp2_boston/people_*.npz", "exp2_boston_judged", "boston", 60, {"most": 40, "hours": 16}, [10.20, 11.19, -.99, -1.08, -.90, 11.62, -1.42, -1.51, -1.33, 1.7]),
            ("SURGERY (supporting)", "exp2_seoul/people_*.npz", "exp2_seoul_judged", "seoul", 15, {}, [12.24, 18.12, -5.88, -6.14, -5.64, 16.69, -4.45, -4.66, -4.24, 2.4])):
        P, est, half, F = hospital(data, folder, name)
        plans = [plan(t, gap, **kw) for t, *_ in P]
        for j, bp in ((0, "SBP"), (1, "DBP")):
            again(f"{title}, {bp}", [(t, np.where(p[0], y[:, j], np.nan), m[:, j], p[0], F[f"numbers_{j}"], F[f"shares_{j}"], F[f"averages_{j}"], F[f"range_{j}"]) for (t, y, m), p in zip(P, plans)],
                  [e[:, j] for e in est], [h[:, j] for h in half], pool, small or (None if name == "boston" else 250))
        Y = [y[:, 0] for _, y, _ in P]
        report(title, Y, [e[:, 0] for e in est], [rules(y, p[0]) for y, p in zip(Y, plans)], plans, 1, printed)

    # the worn sensor, 24 hours
    import torch
    import sys
    sys.path.insert(0, str(Path(find("exp2_code/exp2lib.py")[0]).parent))
    import exp2lib as X                                                # only the layers of the network of experiment 1
    D, W, old, F = (dict(np.load(find(f)[0])) for f in ("exp2_24_hours/people.npz", "exp2_24_hours/windows.npz", "exp2_24_hours/estimates.npz", "exp2_frozen/frozen_worn.npz"))
    packs, e0 = torch.load(find("exp2_change_final/final_networks.pt")[0], map_location="cpu", weights_only=False), X.load(0, IN)[0]
    torch.set_num_threads(os.cpu_count())
    Z = np.zeros((3, len(D["t"]), 2))
    x, who, n = torch.tensor(np.stack([np.zeros_like(W["x"]), W["x"]], 1).astype(np.float32)), W["reading"], np.bincount(W["reading"], minlength=len(D["t"]))
    home_all = D["phase"] == "ambulatory"
    for s, p in enumerate(packs):
        e0.load_state_dict({k: v for k, v in p["state"].items() if k != "w"}, strict=False)
        e0.eval()
        with torch.no_grad():
            z = torch.cat([e0(v) for v in x.split(1024)]).numpy().astype(float)
        mean = np.stack([np.bincount(who, z[:, c], minlength=len(n)) for c in range(z.shape[1])], 1) / np.where(n > 0, n, np.nan)[:, None]
        mean = np.c_[mean, D["rate"] / 10]
        free = mean - np.stack([formula(p["guess"], "", D["answers"][i, :5], np.array([c]), np.array([float(h)]))[0][0] for i, c, h in zip(D["person"], D["clock"], home_all)])
        Z[s] = free @ p["state"]["w"].numpy().astype(float) * np.asarray(p["size"])
    value = Z.mean(0)
    at = {v: i for i, v in enumerate(["Sitting arm lap", "Sitting arm up", "Sitting arm down"])}
    people, jobs, off = np.unique(old["person"]), ([], []), 0
    Y, E, S, plans, stored = [], [], [], [], ([], [])
    for i in range(len(D["pid"])):
        k = np.flatnonzero(D["person"] == i)
        life = k[home_all[k]]
        if len(life) < 8:
            continue
        begin = [v for v in k if D["phase"][v] == "initial" and D["name"][v] in at]
        k = np.r_[min(begin, key=lambda v: (at[D["name"][v]], D["t"][v])), life] if begin else life
        k = k[np.argsort(D["t"][k], kind="stable")].astype(int)
        t, y, clock, home = D["t"][k] - D["t"][k[0]], D["y"][k].astype(float), D["clock"][k], home_all[k].astype(float)
        level, time_ = formula(F, "start", D["answers"][i, :5], clock, home)
        m, p = value[k] - formula(F, "own", D["answers"][i, :5], clock, home)[0], plan(t, 240, home > 0, clock)
        for j in (0, 1):
            jobs[j].append((t, np.where(p[0], y[:, j] - level[:, j], np.nan), m[:, j], p[0], F[f"numbers_{j}"], F[f"shares_{j}"], F[f"averages_{j}"], F[f"range_{j}"]))
            stored[j].append((old["schedule, estimate"][off:off + len(k), j] - level[:, j], old["schedule, half width"][off:off + len(k), j]))
        Y.append(y[:, 0]); E.append(old["schedule, estimate"][off:off + len(k), 0]); S.append(rules(y[:, 0], p[0], time_[:, 0])); plans.append(p)
        off += len(k)
    assert off == len(old["person"]) and len(Y) == len(people)
    for j, bp in ((0, "SBP"), (1, "DBP")):
        again(f"QUESTION 2, worn sensor, {bp} (the network's values are made again from the windows)", jobs[j], [v[0] for v in stored[j]], [v[1] for v in stored[j]], pool, small)
    report("QUESTION 2, worn sensor", Y, E, S, plans, 3, [10.31, 11.13, -.82, -1.08, -.56, 13.43, -3.12, -3.61, -2.66, 4.4])

    # the readings of the locked people, read again from the table of the dataset
    T = find("measurements_oscillometric.tsv")
    if T:
        names = json.loads(Path(find("exp2_worn/split.json")[0]).read_text())["locked"]
        A = pd.read_csv(T[0], sep="\t", usecols=["pid", "phase", "measurement", "date_time", "sbp", "dbp"], dtype=str)
        A = A[A.pid.isin(names) & A.date_time.notna() & (A.date_time != "")]
        A["s"], A["d"] = pd.to_numeric(A.sbp, errors="coerce"), pd.to_numeric(A.dbp, errors="coerce")
        A = A[A.s.between(60, 220) & A.d.between(30, 130) & (A.s - A.d >= 10)]
        mine = pd.DataFrame({"pid": D["pid"].astype(str)[D["person"]], "phase": D["phase"].astype(str), "s": D["y"][:, 0].astype(float), "d": D["y"][:, 1].astype(float)})
        order = lambda q: q.sort_values(["pid", "phase", "s", "d"])[["s", "d"]].values
        print(f"\nThe table of the dataset read again with other code: {len(A)} valid readings of the locked people, {len(mine)} in the locked run; largest difference {np.abs(order(A) - order(mine)).max() if len(A) == len(mine) else np.inf:.2f} mmHg")

    # question 3
    D, F, old = (dict(np.load(find(f)[0])) for f in ("exp2_two_visits/people.npz", "exp2_two_visits/frozen_two_visits.npz", "exp2_two_visits/estimates.npz"))
    rest = ~np.char.startswith(D["name"].astype(str), "Exercise")
    size, off, far = [], 0, 0.
    for i in range(50, len(D["pid"])):
        k = np.flatnonzero((D["person"] == i) & rest)
        k = k[np.argsort(D["t"][k], kind="stable")]
        y, e = D["y"][k].astype(float), old["estimate"][off:off + len(k)]
        g = formula(F, "start", D["answers"][i, :5], D["clock"][k], np.zeros(len(k)))[0]
        far = max(far, np.abs(g - old["guess"][off:off + len(k)]).max())
        size.append([*np.abs((e - y).mean(0)), *np.abs((g - y).mean(0))]); off += len(k)
    size = np.array(size)
    assert off == len(old["estimate"])
    a = mean_ci(size[:, 0] - size[:, 2], 98.333)
    print(f"\nQUESTION 3, worn sensor without an own reading: {len(size)} people; SBP {size[:, 0].mean():.2f} against {size[:, 2].mean():.2f}; 98.333% interval {a[0]:+.2f} ({a[1]:+.2f} to {a[2]:+.2f}); DBP {size[:, 1].mean():.2f} against {size[:, 3].mean():.2f}; "
          f"the simple guess made again from the formula: largest difference {far:.1e}; lower error in {np.mean(size[:, 0] < size[:, 2]):.0%} of the people")
    say("DONE")
