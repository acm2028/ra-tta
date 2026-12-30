"""Experiment 2, development on the worn sensor (the 200 of Aurora-BP): which parts of the method are needed, and does an ordinary method do as well? Plan, sections 9 and 12."""
import glob
import os
import sys
import time
import warnings
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2lib as X  # noqa: E402
import exp2method as M  # noqa: E402

warnings.filterwarnings("ignore")
VERSION = "new last layer and pulse rate"
RULES = f"""RULES, written down before the run (plan, sections 9 and 12). People, stream, schedule, folds and signal ('{VERSION}') as in the first test. SBP, one value per person.
A PARTS. Each part is taken out once and everything else is learned again: signal, questions, time of day, personal weights, the 12 experts that keep the last reading, all experts but
one, and the number of volunteers (0, 10, 25, 50, 100). A part has shown its use if without it the error is at least 0.1 mmHg higher, interval above 0, in at least one of three cases:
the schedule, one reading at the start, no own reading. A part that has not is looked at again in intensive care before it may leave, because the method is one for all places.
B RIVALS. All get the same readings, signals and answers at the same moments and are tuned on the same training people. 'One expert, one trust for everybody' is also a rival (fixed trust
in each reading). The method stays if every rival has a higher error on the schedule, interval above 0. If one has not, the method is thought over before anything is locked (stop
rule of week 3)."""
PLANS = {"schedule": None, "1 at the start": 1, "3 at the start": 3, "no own reading": 0}
METHOD = "the method"
PARTS = ["without the signal", "without the questions", "without the time of day", "without personal weights", "without the 12 keep experts", "one expert, one trust for everybody", "0 volunteers (surgery numbers)", "10 volunteers", "25 volunteers", "100 volunteers"]
RIVALS = [*M.RULES, "simple guess", "network as it is, last offset", "new layer, last offset", "own average pulled to the simple guess", "the same with the signal (linear mixed model)", "last layer fine-tuned on own readings", "boosting that knows the age of the reading"]
REPEATS, FOLDS, VOLUNTEERS = [int(v) for v in os.environ.get("EXP2_SMALL", "4,5,50").split(",")]
T0, OUT = time.time(), Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_parts"))
flat = lambda d, **k: {**d, **k}


# ------------------------------------------------------------------ the rivals, one pressure (SBP). d: person, s: start level, g: what the clock adds, m: signal, freed (NaN = no pulse)
def before(teach):
    """For every moment the own readings that came before it."""
    own = np.flatnonzero(teach)
    return [own[own < i] for i in range(len(teach))]


def offset(y, teach, v):
    """The last own reading plus what the signal has moved since then; without a pulse the reading is kept."""
    out = np.full(len(y), np.nan)
    for i, o in enumerate(before(teach)):
        if len(o):
            move = v[i] - v[o[-1]]
            out[i] = y[o[-1]] + (move if np.isfinite(move) else 0)
    return out


def mixed(y, s, m, teach, gain, k):
    """Start level + gain x signal + the average rest of the own readings, pulled to 0 as if k more readings had shown no rest."""
    x = np.nan_to_num(m) * gain
    r, out = y - s - x, s + x
    for i, o in enumerate(before(teach)):
        if len(o):
            out[i] += r[o].sum() / (len(o) + k)
    return out


def tuned(y, s, F, w, teach, lam, k):
    """The last layer is learned again on the person's own readings (ridge around the general layer w), after the average rest."""
    ok, out = np.isfinite(F).all(1), s.copy()
    Z = np.where(ok[:, None], F, 0.)
    base = Z @ w
    for i, o in enumerate(before(teach)):
        out[i] += base[i]
        if len(o):
            r = (y - s - base)[o]
            out[i] += r.sum() / (len(o) + k)
            q = o[ok[o]]
            if len(q) > 1 and ok[i]:
                C, c = Z[q] - Z[q].mean(0), (y - s - base)[q]
                out[i] += (Z[i] - Z[q].mean(0)) @ C.T @ np.linalg.solve(C @ C.T + lam * np.eye(len(q)), c - c.mean())
    return out


def rows(d, s, g, m, teach):
    """What boosting sees at every moment, and the best simple rule, whose error it learns."""
    y, n, out, base = d["y"][:, 0], len(teach), [], np.full(len(teach), np.nan)
    hr = d["rate"][:, 0]
    for i, o in enumerate(before(teach)):
        a = d["answers"]
        now = [m[i], hr[i], s[i], g[i], np.cos(np.pi * d["clock"][i] / 12), np.sin(np.pi * d["clock"][i] / 12), *a]
        if len(o):
            base[i] = (y[o] - g[o]).mean() + g[i]
            now += [y[o[-1]], y[o].mean(), y[o[-3:]].mean(), len(o), d["t"][i] - d["t"][o[-1]], base[i] - s[i], m[o[-1]], np.nanmean(m[o]) if np.isfinite(m[o]).any() else np.nan, hr[o[-1]], hr[i] - hr[o[-1]], m[i] - m[o[-1]]]
        else:
            base[i] = s[i]
            now += [np.nan] * 11
        out.append(now)
    return np.array(out, float), base


TRIES = [dict(learning_rate=a, max_iter=b, min_samples_leaf=c, max_leaf_nodes=d) for a, b, c, d in ((.05, 60, 40, 15), (.05, 120, 40, 15), (.05, 120, 100, 7), (.03, 120, 100, 7), (.1, 60, 100, 7), (.05, 250, 100, 7))]


def boost(x, z, w, setting):
    """Boosting on the columns that have at least two values in these people."""
    col = [c for c in range(x.shape[1]) if np.unique(x[np.isfinite(x[:, c]), c]).size > 1]
    b = HistGradientBoostingRegressor(**setting, l2_regularization=1., random_state=0).fit(x[:, col], z, sample_weight=w)
    return lambda q: b.predict(q[:, col])


def job(a):
    rep, f = a
    X.torch.set_num_threads(1)
    fold = np.random.default_rng([20261230, rep]).permutation(np.arange(len(P)) % FOLDS)
    r = np.random.default_rng([20261230, rep, f])
    tr, te = r.permutation(np.flatnonzero(fold != f)), np.flatnonzero(fold == f)
    T, E = [P[i] for i in tr], [P[i] for i in te if P[i]["home"].sum() >= 8]
    start = M.Start(T, [d["y"] for d in T])
    mt, me = M.signal(VERSION, T, E, start, r)
    est, th0 = {}, X.torch.tensor(M.SURGERY[0], dtype=X.D64)
    zero = th0.clone(); zero[:2] = 0.
    sched = {p: [[M.schedule("Aurora-BP", d["t"], d["clock"], d["home"], k)[0] for d in who] for who in (T, E)] for p, k in PLANS.items()}
    sT, sE = [start(d)[:, 0] for d in T], [start(d)[:, 0] for d in E]

    def fill(name, model, s, m, learn=True):
        for p in PLANS:
            est[name, p] = [model.run(d["t"], d["y"][:, 0] - u, v[:, 0], teach, learn)[0] + u for d, u, v, teach in zip(E, s, m, sched[p][1])]

    def fit(s, m, n=VOLUNTEERS, **k):
        return M.Model([(d["t"], d["y"][:, 0] - u, v[:, 0]) for d, u, v in list(zip(T, s, m))[:n]], th0, zero=True, **k)

    full = fit(sT, mt)
    fill(METHOD, full, sE, me)
    fill(PARTS[3], full, sE, me, learn=False)
    gone = lambda q: [np.full_like(v, np.nan) for v in q]
    fill(PARTS[0], fit(sT, gone(mt)), sE, gone(me))
    for name, change in ((PARTS[1], lambda d: flat(d, answers=np.full(5, np.nan))), (PARTS[2], lambda d: flat(d, clock=np.full(len(d["t"]), 12.)))):
        T2, E2 = [change(d) for d in T], [change(d) for d in E]
        st = M.Start(T2, [d["y"] for d in T2])
        a2, b2 = M.signal(VERSION, T2, E2, st, np.random.default_rng([20261230, rep, f, 1]))
        fill(name, fit([st(d)[:, 0] for d in T2], a2), [st(d)[:, 0] for d in E2], b2)
    for name, kind in ((PARTS[4], "moving"), (PARTS[5], "one")):
        vol = [(d["t"], d["y"][:, 0] - u, v[:, 0]) for d, u, v in list(zip(T, sT, mt))[:VOLUNTEERS]]
        fill(name, M.Model(vol, th0, th=full.th, zero=True, experts=kind), sE, me)
    fill(PARTS[6], M.Model([], th0, th=zero, zero=True), sE, me)
    for name, n in ((PARTS[7], 10), (PARTS[8], 25), (PARTS[9], 100)):
        fill(name, fit(sT, mt, min(n, len(T))), sE, me)

    # the rivals
    note, clock = {}, lambda d: start.time(d)[:, 0]
    F = lambda d: np.c_[d["F"], d["rate"]]
    g = M.Start(T, [F(d) for d in T])
    free = [F(d) - g(d) for d in T]
    ok = [np.isfinite(v).all(1) for v in free]
    use = [i for i, k in enumerate(ok) if k.sum() > 1]
    layer = M.LastLayer([(T[i]["y"] - start(T[i]))[ok[i]] for i in use], [free[i][ok[i]] for i in use], np.random.default_rng([20261230, rep, f, 2]))
    scale = np.sqrt(np.mean(np.concatenate([free[i][ok[i]] for i in use]) ** 2, 0))
    at = {i: k for k, i in enumerate(use)}
    wT = [layer.without[layer.fold[at[i]]][:, 0] * scale if i in at else layer.w[:, 0] * scale for i in range(len(T))]
    FT, FE = [v / scale for v in free], [(F(d) - g(d)) / scale for d in E]
    judged = lambda d, p: M.schedule("Aurora-BP", d["t"], d["clock"], d["home"], PLANS[p])[1]
    miss = lambda p, guess: np.mean([np.abs(e - d["y"][:, 0])[judged(d, p)].mean() for d, e in zip(T, guess) if judged(d, p).any()])
    slope = [(np.nan_to_num(v[:, 0]), d["y"][:, 0] - u) for d, u, v in zip(T, sT, mt)]
    b = sum(((x - x.mean()) * (z - z.mean())).mean() for x, z in slope) / sum(((x - x.mean()) ** 2).mean() for x, _ in slope)
    for p in PLANS:
        tT, tE = sched[p]
        if PLANS[p] != 0:
            for q, name in enumerate(M.RULES):
                est[name, p] = [M.simple(d["y"][:, 0], t, clock(d))[q] for d, t in zip(E, tE)]
            est[RIVALS[5], p] = [offset(d["y"][:, 0], t, d["net"][:, 0]) for d, t in zip(E, tE)]
            est[RIVALS[6], p] = [offset(d["y"][:, 0], t, np.where(np.isfinite(m[:, 0]), m[:, 0], np.nan) + u) for d, t, m, u in zip(E, tE, me, sE)]
        est[RIVALS[4], p] = sE
        k0 = min((.25, .5, 1, 2, 4), key=lambda k: miss(p, [mixed(d["y"][:, 0], u, v[:, 0], t, 0., k) for d, u, v, t in zip(T, sT, mt, tT)]))
        est[RIVALS[7], p] = [mixed(d["y"][:, 0], u, v[:, 0], t, 0., k0) for d, u, v, t in zip(E, sE, me, tE)]
        G = [(c * b, k) for c in (.5, .75, 1., 1.25) for k in (.25, .5, 1, 2, 4)]
        g1 = min(G, key=lambda v: miss(p, [mixed(d["y"][:, 0], u, x[:, 0], t, *v) for d, u, x, t in zip(T, sT, mt, tT)]))
        est[RIVALS[8], p] = [mixed(d["y"][:, 0], u, v[:, 0], t, *g1) for d, u, v, t in zip(E, sE, me, tE)]
        H = [(lam, k) for lam in (100., 300., 1000., 3000., 1e5) for k in (.5, 1, 2)]
        h1 = min(H, key=lambda v: miss(p, [tuned(d["y"][:, 0], u, x, w, t, *v) for d, u, x, w, t in zip(T, sT, FT, wT, tT)]))
        est[RIVALS[9], p] = [tuned(d["y"][:, 0], u, x, layer.w[:, 0] * scale, t, *h1) for d, u, x, t in zip(E, sE, FE, tE)]
        # boosting: learns the error of the best simple rule; settings from three folds of the training people
        A = [(*rows(d, u, clock(d), v[:, 0], t), judged(d, p), d["y"][:, 0]) for d, u, v, t in zip(T, sT, mt, tT)]
        use2 = [i for i, v in enumerate(A) if v[2].any()]
        x, z, w = np.concatenate([A[i][0][A[i][2]] for i in use2]), np.concatenate([(A[i][3] - A[i][1])[A[i][2]] for i in use2]), np.concatenate([np.full(A[i][2].sum(), 1 / A[i][2].sum()) for i in use2])
        who = np.concatenate([np.full(A[i][2].sum(), c) for c, i in enumerate(use2)])
        part, best = who % 3, None
        for v in TRIES:
            e = np.zeros(len(z))
            for q in range(3):
                e[part == q] = boost(x[part != q], z[part != q], w[part != q], v)(x[part == q])
            e = (np.abs(e - z) * w).sum()
            if best is None or e < best[0]:
                best = (e, v)
        B = boost(x, z, w, best[1])
        est[RIVALS[10], p] = [(lambda q: q[1] + B(q[0]))(rows(d, u, clock(d), v[:, 0], t)) for d, u, v, t in zip(E, sE, me, tE)]
        note[p] = (k0, g1[0] / b, g1[1], *h1, TRIES.index(best[1]))
    out = []
    for (name, p), v in est.items():
        for d, e in zip(E, v):
            j = judged(d, p)
            if j.any():
                out.append((rep, d["id"], name, p, np.abs(e - d["y"][:, 0])[j].mean(), abs((e - d["y"][:, 0])[d["home"]].mean())))
    return out, note, b


def table(head, lines):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for v in lines:
        print("| " + " | ".join(v) + " |")


P = M.worn(os.environ.get("EXP2_DEV") or glob.glob("/kaggle/input/**/exp2_worn/dev.npz", recursive=True)[0])
if __name__ == "__main__":
    print(RULES + "\n", flush=True)
    R, N, B = [], [], []
    with get_context("fork").Pool(int(os.environ.get("EXP2_CORES", os.cpu_count()))) as pool:
        for k, (a, n, b) in enumerate(pool.imap_unordered(job, [(r, f) for r in range(REPEATS) for f in range(FOLDS)])):
            R += a; N.append(n); B.append(b)
            print(f"  {k + 1} of {REPEATS * FOLDS} folds done, {time.time() - T0:.0f} s", flush=True)
    A = pd.DataFrame(R, columns=["rep", "person", "method", "plan", "error", "average"])
    OUT.mkdir(parents=True, exist_ok=True)
    A.to_csv(OUT / "parts_and_rivals.csv.gz", index=False)
    Z = A.groupby(["method", "plan", "person"])[["error", "average"]].mean()
    people = np.sort(A.person.unique())
    boot = M.redraws(np.random.default_rng(20261230), len(people))
    val = lambda m, p, c="error": Z.loc[(m, p)][c].reindex(people).values
    has = lambda m, p: (m, p) in Z.index
    print(f"\n{len(people)} people. Mean SBP error in mmHg; in brackets: minus the method (95% interval)")
    cell = lambda m, p: "-" if not has(m, p) else f"{val(m, p).mean():.2f}" + ("" if m == METHOD else " (" + M.say(val(m, p) - val(METHOD, p), boot) + ")")
    for title, names in (("A. Parts", PARTS), ("B. Rivals", RIVALS)):
        print(f"\n{title}")
        table(["", *PLANS, "no own reading: person's average"], [[m, *[cell(m, p) for p in PLANS], f"{val(m, 'no own reading', 'average').mean():.2f}" if has(m, "no own reading") else "-"] for m in (METHOD, *names)])
    print("\nRULE A")
    for m in PARTS:
        c = {p: M.interval(val(m, p) - val(METHOD, p), boot) for p in ("schedule", "1 at the start", "no own reading")}
        good = [p for p, v in c.items() if v[0] >= .1 and v[1] > 0]
        print(f"  {m}: " + ("the part has shown its use (" + ", ".join(good) + ")" if good else "no use of 0.1 mmHg or more shown"))
    left = [m for m in (*RIVALS, PARTS[5]) if has(m, "schedule") and M.interval(val(m, "schedule") - val(METHOD, "schedule"), boot)[1] <= 0]
    print("RULE B " + ("PASSES: every rival has a higher error on the schedule, interval above 0" if not left else "fails: not clearly worse than the method: " + "; ".join(left)))
    print("\nSettings that the training people chose (median over folds): " + "; ".join(f"{p}: pull {np.median([n[p][0] for n in N]):g}; mixed model gain {np.median([n[p][1] for n in N]):g} x slope, pull {np.median([n[p][2] for n in N]):g}; fine-tuning strength {np.median([n[p][3] for n in N]):g}, pull {np.median([n[p][4] for n in N]):g}; boosting setting {np.bincount([n[p][5] for n in N], minlength=6).tolist()}" for p in PLANS) + f"; slope of pressure on the signal {np.mean(B):.2f}")
    print(f"DONE {time.time() - T0:.0f} s")
