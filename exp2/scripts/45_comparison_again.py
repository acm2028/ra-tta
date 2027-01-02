"""Experiment 2, development on the 200 of Aurora-BP: the comparison of 34_parts_and_rivals.py and 42_last_rivals_test.py again, now that the whole network is the signal of the method (change 8)
and every comparison method gets it too. The networks come from 44_networks_all_repeats.py."""
import glob
import os
import re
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
RULES = """RULES, written down before the networks were trained (exp2/log.md, commit ace6bf6). Same people, stream, schedule, folds and volunteers as in the first tests, four repeats. The signal is the
whole network, for the method and for every comparison method. SBP, one value per person.
1 THE METHOD STAYS if every other kind of method has a higher error on the schedule, interval above 0. If one has not, the method is thought over before anything is locked. One expert
instead of 120 is not a rival here (decided in intensive care by the people who get worse); it is reported.
2 THE UPDATE WITHOUT TRUE READINGS is taken only if it lowers the error on the schedule by at least 0.1 mmHg, interval below 0. Otherwise the network stays fixed between cuff readings.
3 WITHOUT AN OWN READING the answer of week 2 becomes yes if the error of the person's average in daily life is lower than that of the simple guess, interval below 0. The same at rest in
both study visits, as in main question 3, is reported beside it."""
PLANS = {"schedule": None, "1 at the start": 1, "3 at the start": 3, "no own reading": 0}
METHOD, GUESS, OFFSET = "the method", "simple guess", "whole network, last offset"
OTHERS = ["the method with the closed last layer", "the method without any signal", "the method with a step counter instead of the pulse"]
PARTS = ["without personal weights", "without the 12 keep experts", "one expert, one trust for everybody"]
UPDATED = "the method with a network updated without true readings"
PULLED, MIXED, TUNED, TAUGHT, BOOST = RIVALS = ["own average pulled to the simple guess", "linear mixed model with the signal", "last layer fine-tuned on own readings", "whole network taught by the own readings", "boosting that knows the age of the reading"]
REPEATS, FOLDS, VOLUNTEERS = [int(v) for v in os.environ.get("EXP2_SMALL", "4,5,50").split(",")]
T0, OUT = time.time(), Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_comparison"))
GIVEN = "EXP2_GIVEN" in os.environ                                     # one fold from 65_locked_24_hours_networks.py: for information only
NAMES_B = [f"{lr:g}, {m} steps" for lr in (1e-5, 3e-5, 1e-4) for m in (5, 20)]
NAMES_C = [f"{n} steps" for n in (1, 3, 10)]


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


def taught(d, s, own, teach, now, told, ok, k):
    """The same with the person's own network. now: its value at every moment; told: the sum of its values at the own readings before; own: what questions and clock say of these values."""
    y, x, out = d["y"][:, 0], np.where(ok, np.nan_to_num(now) - own, 0.), np.full(len(s), np.nan)
    for i, o in enumerate(before(teach)):
        out[i] = s[i] + x[i] + ((y - s)[o].sum() - told[i] + own[o[ok[o]]].sum()) / (len(o) + k) if len(o) else s[i] + x[i]
    return out


def job(a):
    rep, f = a
    X.torch.set_num_threads(1)
    N = dict(np.load(FILES[a]))
    tr, te = N["train"], N["test"]
    fold = np.random.default_rng([20261230, rep]).permutation(np.arange(len(P)) % FOLDS)
    r = np.random.default_rng([20261230, rep, f])
    assert (r.permutation(np.flatnonzero(fold != f)) == tr).all() and (te == [i for i in np.flatnonzero(fold == f) if P[i]["home"].sum() >= 8]).all() if not GIVEN else set(tr).isdisjoint(te)
    T, E, everybody, first = [P[i] for i in tr], [P[i] for i in te], np.r_[tr, te], tr[:VOLUNTEERS]
    start, th0 = M.Start(T, [d["y"] for d in T]), [X.torch.tensor(v, dtype=X.D64) for v in M.SURGERY]
    cut, s = lambda v, i: v[BASE[i]:BASE[i + 1]], {i: start(P[i]) for i in everybody}
    sched = {(i, p): M.schedule("Aurora-BP", P[i]["t"], P[i]["clock"], P[i]["home"], k) for i in everybody for p, k in PLANS.items()}
    est, note = {}, {}

    def freed(v):
        own = M.Start(T, [cut(v, i) for i in tr])
        return {i: cut(v, i) - own(P[i]) for i in everybody}, own

    pair = lambda a, b: dict(zip(everybody, a + b))
    model = lambda m, j, **k: M.Model([(P[i]["t"], (P[i]["y"] - s[i])[:, j], m[i][:, j]) for i in first], th0[j], zero=True, **k)
    run = lambda q, m, j, i, p, learn=True: q.run(P[i]["t"], (P[i]["y"] - s[i])[:, j], m[i][:, j], sched[i, p][0], learn)[0] + s[i][:, j]
    error = lambda e, i, p, j=0: np.abs(e - P[i]["y"][:, j])[sched[i, p][1]].mean()

    def fill(name, q, m, j, learn=True):
        for p in PLANS:
            for i in te:
                est[name, p, j, i] = run(q, m, j, i, p, learn)

    new, own = freed(N["A"])
    closed = pair(*M.signal(M.SIGNALS[4], T, E, start, r))
    none = {i: np.full((len(P[i]["t"]), 2), np.nan) for i in everybody}
    steps = pair(*M.stacked([lambda d: d["arm"]], T, E, start, np.random.default_rng([20261230, rep, f, 45])))
    for j in (0, 1):
        full = model(new, j)
        fill(METHOD, full, new, j)
        for name, m in zip(OTHERS, (closed, none, steps)):
            fill(name, model(m, j), m, j)
        if j == 0:
            fill(PARTS[0], full, new, 0, learn=False)
            for name, kind in ((PARTS[1], "moving"), (PARTS[2], "one")):
                fill(name, model(new, 0, th=full.th, experts=kind), new, 0)
    # the network that is updated without true readings: three settings, chosen on the volunteers
    three = []
    for c in range(len(NAMES_C)):
        m, _ = freed(N["C"][c])
        q = model(m, 0)
        three.append((np.mean([error(run(q, m, 0, i, "schedule"), i, "schedule") for i in first if sched[i, "schedule"][1].any()]), m))
        fill("updated, " + NAMES_C[c], q, m, 0)
    note["update"] = best = int(np.argmin([v[0] for v in three]))
    for p in PLANS:
        for i in te:
            est[UPDATED, p, 0, i] = est["updated, " + NAMES_C[best], p, 0, i]
    fill(UPDATED, model(three[best][1], 1), three[best][1], 1)

    # the other kinds of methods, SBP
    ok, clock, y = {i: np.isfinite(new[i][:, 0]) for i in everybody}, {i: start.time(P[i])[:, 0] for i in everybody}, {i: P[i]["y"][:, 0] for i in everybody}
    z = [(np.nan_to_num(new[i][:, 0]), y[i] - s[i][:, 0]) for i in tr]
    b = sum(((x - x.mean()) * (v - v.mean())).mean() for x, v in z) / sum(((x - x.mean()) ** 2).mean() for x, _ in z)
    Z, net = N["Z"].astype(float), dict(zip(everybody, N["net"]))
    scale = np.sqrt(np.nanmean(np.concatenate([cut(Z, i) for i in tr]) ** 2, 0))
    F, w = {i: cut(Z, i) / scale for i in everybody}, {i: N["W"][net[i]][:, 0] * scale for i in everybody}
    for p, k in PLANS.items():
        who = [i for i in tr if sched[i, p][1].any()]
        teach = {i: sched[i, p][0] for i in everybody}
        pick = lambda grid, make: min(grid, key=lambda g: np.mean([error(make(i, *g), i, p) for i in who]))

        def rival(name, grid, make):
            g = pick(grid, make)
            for i in te:
                est[name, p, 0, i] = make(i, *g)
            return g

        rival(PULLED, [(q,) for q in (.25, .5, 1, 2, 4)], lambda i, q: mixed(y[i], s[i][:, 0], new[i][:, 0], teach[i], 0., q))
        g1 = rival(MIXED, [(c * b, q) for c in (.5, .75, 1., 1.25) for q in (.25, .5, 1, 2, 4)], lambda i, c, q: mixed(y[i], s[i][:, 0], new[i][:, 0], teach[i], c, q))
        h1 = rival(TUNED, [(lam, q) for lam in (100., 300., 1000., 3000., 1e5) for q in (.5, 1, 2)], lambda i, lam, q: tuned(y[i], s[i][:, 0], F[i], w[i], teach[i], lam, q))
        note[p] = [g1[0] / b, g1[1], *h1]
        if p in ("schedule", "3 at the start"):
            a = ["schedule", "3 at the start"].index(p)
            note[p] += rival(TAUGHT, [(c, q) for c in range(len(NAMES_B)) for q in (.5, 1, 2)],
                             lambda i, c, q: taught(P[i], s[i][:, 0], own(P[i])[:, 0], teach[i], cut(N["now"][a, c], i)[:, 0], cut(N["before"][a, c], i)[:, 0], ok[i], q))
        for i in te:
            est[GUESS, p, 0, i], est[GUESS, p, 1, i] = s[i][:, 0], s[i][:, 1]
            if k != 0:
                for j in (0, 1):
                    simple = M.simple(P[i]["y"][:, j], teach[i], start.time(P[i])[:, j])
                    for q, name in enumerate(M.RULES):
                        est[name, p, j, i] = simple[q]
                est[OFFSET, p, 0, i] = offset(y[i], teach[i], new[i][:, 0] + s[i][:, 0])
        # boosting: learns the error of the best simple rule; settings from three folds of the training people
        A = [(*rows(P[i], s[i][:, 0], clock[i], new[i][:, 0], teach[i]), sched[i, p][1], y[i]) for i in who]
        x, t, wt = np.concatenate([v[0][v[2]] for v in A]), np.concatenate([(v[3] - v[1])[v[2]] for v in A]), np.concatenate([np.full(v[2].sum(), 1 / v[2].sum()) for v in A])
        part, best = np.concatenate([np.full(v[2].sum(), c) for c, v in enumerate(A)]) % 3, None
        for v in TRIES:
            e = np.zeros(len(t))
            for q in range(3):
                e[part == q] = boost(x[part != q], t[part != q], wt[part != q], v)(x[part == q])
            e = (np.abs(e - t) * wt).sum()
            if best is None or e < best[0]:
                best = (e, v)
        B = boost(x, t, wt, best[1])
        for i in te:
            q, base = rows(P[i], s[i][:, 0], clock[i], new[i][:, 0], teach[i])
            est[BOOST, p, 0, i] = base + B(q)

    # at rest in both study visits, no own reading, as in main question 3: start level and 14 numbers from readings at rest
    out = [(rep, i, name, p, j, error(e, i, p, j), abs((e - P[i]["y"][:, j])[P[i]["home"]].mean())) for (name, p, j, i), e in est.items() if sched[i, p][1].any()]
    has = [i for i in tr if len(R[i]["t"])]
    calm, value = M.Start([R[i] for i in has], [R[i]["y"] for i in has]), lambda i: N["rest"][RBASE[i]:RBASE[i + 1]]
    own = M.Start([R[i] for i in has], [value(i) for i in has])
    s2, m2 = {i: calm(R[i]) for i in everybody if len(R[i]["t"])}, {i: value(i) - own(R[i]) for i in everybody if len(R[i]["t"])}
    for j in (0, 1):
        q = M.Model([(R[i]["t"] - R[i]["t"][0], (R[i]["y"] - s2[i])[:, j], m2[i][:, j]) for i in first if i in s2], th0[j], zero=True)
        for i in te:
            if i in s2 and len(R[i]["t"]) >= 3:
                e = q.run(R[i]["t"] - R[i]["t"][0], np.zeros(len(R[i]["t"])), m2[i][:, j], np.zeros(len(R[i]["t"]), bool))[0] + s2[i][:, j]
                for name, v in ((METHOD, e), (GUESS, s2[i][:, j])):
                    out.append((rep, i, name, "at rest", j, np.abs(v - R[i]["y"][:, j]).mean(), abs((v - R[i]["y"][:, j]).mean())))
    return (rep, f), out, note, N["choice"]


DEV = os.environ.get("EXP2_DEV") or glob.glob(f"/kaggle/input/**/{'exp2_locked_networks' if GIVEN else 'exp2_worn'}/dev.npz", recursive=True)[0]
P = M.worn(DEV)
BASE = np.r_[0, np.cumsum([len(d["t"]) for d in P])]
FILES = {tuple(map(int, re.search(r"r(\d+)_f(\d+)\.npz$", v).groups())): v for v in glob.glob((os.environ.get("EXP2_NETWORKS") or f"/kaggle/input/**/{'exp2_locked_networks' if GIVEN else 'exp2_networks2'}") + "/r*_f*.npz", recursive=True)}
D = np.load(DEV)
R = []                                                                # the sitting and lying readings of both study visits, as in at_rest() of exp2net.py
for d in P:
    k = np.flatnonzero((D["person"] == d["id"]) & np.isin(D["name"], ["Sitting arm down", "Sitting arm lap", "Sitting arm up", "Supine 1", "Supine 2"]) & (D["phase"] != "ambulatory"))
    k = k[np.argsort(D["t"][k], kind="stable")]
    R.append({"t": D["t"][k], "clock": D["clock"][k], "home": np.zeros(len(k), bool), "y": D["y"][k].astype(float), "answers": d["answers"]})
RBASE = np.r_[0, np.cumsum([len(d["t"]) for d in R])]
S = np.load(os.environ.get("EXP2_STEPS") or glob.glob("/kaggle/input/**/exp2_worn_steps/steps.npz", recursive=True)[0])["steps"].astype(float)
for d in P:                                                           # as in 40_arm_and_steps_test.py
    v = S[d["row"]]
    v[~d["home"], 2:4] = np.where(np.isfinite(v[~d["home"], 2:4]), v[~d["home"], 2:4], 0.)
    d["arm"] = np.c_[np.sin(np.radians(v[:, 0])), np.cos(np.radians(v[:, 0])), np.log(v[:, 1] + 1e-3), np.log1p(v[:, 2]), np.log1p(v[:, 3])]


def table(head, lines):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for v in lines:
        print("| " + " | ".join(v) + " |")


if __name__ == "__main__":
    print(("LOCKED PEOPLE, FOR INFORMATION ONLY. The rules below were those of the development; here they decide nothing.\n" if GIVEN else "") + RULES + "\n", flush=True)
    jobs = [(rep, f) for rep in range(REPEATS) for f in range(FOLDS)]
    assert set(jobs) <= set(FILES), "networks are missing"
    A, notes, choices = [], [], []
    with get_context("fork").Pool(int(os.environ.get("EXP2_CORES", os.cpu_count()))) as pool:
        for k, (a, out, note, choice) in enumerate(pool.imap_unordered(job, jobs)):
            A += out; notes.append(note); choices.append((*a, *choice))
            print(f"  {k + 1} of {len(jobs)} folds done, {time.time() - T0:.0f} s", flush=True)
    A = pd.DataFrame(A, columns=["rep", "person", "method", "plan", "bp", "error", "average"])
    OUT.mkdir(parents=True, exist_ok=True)
    A.to_csv(OUT / "comparison.csv.gz", index=False)
    Z = A.groupby(["bp", "method", "plan", "person"])[["error", "average"]].mean()
    people = np.sort(A[A.plan == "schedule"].person.unique())
    boot = M.redraws(np.random.default_rng(20261230), len(people))
    val = lambda m, p, j=0, c="error": Z.loc[(j, m, p), c].reindex(people).values
    there = set(Z.index.droplevel("person"))
    c = np.array(choices, float)
    print(f"{len(people)} people. Whole network in training people who were left out: explains {c[:, 5].mean():.1%} of SBP ({c[:, 5].min():.1%} to {c[:, 5].max():.1%}) and {c[:, 6].mean():.1%} of DBP; epochs {c[:, 4].min():.0f} to {c[:, 4].max():.0f}; learning rate 0.0003 in {np.mean(c[:, 2] > 2e-4):.0%} of the folds")
    H = A[(A.bp == 0) & (A.plan == "schedule")].pivot_table(index=["rep", "person"], columns="method", values="error")
    worse = lambda m, ref, lim=2: (H[m] - H[ref] > lim).groupby(level="person").mean().reindex(people).values

    def line(m, j=0):
        cells = []
        for p in PLANS:
            cells.append("-" if (j, m, p) not in there else f"{val(m, p, j).mean():.2f}" + ("" if m == METHOD else f" ({M.say(val(m, p, j) - val(METHOD, p, j), boot)})"))
        return [m, *cells]

    kept = M.RULES[0]
    for title, names in (("1. Other kinds of methods, all with the new signal", [METHOD, *M.RULES, GUESS, OFFSET, *RIVALS]), ("2. Other versions of the method", [METHOD, *OTHERS, UPDATED, *["updated, " + n for n in NAMES_C], *PARTS])):
        print(f"\n{title}. SBP, mean error in mmHg; in brackets: minus the method (95% interval)")
        table(["method", *PLANS, "people more than 2 mmHg worse than with the last reading kept (schedule)", "minus the method"],
              [[*line(m), *((f"{worse(m, kept).mean():.1%}", "" if m == METHOD else M.say(100 * (worse(m, kept) - worse(METHOD, kept)), boot, " points")) if m not in (kept, GUESS) else ("", ""))] for m in names])
    print("\nDBP")
    table(["method", *PLANS], [line(m, 1) for m in (METHOD, *OTHERS, UPDATED, *M.RULES, GUESS)])
    print("\n3. Without an own reading: error of the person's average in mmHg; in brackets: minus the simple guess (95% interval)")
    calm = np.sort(A[A.plan == "at rest"].person.unique())
    boot2 = M.redraws(np.random.default_rng(39), len(calm))
    rest = lambda m, j, c="average": Z.loc[(j, m, "at rest"), c].reindex(calm).values
    lines = []
    for m in (GUESS, METHOD, *OTHERS):
        row = [m]
        for j in (0, 1):
            a, b = val(m, "no own reading", j, "average"), val(GUESS, "no own reading", j, "average")
            row.append(f"{a.mean():.2f}" + ("" if m == GUESS else f" ({M.say(a - b, boot)})"))
        for j in (0, 1):
            row.append("-" if m not in (GUESS, METHOD) else f"{rest(m, j).mean():.2f}" + ("" if m == GUESS else f" ({M.say(rest(m, j) - rest(GUESS, j), boot2)})"))
        lines.append(row)
    table(["", f"daily life ({len(people)} people): SBP", "DBP", f"at rest, both visits ({len(calm)} people): SBP", "DBP"], lines)
    print("\nChosen on the training people: " + "; ".join(f"{p}: gain of the signal {np.mean([n[p][0] for n in notes]):.2f}, readings added {np.mean([n[p][1] for n in notes]):.1f}, strength of the last layer {sorted({n[p][2] for n in notes})}" for p in PLANS))
    print("personal training: " + "; ".join(f"{p}: " + ", ".join(f"{NAMES_B[c]} ({k})" for c, k in pd.Series([n[p][4] for n in notes]).value_counts().items()) for p in ("schedule", "3 at the start")) + ". Update without true readings: " + ", ".join(f"{NAMES_C[c]} ({k})" for c, k in pd.Series([n["update"] for n in notes]).value_counts().items()))
    sd = lambda a, b: (a - b).std(ddof=1)
    print(f"spread of the gain between people (SD, mmHg), for the power table: against the best simple rule {sd(val(METHOD, 'schedule'), val(M.RULES[3], 'schedule')):.2f}, against the last reading kept {sd(val(METHOD, 'schedule'), val(kept, 'schedule')):.2f}, "
          f"without an own reading against the simple guess in daily life {sd(val(METHOD, 'no own reading', 0, 'average'), val(GUESS, 'no own reading', 0, 'average')):.2f}, at rest {sd(rest(METHOD, 0), rest(GUESS, 0)):.2f}")
    gaps = {m: M.interval(val(m, "schedule") - val(METHOD, "schedule"), boot) for m in [*M.RULES, *RIVALS]}
    low = min(gaps, key=lambda m: gaps[m][1])
    print(f"\nRULE 1: the method {'STAYS: every other kind of method has a higher error, interval above 0' if gaps[low][1] > 0 else 'must be thought over'}; nearest: {low} {gaps[low][0]:+.2f} ({gaps[low][1]:+.2f} to {gaps[low][2]:+.2f})")
    m, lo, hi = M.interval(val(UPDATED, "schedule") - val(METHOD, "schedule"), boot)
    print(f"RULE 2: the update without true readings is {'TAKEN' if m <= -.1 and hi < 0 else 'NOT taken'}: {m:+.2f} ({lo:+.2f} to {hi:+.2f})")
    m, lo, hi = M.interval(val(METHOD, "no own reading", 0, "average") - val(GUESS, "no own reading", 0, "average"), boot)
    print(f"RULE 3: without an own reading, better than the simple guess in daily life: {'YES' if hi < 0 else 'NO'}: {m:+.2f} ({lo:+.2f} to {hi:+.2f}); at rest {M.say(rest(METHOD, 0) - rest(GUESS, 0), boot2)}")
    print(f"DONE {time.time() - T0:.0f} s")
