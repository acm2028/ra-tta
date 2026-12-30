"""Experiment 2, first test on people who wore the sensor in daily life (development: the 200 of Aurora-BP). Does the pulse signal follow and help? Is the method better than what a
person could do without it?"""
import glob
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2lib as X  # noqa: E402
import exp2method as M  # noqa: E402

RULES = """RULES, written down on 30 December 2026 before the first run (plan, sections 6, 8, 11, 12; changes 1 to 4).
Stream: the first own reading ('sitting, arm in the lap' of the first visit) and every valid reading of daily life. Judged: every valid reading of daily life, in people with at least 8.
Schedule: one at the start, then the next one at least 4 hours after the last teaching one, between 8:00 and 22:00. Beside it 0, 1, 3 and 5 readings at the start.
Five folds by person, four times with other folds. In each fold everything is learned from the other 160 people: start level and last layer from all of them, the 14 numbers and the
start weights from 50 of them, drawn at random (so the volunteers are drawn 20 times). The value of the new layer for a training person comes from a layer that never saw this person.
One value per person: the mean size of the error, averaged over the four repeats. Intervals: 95%, 10,000 redraws of people. SBP decides, DBP is shown.
1 FOLLOWS: average correlation inside a person between the value of the signal and the cuff in daily life (people with at least 8 readable pulses) above 0, interval above 0.
2 HELPS: on the schedule, error with the signal minus error of the same method without any signal below 0, interval below 0.
3 WHICH: the version of the signal with the lowest error on the schedule.
4 WITH OWN READINGS (week 2): with this version, error below the best of the four simple rules, interval below 0; and at least 0.5 mmHg below the last reading kept, interval below 0.
5 WITHOUT OWN READING (week 2): with this version, the error of the person's average below that of the simple guess (questions and clock), interval below 0. The method without any
signal and without own reading is the simple guess itself, so only the pulse makes a difference here.
A version was picked on the same people on which it is then judged, so the numbers of 4 and 5 are a little too good. Only the locked people decide."""
VERSIONS = ["no signal", "network as it is", "new last layer", "pulse rate alone", "new last layer and pulse rate"]
PLANS = {"schedule": None, "no own reading": 0, "1 at the start": 1, "3 at the start": 3, "5 at the start": 5}
REPEATS, FOLDS, VOLUNTEERS = [int(v) for v in os.environ.get("EXP2_SMALL", "4,5,50").split(",")]
T0, OUT = time.time(), Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_first_worn"))


def load(path):
    D, P = np.load(path), []
    for i in range(len(D["pid"])):
        k = np.flatnonzero(D["person"] == i)
        visit, life = k[D["phase"][k] == "initial"], k[D["phase"][k] == "ambulatory"]
        first = next((visit[D["name"][visit] == c][:1] for c in M.FIRST if (D["name"][visit] == c).any()), visit[:0])
        s = np.r_[first, life]
        s = s[np.argsort(D["t"][s], kind="stable")]
        if len(s) > 1:
            P.append({"id": i, "t": D["t"][s] - D["t"][s[0]], "clock": D["clock"][s], "home": D["phase"][s] == "ambulatory", "y": D["y"][s].astype(float), "answers": D["answers"][i, :5],
                      "net": D["net"][s].mean(1).astype(float), "F": D["feature"][s].astype(float), "rate": D["rate"][s].astype(float)[:, None]})
    return P


def job(a):
    """One fold of one repeat: learn from the training people, estimate every moment of the test people. Rows: repeat, person, pressure, version, plan, reading, estimate, half width,
    own readings seen. Also the simple rules, the simple guess, the signal's own values and the 14 numbers."""
    rep, f = a
    X.torch.set_num_threads(1)
    fold = np.random.default_rng([20261230, rep]).permutation(np.arange(len(P)) % FOLDS)
    r = np.random.default_rng([20261230, rep, f])
    tr, te = r.permutation(np.flatnonzero(fold != f)), np.flatnonzero(fold == f)
    T, E = [P[i] for i in tr], [P[i] for i in te if P[i]["home"].sum() >= 8]
    start = M.Start(T, [d["y"] for d in T])
    sig = {VERSIONS[1]: ([d["net"] for d in T], [d["net"] for d in E]), VERSIONS[3]: ([np.repeat(d["rate"], 2, 1) for d in T], [np.repeat(d["rate"], 2, 1) for d in E])}
    note = {"strength of the questions": start.strength, "visit": start.beta[4], "told": {}}
    for name, get in ((VERSIONS[2], lambda d: d["F"]), (VERSIONS[4], lambda d: np.c_[d["F"], d["rate"]])):
        g = M.Start(T, [get(d) for d in T])
        free = [get(d) - g(d) for d in T]
        ok = [np.isfinite(v).all(1) for v in free]
        use = [i for i, k in enumerate(ok) if k.sum() > 1]
        layer = M.LastLayer([(T[i]["y"] - start(T[i]))[ok[i]] for i in use], [free[i][ok[i]] for i in use], r)
        at = {i: k for k, i in enumerate(use)}
        sig[name] = ([layer.crossed(at[i], v) if i in at else np.full((len(v), 2), np.nan) for i, v in enumerate(free)], [layer(get(d) - g(d)) for d in E])
        note["told"][name] = (layer.told, layer.strength)
    rows, simple, raw, numbers = [], [], [], []
    for d in E:
        for plan, k in PLANS.items():
            teach, judge = M.schedule("Aurora-BP", d["t"], d["clock"], d["home"], k)
            for j in (0, 1):
                s = M.simple(d["y"][:, j], teach, start.time(d)[:, j])
                n = np.r_[0, np.cumsum(teach)[:-1]]
                last = np.array([d["t"][:i][teach[:i]][-1] if teach[:i].any() else np.nan for i in range(len(teach))])
                simple.append(np.c_[np.full((len(teach), 4), (rep, d["id"], j, list(PLANS).index(plan))), np.arange(len(teach)), d["y"][:, j], judge, n, d["t"] - last, d["home"], start(d)[:, j], s.T])
    for v, name in enumerate(VERSIONS):
        a, b = sig.get(name, ([np.full((len(d["t"]), 2), np.nan) for d in T], [np.full((len(d["t"]), 2), np.nan) for d in E]))
        own = M.Start(T, a) if name in sig else None
        for j in (0, 1):
            seqs = [(d["t"], (d["y"] - start(d))[:, j], (x - own(d))[:, j] if own else x[:, j]) for d, x in list(zip(T, a))[:VOLUNTEERS]]
            m = M.Model(seqs, X.torch.tensor(M.SURGERY[j], dtype=X.D64), zero=True)
            numbers.append((rep, f, j, v, *m.th.tolist(), m.pi[m.keep].sum()))
            for d, x in zip(E, b):
                s, e = start(d)[:, j], (x - own(d))[:, j] if own else x[:, j]
                raw.append(np.c_[np.full((len(e), 4), (rep, d["id"], j, v)), np.arange(len(e)), x[:, j], e, d["y"][:, j], d["y"][:, j] - s, d["home"]])
                for plan, k in PLANS.items():
                    teach, _ = M.schedule("Aurora-BP", d["t"], d["clock"], d["home"], k)
                    c, h, n = m.run(d["t"], d["y"][:, j] - s, e, teach)
                    rows.append(np.c_[np.full((len(c), 5), (rep, d["id"], j, v, list(PLANS).index(plan))), np.arange(len(c)), c + s, h, n])
    return np.concatenate(rows), np.concatenate(simple), np.concatenate(raw), np.array(numbers, float), note


def table(head, lines):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for v in lines:
        print("| " + " | ".join(v) + " |")


P = load(os.environ.get("EXP2_DEV") or glob.glob("/kaggle/input/**/exp2_worn/dev.npz", recursive=True)[0])
if __name__ == "__main__":
    print(RULES + "\n", flush=True)
    masks = [M.schedule("Aurora-BP", d["t"], d["clock"], d["home"]) for d in P if d["home"].sum() >= 8]
    print(f"{len(P)} people with a stream, {len(masks)} judged. Before any error is calculated: {sum(a.sum() for a, _ in masks)} teaching readings ({np.mean([a.sum() for a, _ in masks]):.1f} per person), "
          f"{sum(b.sum() for _, b in masks)} judging readings ({np.mean([b.sum() for _, b in masks]):.1f} per person); sha256 of the list {M.fingerprint(masks)}\n", flush=True)
    R, S, W, H, N = [], [], [], [], []
    with get_context("fork").Pool(int(os.environ.get("EXP2_CORES", os.cpu_count()))) as pool:
        for k, (a, b, c, d, e) in enumerate(pool.imap_unordered(job, [(r, f) for r in range(REPEATS) for f in range(FOLDS)])):
            R.append(a); S.append(b); W.append(c); H.append(d); N.append(e)
            print(f"  {k + 1} of {REPEATS * FOLDS} folds done, {time.time() - T0:.0f} s", flush=True)
    key = ["rep", "person", "bp", "plan", "k"]
    S = pd.DataFrame(np.concatenate(S), columns=[*key[:4], "k", "truth", "judge", "n", "age", "home", "guess", *M.RULES])
    R = pd.DataFrame(np.concatenate(R), columns=["rep", "person", "bp", "version", "plan", "k", "c", "h", "seen"])
    W = pd.DataFrame(np.concatenate(W), columns=["rep", "person", "bp", "version", "k", "raw", "free", "y", "yfree", "home"])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "first_worn.npz", R=R.values.astype("f4"), S=S.values.astype("f4"), W=W.values.astype("f4"), H=np.concatenate(H), names=np.array([" ".join(map(str, v.columns)) for v in (R, S, W)]))
    who = np.sort(S.person.unique())
    boot = M.redraws(np.random.default_rng(20261230), len(who))
    mean = lambda s: s.groupby(level="person").mean().reindex(who).values          # one value per person, repeats averaged
    A = R.merge(S, on=key)
    assert len(A) == len(R) and (A.seen == A.n).all()

    print("\n1. Does the signal follow blood pressure inside a person? Daily life, average correlation over people (95% interval); in brackets after answers and time of day are taken away from both")
    lines = []
    for v in range(1, len(VERSIONS)):
        out = [VERSIONS[v]]
        for j in (0, 1):
            Z = W[(W.version == v) & (W.bp == j) & (W.home == 1) & np.isfinite(W.raw)]
            G = Z.groupby(["rep", "person"]).filter(lambda s: len(s) >= 8 and s.raw.std() > 0).groupby(["rep", "person"])
            for a, b in (("raw", "y"), ("free", "yfree")):
                c = G.apply(lambda s: np.corrcoef(s[a], s[b])[0, 1], include_groups=False).groupby(level="person").mean().values
                out.append(M.say(c, M.redraws(np.random.default_rng(1), len(c))) + (f", {np.mean(c > 0):.0%} of {len(c)} people above 0" if a == "raw" else ""))
        lines.append(out)
    table(["version", "SBP", "(SBP, beyond the clock)", "DBP", "(DBP, beyond the clock)"], lines)
    told = {n: np.mean([e["told"][n][0] for e in N], 0) for n in N[0]["told"]}
    print("share of the change explained in training people who were left out: " + "; ".join(f"{n}: SBP {t[0]:.1%}, DBP {t[1]:.1%}" for n, t in told.items()))

    err = lambda D, col: (D[col] - D.truth).abs()
    A["a"] = err(A, "c")
    tab = {}
    for (v, p, j), g in A[A.judge == 1].groupby(["version", "plan", "bp"]):
        tab[VERSIONS[int(v)], list(PLANS)[int(p)], int(j)] = mean(g.set_index("person").groupby(["person", "rep"]).a.mean())
    for name in (*M.RULES, "guess"):
        S["a"] = err(S, name)
        for (p, j), g in S[(S.judge == 1) & S[name].notna()].groupby(["plan", "bp"]):
            tab[name, list(PLANS)[int(p)], int(j)] = mean(g.set_index("person").groupby(["person", "rep"]).a.mean())
    say = lambda a, b, p, j=0: M.say(tab[a, p, j] - tab[b, p, j], boot)
    for j, bp in ((0, "SBP"), (1, "DBP")):
        print(f"\n2. {bp}: mean error in mmHg, {len(who)} people, one value per person")
        table(["method", *PLANS], [[m, *[f"{tab[m, p, j].mean():.2f}" if (m, p, j) in tab else "-" for p in PLANS]] for m in ("guess", *M.RULES, *VERSIONS)])
        print(f"{bp}: with the signal minus without any signal")
        table(["version", *PLANS], [[m, *[say(m, VERSIONS[0], p, j) for p in PLANS]] for m in VERSIONS[1:]])

    def worse(m, q):
        """People who get more than 2 mmHg worse with method m than with rule q, and the share that chance alone would show; one repeat at a time, then the mean."""
        Z, out = A[(A.version == VERSIONS.index(m)) & (A.plan == 0) & (A.judge == 1)], []
        for r in range(REPEATS):
            z = Z[Z.rep == r].sort_values(["bp", "person", "k"])
            d = (z.a - (z[q] - z.truth).abs()).values
            n = len(d) // 2
            out.append(M.harm(np.c_[d[:n], d[n:]], np.searchsorted(who, z.person.values[:n]), np.random.default_rng(r)))
        return "{:.0%} [{:.0%}]".format(*np.mean(out, 0))

    best = min(VERSIONS[1:], key=lambda m: tab[m, "schedule", 0].mean())
    lo, hi = M.interval(tab[best, "schedule", 0] - tab[VERSIONS[0], "schedule", 0], boot)[1:]
    print(f"\n3. RULE 3: lowest error on the schedule: '{best}'. RULE 2 {'PASSES' if hi < 0 else 'fails'}: {say(best, VERSIONS[0], 'schedule')} mmHg against no signal")
    rival = min(M.RULES, key=lambda m: tab[m, "schedule", 0].mean())
    for m in (best, VERSIONS[0]):
        print(f"\n4. '{m}' on the schedule, SBP; best simple rule: '{rival}' ({tab[rival, 'schedule', 0].mean():.2f} mmHg)")
        table(["against", "difference", "people with a lower error", "people more than 2 mmHg worse, SBP or DBP [by chance]"],
              [[q, say(m, q, "schedule"), f"{np.mean(tab[m, 'schedule', 0] < tab[q, 'schedule', 0]):.0%}", worse(m, q)] for q in M.RULES])
        d1, d2 = tab[m, "schedule", 0] - tab[rival, "schedule", 0], tab[m, "schedule", 0] - tab[M.RULES[0], "schedule", 0]
        a, b = M.interval(d1, boot), M.interval(d2, boot)
        print(f"   RULE 4 {'PASSES' if a[2] < 0 and b[0] <= -.5 and b[2] < 0 else 'fails'} for '{m}'")

    print("\n5. No own reading: error of the person's average over daily life, and of the single readings, SBP / DBP")
    lines, avg = [], {}
    L = S[(S.plan == 1) & (S.home == 1)]
    Z = A[(A.plan == 1) & (A.home == 1)]
    for m in ("guess", *VERSIONS):
        for j in (0, 1):
            g = (L[L.bp == j].groupby(["person", "rep"])[["guess", "truth"]].mean() if m == "guess" else Z[(Z.bp == j) & (Z.version == VERSIONS.index(m))].groupby(["person", "rep"])[["c", "truth"]].mean())
            avg[m, j] = mean((g.iloc[:, 0] - g.iloc[:, 1]).abs())
        lines.append([m, *[f"{avg[m, j].mean():.2f}" + ("" if m == "guess" else ", " + M.say(avg[m, j] - avg["guess", j], boot)) for j in (0, 1)]])
    lines.append(["one value for everybody", *[f"{np.mean(np.abs((q := L[L.bp == j].groupby('person').truth.mean()) - q.mean())):.2f}" for j in (0, 1)]])
    table(["method", "SBP, person's average (minus simple guess)", "DBP, person's average"], lines)
    print(f"   RULE 5 {'PASSES' if M.interval(avg[best, 0] - avg['guess', 0], boot)[2] < 0 else 'fails'} for '{best}'")

    print("\n6. More about the schedule, SBP: error by the age of the last own reading, by the number of own readings, and by day and night")
    Z = A[(A.plan == 0) & (A.judge == 1) & (A.bp == 0) & A.version.isin([0, VERSIONS.index(best)])].merge(pd.DataFrame([(d["id"], k, c) for d in P for k, c in enumerate(d["clock"])], columns=["person", "k", "clock"]), on=["person", "k"])
    cells = {"under 1 h": Z.age <= 60, "1 to 2 h": (Z.age > 60) & (Z.age <= 120), "2 to 4 h": (Z.age > 120) & (Z.age < 240), "4 to 8 h": (Z.age >= 240) & (Z.age < 480), "over 8 h": Z.age >= 480, "1 own reading": Z.n == 1, "2": Z.n == 2, "3": Z.n == 3,
             "4 and more": Z.n >= 4, "day, 8 to 22 h": (Z.clock >= 8) & (Z.clock <= 22), "night": (Z.clock < 8) | (Z.clock > 22)}
    out = []
    for name, f in cells.items():
        q = Z[f]
        one = lambda s: s.groupby(q.person).mean().mean()
        v0, v1 = q.version == 0, q.version != 0
        out.append([name, str(int(v0.sum() / REPEATS)), *[f"{one((q[r] - q.truth).abs()[v0]):.1f}" for r in M.RULES], f"{one(q.a[v0]):.1f}", f"{one(q.a[v1]):.1f}", f"{one(((q.c - q.truth).abs() <= q.h)[v1].astype(float)):.0%}, {one(q.h[v1]):.0f}"])
    table(["group", "readings", *M.RULES, "method, no signal", f"method, {best}", "raw 90% range: inside, half width"], out)

    print("\n7. How much depends on who teaches: the difference between 'method' and 'last reading kept' / best simple rule in each of the repeats, SBP: " + "; ".join(
        f"{Z[(Z.rep == r) & (Z.version != 0)].assign(x=lambda z: z.a - (z[M.RULES[0]] - z.truth).abs(), y=lambda z: z.a - (z[rival] - z.truth).abs()).groupby('person')[['x', 'y']].mean().mean().round(2).tolist()}" for r in range(REPEATS)))
    H = pd.DataFrame(np.concatenate(H), columns=["rep", "fold", "bp", "version", *X.NAMES, "keep"])
    print("\n8. The 14 numbers of the worn sensor (median of the draws; SD in mmHg, times in minutes) and the start weight of the keep experts")
    show = lambda q: ", ".join(f"{n} {np.exp(q[n]) if n[0] in 'st' else q[n]:.2f}" for n in X.NAMES)
    for j, bp in ((0, "SBP"), (1, "DBP")):
        print(f"  {bp}, surgery: {show(dict(zip(X.NAMES, M.SURGERY[j])))}")
        for v in (0, VERSIONS.index(best)):
            q = H[(H.bp == j) & (H.version == v)].median()
            print(f"  {bp}, worn, {VERSIONS[v]}: {show(q)}; keep {q.keep:.2f}")
    print("  reading at the visit minus daily life at the same hour: SBP {:+.1f}, DBP {:+.1f} mmHg (mean of the folds)".format(*np.mean([e["visit"] for e in N], 0)))
    print(f"DONE {time.time() - T0:.0f} s")
