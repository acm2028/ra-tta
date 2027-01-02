"""Experiment 2, development on the 200 of Aurora-BP: does the method hold when things change? Section 10 of the plan. The networks come from 47_networks_for_change_and_final.py."""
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

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2lib as X  # noqa: E402
import exp2method as M  # noqa: E402

warnings.filterwarnings("ignore")
RULES = """RULES, written down before the networks were trained (exp2/log.md, commit 1f2a1e5; section 10 of the plan). Development people, repeats 1 and 2 of the five folds. SBP, one value per person.
A Age of the reading: one own reading at the start, judged at all later readings of daily life. B Day and night: the schedule. C Posture and arm, D Exercise: one own reading while sitting
with the arm in the lap, judged at the later readings of the first visit.
PASSED if in no row the error of the method is more than 0.5 mmHg above that of the best simple rule (the lowest of the four in this row).
ADAPTS only where the same model with fixed weights has a higher error, interval above 0.
Reported: the method without the pulse, the last reading kept, the share of readings inside the repaired 90% range, and how far pressure moved from the last own reading."""
PLANS = {"no own reading": 0, "1 at the start": 1, "2 at the start": 2, "3 at the start": 3, "5 at the start": 5, "schedule": None}                      # for the range, as in 46_range_again.py
ORDER = ["Sitting arm up", "Supine 1", "Supine 2", "Standing arm down", "Standing arm up", "Walking", "Running", "Cool down 1", "Cool down 2"]
REPEATS, FOLDS, VOLUNTEERS = [int(v) for v in os.environ.get("EXP2_SMALL", "2,5,50").split(",")]
T0, OUT = time.time(), Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_change"))
GIVEN = "EXP2_GIVEN" in os.environ                                     # one fold from 65_locked_24_hours_networks.py: for information only
COLS = ["rep", "person", "bp", "kind", "k", "clock", "age", "name", "n", "est", "fixed", "nopulse", "wide", "truth", *[f"rule{q}" for q in range(4)]]


def one(q, y, s, m, teach, learn=True):
    c, h, n = q.run(*[v for v in (y["t"], y["y"] - s, m)], teach, learn)
    return c + s, h, n


def age_of(t, teach, n):
    own = np.flatnonzero(teach)
    return np.where(n > 0, t - t[own[np.maximum(n - 1, 0)]], np.nan) if len(own) else np.full(len(t), np.nan)


def job(a):
    rep, f = a
    X.torch.set_num_threads(1)
    N = dict(np.load(FILES[a]))
    tr, te = N["train"], N["test"]
    fold = np.random.default_rng([20261230, rep]).permutation(np.arange(len(P)) % FOLDS)
    assert GIVEN or (np.random.default_rng([20261230, rep, f]).permutation(np.flatnonzero(fold != f)) == tr).all()
    T = [P[i] for i in tr]
    start, cut = M.Start(T, [d["y"] for d in T]), lambda i: N["A"][BASE[i]:BASE[i + 1]]
    own = M.Start(T, [cut(i) for i in tr])                            # the signal freed from answers and time of day
    free = {i: cut(i) - own(P[i]) for i in np.r_[tr, te]}
    rows, part = [], np.arange(VOLUNTEERS) % 5
    for j in (0, 1):
        th0 = X.torch.tensor(M.SURGERY[j], dtype=X.D64)
        lev = {i: start(P[i])[:, j] for i in np.r_[tr, te]}
        seq = lambda i, on=True: (P[i]["t"], P[i]["y"][:, j] - lev[i], free[i][:, j] if on else np.full(len(lev[i]), np.nan))
        full, dark = M.Model([seq(i) for i in tr[:VOLUNTEERS]], th0, zero=True), M.Model([seq(i, False) for i in tr[:VOLUNTEERS]], th0, zero=True)
        # the factor of the range, from volunteers who were left out, as in 46_range_again.py
        R = []
        for q in range(5):
            m = M.Model([seq(tr[i]) for i in np.flatnonzero(part != q)], th0, zero=True)
            for i in tr[:VOLUNTEERS][part == q]:
                for k in PLANS.values():
                    teach = M.schedule("Aurora-BP", P[i]["t"], P[i]["clock"], P[i]["home"], k)[0]
                    c, h, n = m.run(*seq(i), teach)
                    use = P[i]["home"] & (np.arange(len(c)) > 0)
                    R.append(np.c_[np.full(len(c), i), n, age_of(P[i]["t"], teach, n), np.abs(c + lev[i] - P[i]["y"][:, j]) / h][use])
        R = np.concatenate(R)
        wider = M.learn_range(R[:, 0], R[:, 1], R[:, 2], R[:, 3])

        def tell(kind, i, d, s, m, teach, judge, name):
            """All estimates for one series of readings of one person."""
            y = {"t": d["t"], "y": d["y"][:, j]}
            c, h, n = one(full, y, s, m, teach)
            age = age_of(d["t"], teach, n)
            est = [c, one(full, y, s, m, teach, False)[0], one(dark, y, s, np.full(len(s), np.nan), teach)[0], h * wider(n, age)]
            rows.append(np.c_[np.full((len(c), 4), (rep, i, j, kind)), np.arange(len(c)), d["clock"], age, name, n, np.array(est).T, y["y"], M.simple(y["y"], teach, start.time(d)[:, j]).T][judge])

        for i in te:
            d = P[i]
            teach = np.arange(len(d["t"])) == 0
            tell(0, i, d, lev[i], free[i][:, j], teach, d["home"], np.full(len(teach), -1))
            teach, judge = M.schedule("Aurora-BP", d["t"], d["clock"], d["home"])
            tell(1, i, d, lev[i], free[i][:, j], teach, judge, np.full(len(teach), -1))
            v = V[i]
            k = np.flatnonzero(v["phase"] == "initial")
            lap = k[v["name"][k] == "Sitting arm lap"]
            if len(lap):
                k = np.r_[lap[0], k[v["t"][k] > v["t"][lap[0]]]]
                w = {"t": v["t"][k] - v["t"][k[0]], "clock": v["clock"][k], "home": np.zeros(len(k), bool), "y": v["y"][k], "answers": d["answers"]}
                name = np.array([ORDER.index(q) if q in ORDER else -1 for q in v["name"][k]])
                tell(2, i, w, start(w)[:, j], (N["visits"][VBASE[i]:VBASE[i + 1]][k] - own(w))[:, j], np.arange(len(k)) == 0, name >= 0, name)
    return np.concatenate(rows)


DEV = os.environ.get("EXP2_DEV") or glob.glob(f"/kaggle/input/**/{'exp2_locked_networks' if GIVEN else 'exp2_worn'}/dev.npz", recursive=True)[0]
P, D = M.worn(DEV), dict(np.load(DEV))
BASE = np.r_[0, np.cumsum([len(d["t"]) for d in P])]
V = []                                                                # every reading of both study visits, in the order of 47_networks_for_change_and_final.py
for d in P:
    k = np.flatnonzero((D["person"] == d["id"]) & (D["phase"] != "ambulatory"))
    k = k[np.argsort(D["t"][k], kind="stable")]
    V.append({"t": D["t"][k], "clock": D["clock"][k], "y": D["y"][k].astype(float), "name": D["name"][k], "phase": D["phase"][k]})
VBASE = np.r_[0, np.cumsum([len(d["t"]) for d in V])]
FILES = {tuple(map(int, re.search(r"r(\d+)_f(\d+)\.npz$", v).groups())): v for v in glob.glob((os.environ.get("EXP2_NETWORKS") or f"/kaggle/input/**/{'exp2_locked_networks' if GIVEN else 'exp2_change_final'}") + "/r*_f*.npz", recursive=True)}


def table(head, lines):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for v in lines:
        print("| " + " | ".join(v) + " |")


if __name__ == "__main__":
    print(("LOCKED PEOPLE, FOR INFORMATION ONLY. The rules below were those of the development; here they decide nothing.\n" if GIVEN else "") + RULES + "\n", flush=True)
    A = []
    jobs = [(r, f) for r in range(REPEATS) for f in range(FOLDS)]
    assert set(jobs) <= set(FILES), "networks are missing"
    with get_context("fork").Pool(int(os.environ.get("EXP2_CORES", os.cpu_count()))) as pool:
        for k, a in enumerate(pool.imap_unordered(job, jobs)):
            A.append(a)
            print(f"  {k + 1} of {len(jobs)} folds done, {time.time() - T0:.0f} s", flush=True)
    A = pd.DataFrame(np.concatenate(A), columns=COLS)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "change.npz", A=A.values.astype("f4"), names=" ".join(COLS))
    h, day = A.age / 60, A.clock
    at = lambda *names: (A.kind == 2) & A.name.isin([ORDER.index(n) for n in names])
    ROWS = [("A. one reading, under 4 hours old", (A.kind == 0) & (h < 4)), ("4 to 8 hours", (A.kind == 0) & (h >= 4) & (h < 8)), ("8 to 12 hours", (A.kind == 0) & (h >= 8) & (h < 12)), ("12 to 18 hours", (A.kind == 0) & (h >= 12) & (h < 18)), ("over 18 hours", (A.kind == 0) & (h >= 18)),
            ("B. schedule, day (8 to 22 h)", (A.kind == 1) & (day >= 8) & (day < 22)), ("night (0 to 6 h)", (A.kind == 1) & (day < 6)), ("early morning (6 to 8 h)", (A.kind == 1) & (day >= 6) & (day < 8)),
            ("C. sitting, arm with the sensor held up", at("Sitting arm up")), ("lying", at("Supine 1", "Supine 2")), ("standing, arm down", at("Standing arm down")), ("standing, arm with the sensor held up", at("Standing arm up")),
            ("D. walking", at("Walking")), ("running", at("Running")), ("cool down 1", at("Cool down 1")), ("cool down 2", at("Cool down 2"))]
    verdict = {}
    for j, bp in ((0, "SBP"), (1, "DBP")):
        lines = []
        for title, f in ROWS:
            q = A[f & (A.bp == j)]
            if q.person.nunique() < 10:
                continue
            e = {c: (q[c] - q.truth).abs().groupby(q.person).mean() for c in ("est", "fixed", "nopulse", "rule0", "rule1", "rule2", "rule3")}
            who = e["est"].index
            boot = M.redraws(np.random.default_rng(20261230), len(who))
            e = {c: v.reindex(who).values for c, v in e.items()}
            best = min(range(4), key=lambda r: e[f"rule{r}"].mean())
            gap, adapt = M.interval(e["est"] - e[f"rule{best}"], boot), M.interval(e["fixed"] - e["est"], boot)
            moved, inside = (q.truth - q.rule0).groupby(q.person).mean(), ((q.est - q.truth).abs() <= q.wide).astype(float).groupby(q.person).mean()
            if j == 0:
                verdict[title] = (gap, adapt)
            lines.append([title, f"{len(who)}, {len(q) / REPEATS:.0f}", f"{moved.mean():+.1f}", f"{e['est'].mean():.1f}", f"{e[f'rule{best}'].mean():.1f} ({M.RULES[best]})", "{:+.2f} ({:+.2f} to {:+.2f})".format(*gap), f"{e['rule0'].mean():.1f}",
                          "{:+.2f} ({:+.2f} to {:+.2f})".format(*adapt), M.say(e["nopulse"] - e["est"], boot), f"{inside.mean():.0%}"])
        print(f"\n{bp}, mean error in mmHg")
        table(["change", "people, readings", "pressure moved by", "the method", "best simple rule", "the method minus the best simple rule (95% interval)", "last reading kept", "fixed weights minus the method", "without the pulse minus the method", "inside the 90% range"], lines)
    bad = [t for t, (g, _) in verdict.items() if g[0] > .5]
    print(f"\nRULE: {'PASSED: in no row more than 0.5 mmHg above the best simple rule' if not bad else 'NOT passed: ' + '; '.join(bad)}; highest row {max(g[0] for g, _ in verdict.values()):+.2f} mmHg")
    print("ADAPTS (fixed weights are worse, interval above 0) in: " + ("; ".join(t for t, (_, a) in verdict.items() if a[1] > 0) or "no row"))
    print(f"DONE {time.time() - T0:.0f} s")
