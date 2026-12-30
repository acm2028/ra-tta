"""Experiment 2: rehearsal of the locked tests on development people. The frozen form of the method (lib/exp2final.py) must repeat the development numbers, look at nothing that comes later, and
answer the three main questions with the same report that the locked run will print. Nobody locked is read."""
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
import exp2final as Z  # noqa: E402
import exp2lib as X  # noqa: E402
import exp2method as M  # noqa: E402

warnings.filterwarnings("ignore")
RULES = """RULES, written down before the run (plan, section 12, week 4). The rehearsal passes if
1 the frozen form, written to a file and read again, gives the errors of 45_comparison_again.py and the ranges of 46_range_again.py for every person (largest difference below 0.001 mmHg);
2 nothing changes before a moment when everything after it is changed, and nothing changes at all when a reading is changed that the schedule withholds (exactly 0).
If it fails, the error is found first. Printed as well: the report of the three main questions, here on development people, for whom it proves nothing."""
PLANS = {"schedule": None, "1 at the start": 1, "3 at the start": 3, "no own reading": 0}
REPEATS, FOLDS, VOLUNTEERS = [int(v) for v in os.environ.get("EXP2_SMALL", "4,5,50").split(",")]
T0, OUT = time.time(), Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_rehearsal"))
one = lambda env, pat: os.environ.get(env) or glob.glob(pat, recursive=True)[0]


def look_ahead(F, d, value, teach, rng):
    """Largest change of what was said before a moment when all later readings and pulses are others, and largest change anywhere when withheld readings are others."""
    a = F.run(d, value, teach)
    c = int(rng.integers(1, len(teach)))
    y, v = d["y"].copy(), value.copy()
    y[c:] += rng.normal(0, 40, y[c:].shape); v[c + 1:] = rng.normal(0, 40, v[c + 1:].shape)                         # the pulse of moment c itself is known at c, its cuff reading is not
    b = F.run({**d, "y": y}, v, teach)
    y = d["y"].copy()
    y[~teach] += 50
    e = F.run({**d, "y": y}, value, teach)
    return max(np.abs(a[k][:c + 1] - b[k][:c + 1]).max() for k in (0, 1)), max(np.abs(a[k] - e[k]).max() for k in (0, 1))


def worn(a):
    """One fold of the worn sensor: everything is learned from the training people, frozen, read again, and used on the tested people."""
    rep, f = a
    X.torch.set_num_threads(1)
    N = dict(np.load(FILES[a]))
    tr, te, rng = N["train"], N["test"], np.random.default_rng([50, rep, f])
    cut, rest = lambda i: N["A"][BASE[i]:BASE[i + 1]], lambda i: N["rest"][RBASE[i]:RBASE[i + 1]]
    path = OUT / f"frozen_r{rep}_f{f}.npz"
    sha = Z.write(path, Z.settle("Aurora-BP", [P[i] for i in tr], [cut(i) for i in tr], np.arange(VOLUNTEERS)))
    F, errors, ranges, main, ahead = Z.Frozen(Z.read(path, sha)), [], [], [], []
    for i in te:
        d = P[i]
        for p, k in PLANS.items():
            teach, judge = M.schedule("Aurora-BP", d["t"], d["clock"], d["home"], k)
            if not judge.any():
                continue
            est, half, n, show = F.run(d, cut(i), teach)
            simple = F.simple(d, teach)
            for j in (0, 1):
                errors.append((rep, i, "the method", p, j, np.abs(est - d["y"])[judge, j].mean()))
                if k != 0:
                    errors += [(rep, i, name, p, j, np.abs(simple[q, :, j] - d["y"][:, j])[judge].mean()) for q, name in enumerate(M.RULES)]
            if k is None:
                ranges += [(rep, i, j, q, half[q, j]) for j in (0, 1) for q in np.flatnonzero(judge)]
                main.append({"person": i, "m": Z.person_errors(est, d["y"], judge), "r": np.array([Z.person_errors(v, d["y"], judge) for v in simple]), "d": (np.abs(est - d["y"]) - np.abs(simple[0] - d["y"]))[judge],
                             "shown": show[judge].mean(), "inside": (np.abs(est - d["y"]) <= half)[judge].mean(0)})
                ahead.append(look_ahead(F, d, cut(i), teach, rng))
    # main question 3, as it will be done in the two-visit group: 50 people teach start level, 14 numbers and range from readings at rest
    who = [i for i in tr if len(R[i]["t"]) >= 3][:VOLUNTEERS]
    G, third = Z.Frozen(Z.settle("two visits", [R[i] for i in who], [rest(i) for i in who], np.arange(len(who)))), []
    for i in te:
        if len(R[i]["t"]) >= 3:
            est, half, _, _ = G.run(R[i], rest(i), np.zeros(len(R[i]["t"]), bool))
            third.append((i, *np.abs((est - R[i]["y"]).mean(0)), *np.abs((G.guess(R[i]) - R[i]["y"]).mean(0)), *(np.abs(est - R[i]["y"]) <= half).mean(0)))
    path.unlink()
    return a, errors, ranges, main, ahead, third


def hospital(a):
    """One fold of the intensive care patients who are already used, as main question 1 will be done in Boston."""
    tag, f = a
    X.torch.set_num_threads(1)
    Q = ICU[tag]
    fold = np.random.default_rng([20261230, 0]).permutation(np.arange(len(Q)) % 4)
    tr = np.random.default_rng([20261230, 0, f]).permutation(np.flatnonzero(fold != f))[:VOLUNTEERS]                 # the folds of 36_experts_in_icu.py
    F, main, ahead, rng = Z.Frozen(Z.settle("Boston", [Q[i] for i in tr], [Q[i]["m"] for i in tr], np.arange(len(tr)), level=False)), [], [], np.random.default_rng([51, f])
    for i in np.flatnonzero(fold == f):
        d = Q[i]
        teach, judge = M.schedule("Boston", d["t"] - d["t"][0])
        est, half, n, show = F.run(d, d["m"], teach)
        simple = F.simple(d, teach)
        main.append({"person": i, "m": Z.person_errors(est, d["y"], judge), "r": np.array([Z.person_errors(v, d["y"], judge) for v in simple]), "d": (np.abs(est - d["y"]) - np.abs(simple[0] - d["y"]))[judge], "shown": show[judge].mean(),
                     "inside": (np.abs(est - d["y"]) <= half)[judge].mean(0)})
        ahead.append(look_ahead(F, d, d["m"], teach, rng))
    return a, main, ahead


DEV = one("EXP2_DEV", "/kaggle/input/**/exp2_worn/dev.npz")
P, D, R = M.worn(DEV), dict(np.load(DEV)), []
for d in P:                                                           # the readings at rest of both visits, as in 44_networks_all_repeats.py
    k = np.flatnonzero((D["person"] == d["id"]) & np.isin(D["name"], ["Sitting arm down", "Sitting arm lap", "Sitting arm up", "Supine 1", "Supine 2"]) & (D["phase"] != "ambulatory"))
    k = k[np.argsort(D["t"][k], kind="stable")]
    R.append({"t": D["t"][k], "clock": D["clock"][k], "home": np.zeros(len(k), bool), "y": D["y"][k].astype(float), "answers": d["answers"]})
BASE, RBASE = (np.r_[0, np.cumsum([len(d["t"]) for d in v])] for v in (P, R))
FILES = {tuple(map(int, re.search(r"r(\d+)_f(\d+)\.npz$", v).groups())): v for v in glob.glob((os.environ.get("EXP2_NETWORKS") or "/kaggle/input/**/exp2_networks2") + "/r*_f*.npz", recursive=True)}


def people(path):
    D = np.load(path)
    off = np.r_[0, np.cumsum(D["n"])]
    return [{k: D[k][a:b].astype(float) for k in ("t", "y", "m")} for a, b in zip(off[:-1], off[1:])]


ICU = {tag: people(one(env, pat)) for tag, env, pat in (("376 people (step E)", "EXP2_OLD", "/kaggle/input/**/exp2_real_icu/people.npz"), ("399 people (step J), PPG alone", "EXP2_ALONE", "/kaggle/input/**/exp2_fresh_icu_ppg/people.npz"))}

if __name__ == "__main__":
    print(RULES + "\n", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    jobs, E, H, main, ahead, third = [(r, f) for r in range(REPEATS) for f in range(FOLDS)], [], [], [], [], []
    with get_context("fork").Pool(int(os.environ.get("EXP2_CORES", os.cpu_count()))) as pool:
        for k, (a, e, h, m, l, t) in enumerate(pool.imap_unordered(worn, jobs)):
            E += e; H += h; ahead += l
            if a[0] == 0:
                main += m; third += t
            print(f"  worn sensor: {k + 1} of {len(jobs)} folds done, {time.time() - T0:.0f} s", flush=True)
        icu = {tag: [] for tag in ICU}
        for a, m, l in pool.imap_unordered(hospital, [(tag, f) for tag in ICU for f in range(4)]):
            icu[a[0]] += m; ahead += l
    # 1. the numbers of the development scripts
    E = pd.DataFrame(E, columns=["rep", "person", "method", "plan", "bp", "new"])
    old = pd.read_csv(one("EXP2_COMPARISON", "/kaggle/input/**/exp2_comparison/comparison.csv.gz"))
    both = E.merge(old, on=["rep", "person", "method", "plan", "bp"], how="left")
    gap = (both.new - both.error).abs()
    print(f"\n1. errors of {both.person.nunique()} people, {len(both)} numbers: largest difference from 45_comparison_again.py {gap.max():.6f} mmHg, {gap.isna().sum()} not found there")
    W = np.load(one("EXP2_RANGE", "/kaggle/input/**/exp2_range_again/range_again.npz"))
    W = pd.DataFrame(W["A"], columns=str(W["names"]).split(" "))
    W = W[W.plan == 5]                                                # the schedule
    H = pd.DataFrame(H, columns=["rep", "person", "bp", "k", "new"]).merge(W[["rep", "person", "bp", "k", "wide"]], on=["rep", "person", "bp", "k"], how="left")
    H["person"] = H.person.astype(int)
    far = (H.new - H.wide).abs()
    print(f"   half widths of the range, {len(H)} numbers: largest difference from 46_range_again.py {far.max():.6f} mmHg, {far.isna().sum()} not found there")
    l = np.array(ahead)
    print(f"2. look ahead, {len(l)} people: largest change before a moment {l[:, 0].max():.1e} mmHg, after a change of withheld readings {l[:, 1].max():.1e} mmHg")
    ok = gap.max() < 1e-3 and not gap.isna().any() and far.max() < 1e-3 and not far.isna().any() and l.max() == 0
    print(f"RULES 1 AND 2: the rehearsal {'PASSES' if ok else 'FAILS'}")
    # 3. the report of the main questions
    more = lambda rows: f"  inside the 90% range: SBP {np.mean([v['inside'][0] for v in rows]):.1%}, DBP {np.mean([v['inside'][1] for v in rows]):.1%}; a number is shown at {np.mean([v['shown'] for v in rows]):.0%} of the moments"
    for tag, rows in icu.items():
        print(f"\n3. Report of main question 1, REHEARSAL on used patients: {tag}, {len(rows)} judged")
        Z.answers(rows, Z.BEST["Boston"], np.random.default_rng(20261230))
        print(more(rows))
    print(f"\n3. Report of main question 2, REHEARSAL on development people: {len(main)} judged")
    Z.answers(main, Z.BEST["Aurora-BP"], np.random.default_rng(20261230))
    print(more(main))
    t = np.array(third)
    boot = M.redraws(np.random.default_rng(20261230), len(t))
    print(f"\n3. Report of main question 3, REHEARSAL at rest in both visits: {len(t)} judged; error of the person's average, method against simple guess: SBP {t[:, 1].mean():.2f} against {t[:, 3].mean():.2f}: "
          + "; ".join("{:g}% interval {:+.2f} ({:+.2f} to {:+.2f})".format(q, *M.interval(t[:, 1] - t[:, 3], boot, q)) for q in (95., 97.5, 98.333)) + f"; DBP {t[:, 2].mean():.2f} against {t[:, 4].mean():.2f} ({M.say(t[:, 2] - t[:, 4], boot)}); inside the range {t[:, 5].mean():.1%} and {t[:, 6].mean():.1%}")
    print(f"  spread of the gain between people (SD): {np.std(t[:, 1] - t[:, 3], ddof=1):.2f} mmHg")
    print(f"DONE {time.time() - T0:.0f} s")
