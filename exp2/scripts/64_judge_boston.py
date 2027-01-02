"""Experiment 2, main question 1: in intensive care, with about one cuff reading an hour. Judges the file(s) of 63_boston_data.py.

EXP2_WHO=used (the default) is the rehearsal on the 399 patients of step J, who are already used: they were part of the development, so the numbers prove nothing. EXP2_WHO=locked judges the
never-used patients, once, and needs the address of the public registration and the second yes. EXP2_PLACE=Seoul judges the surgery patients of 66_seoul_data.py in the same way, with one own
reading every 15 minutes: a supporting group without a rule."""
import glob
import hashlib
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2final as Z  # noqa: E402
import exp2lib as X  # noqa: E402
import exp2method as M  # noqa: E402
import exp2report as T  # noqa: E402

warnings.filterwarnings("ignore")
RULES = """MAIN QUESTION 1 (plan, sections 2, 6 and 11). "Yes" needs all three, systolic, one value per person:
1 a lower error than the best simple rule, 'mean of the last three', with an interval below 0;
2 an error at least 0.5 mmHg lower than with the last reading kept, with an interval below 0;
3 people who get more than 2 mmHg worse than with the last reading kept: at most 5 points more than chance alone would give.
The first 50 people of the drawn order who count teach the place (average, 14 numbers, start weights, range) and are never judged. The method starts from the numbers of the surgery patients.
The level of the interval (98.333, 97.5 or 95%) follows from Holm's correction over the three main questions."""
PLACE = os.environ.get("EXP2_PLACE", "Boston")
WHO, T0, OUT = os.environ.get("EXP2_WHO", "used"), time.time(), Path(os.environ.get("EXP2_OUT", f"/kaggle/working/exp2_{PLACE.lower()}_judged"))
TEACH, BEST = int(os.environ.get("EXP2_TEACH", 50)), Z.BEST["Boston"]
if PLACE == "Seoul":                                                  # pressure moves fast and the cuff is frequent: the volunteers teach the range with the schedule of this place
    RULES = """SUPPORTING GROUP (plan, sections 5, 6 and 11), no rule: surgery in Seoul, arm cuff about every 2.5 to 5 minutes. The first valid reading teaches, then always the next one at least 15 minutes
after the last teaching reading; every valid reading from the second on judges. The first 50 people of the drawn order who count teach the place and are never judged. The three rules of main
question 1 are printed for information only."""
    Z.cases = lambda place, d: [M.schedule("Seoul", d["t"] - d["t"][0], None, None, k)[0] for k in (*Z.FEW, None)]
    T.AGES = [(0, 5, "under 5 min"), (5, 10, "5 to 10 min"), (10, 15, "10 to 15 min"), (15, 30, "15 to 30 min"), (30, 60, "30 to 60 min"), (60, 120, "1 to 2 h"), (120, 1e9, "over 2 h")]
say = lambda *a: print(f"[{time.time() - T0:5.0f} s]", *a, flush=True)
size = lambda est, d, judge: Z.person_errors(est, d["y"], judge)


def mixed(d, s, m, teach, gain, k):
    """The two learning rivals of the hospital groups: start level + gain x signal + the average rest of the own readings, pulled to 0 as if k more readings had shown no rest. gain 0: no signal."""
    x = np.nan_to_num(m) * gain
    r, out, own = d["y"] - s - x, s + x, []
    for i in range(len(x)):
        if own:
            out[i] += r[own].sum(0) / (len(own) + k)
        if teach[i]:
            own.append(i)
    return out


def people(files):
    P = []
    for f in files:
        D = np.load(f)
        off = np.r_[0, np.cumsum(D["n"])]
        for i, (a, b) in enumerate(zip(off[:-1], off[1:])):
            m = D["m"][a:b].astype(float)
            P.append({"place": int(D["drawn"][i]) if "drawn" in D else len(P), "t": D["t"][a:b].astype(float) - float(D["t"][a]), "y": D["y"][a:b].astype(float), "runs": m if m.ndim == 3 else np.repeat(m[:, None], 3, 1), "art": D["art"][a:b].astype(float)})
    return sorted(P, key=lambda d: d["place"])


if __name__ == "__main__":
    print(RULES + "\n", flush=True)
    if WHO == "locked":
        Z.unlocked(f"{PLACE}, never-used people")
    else:
        print("REHEARSAL on used patients. The numbers prove nothing.\n", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(os.environ.get("EXP2_PEOPLE") or ("/kaggle/input/**/exp2_fresh_icu_ppg/people.npz" if WHO != "locked" and PLACE == "Boston" else f"/kaggle/input/**/exp2_{PLACE.lower()}/people_*.npz"), recursive=True))
    if WHO == "locked" and (not files or len(files) != int(files[0].rsplit("_", 1)[1].split(".")[0])):
        raise SystemExit("not every part of the data is there")
    P = people(files)
    value = lambda d, k=slice(None): d["runs"][:, k].mean(1) if isinstance(k, slice) else d["runs"][:, k]
    V, Q = [value(d) for d in P[:TEACH]], P[TEACH:]
    U = [value(d) for d in Q]
    settle = lambda who, values: Z.settle("Boston", who, values, np.arange(len(who)), level=False)
    frozen = settle(P[:TEACH], V)
    print(f"{len(files)} file(s), {len(P)} people who count: {TEACH} teach, {len(Q)} are judged\nfrozen numbers of this group, learned from the {TEACH}: {Z.write(OUT / f'frozen_{PLACE.lower()}.npz', frozen)}")
    F = Z.Frozen(frozen)
    plan = [M.schedule(PLACE, d["t"]) for d in Q]
    print(f"fingerprint of the teaching and judging readings, schedule: {M.fingerprint(plan)}")
    stored = [F.run(d, v, teach) for d, v, (teach, _) in zip(Q, U, plan)]
    np.savez_compressed(OUT / "estimates.npz", n=np.array([len(d["t"]) for d in Q]), estimate=np.concatenate([s[0] for s in stored]), half=np.concatenate([s[1] for s in stored]), shown=np.concatenate([s[3] for s in stored]))
    print(f"every estimate is stored before the first error is calculated: {hashlib.sha256((OUT / 'estimates.npz').read_bytes()).hexdigest()}", flush=True)
    rows, S = [], [F.simple(d, teach) for d, (teach, _) in zip(Q, plan)]
    for d, (teach, judge), (est, *_), s in zip(Q, plan, stored, S):
        rows.append({"m": size(est, d, judge), "r": np.array([size(v, d, judge) for v in s]), "d": (np.abs(est - d["y"]) - np.abs(s[0] - d["y"]))[judge]})
    print(f"\n{'MAIN QUESTION 1' if PLACE == 'Boston' else 'SUPPORTING GROUP'}, {len(rows)} people, {sum(j.sum() for _, j in plan)} judged readings, {np.mean([t.sum() for t, _ in plan]):.1f} own readings per person")
    Z.answers(rows, BEST, np.random.default_rng(20261230))

    # everything below supports the answer and has no rule
    boot, main = M.redraws(np.random.default_rng(20261230), len(Q)), np.array([r["m"] for r in rows])
    say("tables")
    A = T.moments(F, Q, U, PLACE)
    A.to_csv(OUT / "moments.csv.gz", index=False)
    usual = np.array([d["y"][:, 0].mean() for d in Q])
    T.report(A, list(T.CASES), BEST, groups={"usual pressure below 100": usual < 100, "100 to 120": (usual >= 100) & (usual < 120), "120 to 130": (usual >= 120) & (usual < 130), "130 and higher": usual >= 130})

    print("\nOther versions on the schedule: mean error in mmHg, one value per person; in brackets: minus the method (95% interval)")
    kept = np.array([r["r"][0, 0] for r in rows])
    worse = lambda e: f"{(e[:, 0] - kept > 2).mean():.1%}"
    lines = [["the method", f"{main[:, 0].mean():.2f}", f"{main[:, 1].mean():.2f}", worse(main)]]

    def add(name, G, values):
        tell = G if callable(G) else lambda d, v, teach: G.run(d, v, teach)[0]
        e = np.array([size(tell(d, v, teach), d, judge) for d, v, (teach, judge) in zip(Q, values, plan)])
        lines.append([name, *(f"{e[:, j].mean():.2f} ({M.say(e[:, j] - main[:, j], boot)})" for j in (0, 1)), worse(e)])

    def experts(kind):                                                # the same 14 numbers, other experts
        G = Z.Frozen(frozen)
        G.models = [M.Model([(d["t"] - d["t"][0], d["y"][:, j], v[:, j]) for d, v in zip(P[:TEACH], V)], None, th=F.models[j].th, experts=kind) for j in (0, 1)]
        return G

    for k in range(3):
        add(f"training run {k + 1} of the network alone", F, [value(d, k) for d in Q])
    nothing = lambda who: [np.full((len(d["t"]), 2), np.nan) for d in who]
    add("without the pulse signal", Z.Frozen(settle(P[:TEACH], nothing(P[:TEACH]))), nothing(Q))
    seen_only = lambda d, teach: np.where(teach[:, None], d["y"], 0.)
    add("without personal weights", lambda d, v, teach: np.stack([F.models[j].run(d["t"] - d["t"][0], seen_only(d, teach)[:, j], v[:, j], teach, learn=False)[0] for j in (0, 1)], 1), U)
    add("without the 12 keep experts", experts("moving"), U)
    add("one expert, one trust for everybody", experts("one"), U)
    for n in (10, 25):
        if n < TEACH:
            add(f"{n} volunteers instead of {TEACH}", Z.Frozen(settle(P[:n], V[:n])), U)
    old = {**frozen}                                                  # nobody of the new place teaches: the numbers of the surgery patients, all experts equal
    for j in (0, 1):
        q = M.Model([], None, th=X.torch.tensor(M.SURGERY[j], dtype=X.D64))
        old |= {f"numbers_{j}": q.th.numpy(), f"shares_{j}": q.pi, f"averages_{j}": np.asarray(q.mu, float) if np.any(q.mu) else np.array(M.SURGERY[j][:2], float)}
    add("nobody of the new place teaches (numbers of the surgery patients)", Z.Frozen(old), U)
    # two learning rivals with the same signal and readings; their settings are chosen on the volunteers
    level, usual_m = F.guess(Q[0])[0], np.array([F.models[j].mu[1] for j in (0, 1)])
    first = [(d, v, *M.schedule(PLACE, d["t"])) for d, v in zip(P[:TEACH], V)]
    slope = [sum(np.nanmean((v[:, j] - np.nanmean(v[:, j])) * (d["y"][:, j] - d["y"][:, j].mean())) for d, v, *_ in first if np.isfinite(v[:, j]).any())
             / sum(np.nanmean((v[:, j] - np.nanmean(v[:, j])) ** 2) for d, v, *_ in first if np.isfinite(v[:, j]).any()) for j in (0, 1)]
    for name, gains in (("own average pulled to the start level", (0.,)), ("linear mixed model with the signal", (.5, .75, 1., 1.25))):
        best = []
        for j in (0, 1):                                              # one setting for each pressure
            tries = {(c, k): np.mean([size(mixed(d, level, v - usual_m, teach, c * np.array(slope), k), d, judge)[j] for d, v, teach, judge in first if judge.any()]) for c in gains for k in (.25, .5, 1, 2, 4)}
            best.append(min(tries, key=tries.get))
        add(name, lambda d, v, teach, b=best: np.stack([mixed(d, level, v - usual_m, teach, b[j][0] * np.array(slope), b[j][1])[:, j] for j in (0, 1)], 1), U)
    T.table(["version", "SBP", "DBP", "people more than 2 mmHg worse than with the last reading kept (SBP)"], lines)

    seen = [i for i, d in enumerate(Q) if (np.isfinite(d["art"]).all(1) & plan[i][1]).sum() >= 3]
    print(f"\nThe arterial line as a second judge, the same stored estimates: {len(seen)} people with a line at three or more judged readings")
    if len(seen) >= 20:
        b, lines, cuff = M.redraws(np.random.default_rng(1), len(seen)), [], []
        far = lambda e, i: np.abs(e - Q[i]["art"])[np.isfinite(Q[i]["art"]).all(1) & plan[i][1]].mean(0)
        ways = {T.METHOD: lambda i: stored[i][0], T.KEPT: lambda i: S[i][0], BEST: lambda i: S[i][M.RULES.index(BEST)], "the cuff reading of the same moment": lambda i: Q[i]["y"]}
        e = {w: np.array([far(f(i), i) for i in seen]) for w, f in ways.items()}
        T.table(["", "SBP", "DBP"], [[w, *(f"{v[:, j].mean():.2f}" + ("" if w == T.METHOD else f" ({M.say(v[:, j] - e[T.METHOD][:, j], b)})") for j in (0, 1))] for w, v in e.items()])
    say("DONE")
