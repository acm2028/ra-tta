"""Experiment 2, AFTER THE ANSWERS, exploratory (not registered; rules in exp2/log.md, 1 January 2027, 23:39): three things that a reader will ask for.

A. OFFSET CALIBRATION in hospital: the last own reading plus what the value of the network has moved since then; without a pulse the reading is kept. On the worn sensor this was one of the registered
   supporting comparisons ("whole network, last offset", 45_comparison_again.py). Here the same rule for the 2,632 judged patients of question 1 and the 2,287 judged surgery patients, with the same own
   readings. Nothing is learned or tuned.
B. CHANGES INSIDE A PERSON: does the estimate go up and down with the cuff? Correlation of estimate and reading over the judged moments of a person; average over the people with at least ten judged
   readings for whom it can be calculated for every method. The model, the best simple rule, the last reading kept, in all three groups with own readings.
C. SIZE AND SPEED: number of weights, and the time of one estimate on one core of a processor.

The model does not run again for A and B: its stored estimates are read. One value per person. Totals only."""
import glob
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2final as Z  # noqa: E402
import exp2lib as X  # noqa: E402
import exp2method as M  # noqa: E402

warnings.filterwarnings("ignore")
IN, T0, TEACH, BEST = os.environ.get("EXP2_IN", "/kaggle/input"), time.time(), {"Boston": 50, "Seoul": int(os.environ.get("EXP2_TEACH", 50))}, ["last reading kept", "mean of the last three", "own average", "own average and time of day"]
find = lambda pat: sorted(glob.glob(f"{IN}/**/{pat}", recursive=True))
say = lambda *a: print(f"[{time.time() - T0:5.0f} s]", *a, flush=True)
MODEL, OFFSET = "the model", "offset calibration"


def offset(y, teach, v):
    """The last own reading plus what the signal has moved since then; without a pulse the reading is kept. The rule of 45_comparison_again.py."""
    out, own = np.full(len(y), np.nan), np.flatnonzero(teach)
    for i in range(len(y)):
        o = own[own < i]
        if len(o):
            move = v[i] - v[o[-1]]
            out[i] = y[o[-1]] + (move if np.isfinite(move) else 0)
    return out


def hospital(data, judged, place):
    """The judged people of a hospital in the drawn order, with the stored estimates: [(y, teach, judge, {method: estimates (moments, 2)})]."""
    P = []
    for f in find(data):
        D = np.load(f)
        off = np.r_[0, np.cumsum(D["n"])]
        P += [(int(D["drawn"][i]), D["t"][a:b].astype(float), D["y"][a:b].astype(float), D["m"][a:b].astype(float).mean(1)) for i, (a, b) in enumerate(zip(off[:-1], off[1:]))]
    P = [v[1:] for v in sorted(P, key=lambda v: v[0])][TEACH[place]:]
    old = np.load(find(f"{judged}/estimates.npz")[0])
    assert old["n"].tolist() == [len(t) for t, *_ in P]
    out = []
    for (t, y, m), e in zip(P, np.split(old["estimate"], np.cumsum(old["n"])[:-1])):
        teach, judge = M.schedule(place, t - t[0])
        rules = np.stack([M.simple(y[:, j], teach, np.zeros(len(t))) for j in (0, 1)], 2)
        out.append((y, teach, judge, {MODEL: e, **{n: rules[k] for k, n in enumerate(BEST[:3])}, OFFSET: np.stack([offset(y[:, j], teach, m[:, j]) for j in (0, 1)], 1)}))
    return out


def wearers():
    """The judged people of question 2, as in 61_locked_24_hours.py; stored estimates of the schedule."""
    D, old, F = np.load(find("exp2_24_hours/people.npz")[0]), np.load(find("exp2_24_hours/estimates.npz")[0]), Z.Frozen(dict(np.load(find("exp2_frozen/frozen_worn.npz")[0])))
    at = {v: i for i, v in enumerate(("Sitting arm lap", "Sitting arm up", "Sitting arm down"))}
    home_all, out, off = D["phase"] == "ambulatory", [], 0
    for i in range(len(D["pid"])):
        k = np.flatnonzero(D["person"] == i)
        life = k[home_all[k]]
        if len(life) < 8:
            continue
        begin = [v for v in k if D["phase"][v] == "initial" and D["name"][v] in at]
        k = np.r_[min(begin, key=lambda v: (at[D["name"][v]], D["t"][v])), life] if begin else life
        k = k[np.argsort(D["t"][k], kind="stable")].astype(int)
        d = {"t": D["t"][k], "y": D["y"][k].astype(float), "clock": D["clock"][k], "home": home_all[k], "answers": D["answers"][i]}
        teach, judge = M.schedule("Aurora-BP", d["t"] - d["t"][0], d["clock"], d["home"])
        rules = F.simple(d, teach)
        out.append((d["y"], teach, judge, {MODEL: old["schedule, estimate"][off:off + len(k)], **{n: rules[q] for q, n in enumerate(BEST)}}))
        off += len(k)
    assert off == len(old["person"])
    return out


def interval(d, rng, n=10000):
    d = np.asarray(d, float)
    m = np.concatenate([d[rng.integers(0, len(d), (1000, len(d)))].mean(1) for _ in range(n // 1000)])
    return f"{d.mean():+.2f} ({np.percentile(m, 2.5):+.2f} to {np.percentile(m, 97.5):+.2f})"


def report(title, P, best, known):
    rng = np.random.default_rng(20270101)
    names = [n for n in P[0][3]]
    err = {n: np.array([np.abs(e[n] - y)[judge].mean(0) for y, _, judge, e in P]) for n in names}
    kept = err[BEST[0]][:, 0]
    found = [err[MODEL][:, 0].mean(), err[best][:, 0].mean(), kept.mean(), 100 * np.mean(err[MODEL][:, 0] - kept > 2)]
    print(f"\n{title}: {len(P)} people, {sum(j.sum() for _, _, j, _ in P)} judged readings. Model, {best}, last reading kept, harmed: {found[0]:.2f}, {found[1]:.2f}, {found[2]:.2f} mmHg, {found[3]:.1f}% - "
          + ("the printed numbers of the locked run" if np.allclose([round(found[0], 2), round(found[1], 2), round(found[2], 2), round(found[3], 1)], known, atol=.0051) else f"NOT the printed numbers {known}"))
    print("| method | SBP | minus the model (95% interval) | DBP | minus the model | more than 2 mmHg worse than with the last reading kept (SBP) | minus the last reading kept (SBP) |\n|---|---|---|---|---|---|---|")
    for n in names:
        a = err[n]
        print(f"| {n} | {a[:, 0].mean():.2f} | {interval(a[:, 0] - err[MODEL][:, 0], rng) if n != MODEL else ''} | {a[:, 1].mean():.2f} | {interval(a[:, 1] - err[MODEL][:, 1], rng) if n != MODEL else ''} | "
              f"{np.mean(a[:, 0] - kept > 2):.1%} | {interval(a[:, 0] - kept, rng) if n != BEST[0] else ''} |")
    for j, bp in enumerate(("SBP", "DBP")):                          # B
        r = []
        for y, _, judge, e in P:
            if judge.sum() >= 10:
                with np.errstate(all="ignore"):
                    r.append([np.corrcoef(e[n][judge, j], y[judge, j])[0, 1] if e[n][judge, j].std() > 1e-9 and y[judge, j].std() > 1e-9 else np.nan for n in names])
        r = np.array(r)
        full = np.isfinite(r).all(1)
        q = r[full]
        print(f"inside a person, {bp}: correlation of estimate and reading, {full.sum()} people ({len(r)} with at least ten judged readings): " + "; ".join(
            f"{n} {q[:, k].mean():.2f}" + (f", model minus this {interval(q[:, 0] - q[:, k], rng)}" if k else f" (above 0 in {np.mean(q[:, 0] > 0):.0%})") for k, n in enumerate(names)))


def speed():
    torch.set_num_threads(1)
    nets = [X.load(s, IN) for s in range(3)]
    one = sum(v.numel() for v in nets[0][0].parameters()) + sum(v.numel() for v in nets[0][1].parameters())
    x = torch.randn(1, 2, 1250)
    took = []
    with torch.no_grad():
        for _ in range(60):
            a = time.perf_counter()
            for e, h, *_ in nets:
                h(e(x))
            took.append(time.perf_counter() - a)
    cpu = next((v.split(":")[1].strip() for v in open("/proc/cpuinfo") if v.startswith("model name")), "unknown")
    print(f"\nSIZE AND SPEED, one core of {cpu}: one network {one:,} weights ({one * 4 / 1e6:.1f} MB), three of them {3 * one:,} ({3 * one * 4 / 1e6:.1f} MB); one window of 10 seconds through all three: {1000 * np.median(took):.0f} ms")
    for place, file in (("intensive care", "exp2_boston_judged/frozen_boston.npz"), ("worn sensor", "exp2_frozen/frozen_worn.npz")):
        F, rng = Z.Frozen(dict(np.load(find(file)[0]))), np.random.default_rng(1)
        for n in (10, 40):                                            # invented values: only the time counts
            t = np.arange(n) * 30.
            teach, y, m, took = np.arange(n) % 8 == 0, 120 + rng.normal(size=n) * 10, 120 + rng.normal(size=n) * 5, []
            for _ in range(20):
                a = time.perf_counter()
                for j in (0, 1):
                    F.models[j].run(t, y - 120 * F.level, m - 120 * F.level, teach)
                took.append(time.perf_counter() - a)
            print(f"  personal model, {place}: all estimates of SBP and DBP of a person with {n} moments ({teach.sum()} own readings) together {1000 * np.median(took):.0f} ms")
    numbers = sum(np.size(F.models[j].mu) + np.size(F.models[j].pi) + F.models[j].th.numel() for j in (0, 1))
    print(f"  numbers that a place teaches the personal model: {numbers} (14 numbers, 2 averages and 120 starting weights for each pressure), and 6 for each range")


if __name__ == "__main__":
    print(__doc__, "\n")
    report("QUESTION 1, intensive care", hospital("exp2_boston/people_*.npz", "exp2_boston_judged", "Boston"), BEST[1], [10.20, 11.19, 11.62, 1.7])
    report("SURGERY (supporting)", hospital("exp2_seoul/people_*.npz", "exp2_seoul_judged", "Seoul"), BEST[1], [12.24, 18.12, 16.69, 2.4])
    report("QUESTION 2, worn sensor (offset calibration: see results/locked_comparison.txt)", wearers(), BEST[3], [10.31, 11.13, 13.43, 4.4])
    speed()
    say("DONE")
