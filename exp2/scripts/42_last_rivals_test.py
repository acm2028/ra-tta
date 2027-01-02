"""Experiment 2, development on the 200 of Aurora-BP: the last two comparison methods of section 9 of the plan, with the networks of 41_networks_for_the_last_rivals.py."""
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

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2lib as X  # noqa: E402
import exp2method as M  # noqa: E402

warnings.filterwarnings("ignore")
RULES = """RULES, written down before the runs of 41 and 42 (plan, section 9). First repeat of the five folds of the first test: same people, stream, schedule and volunteers. SBP, one value per person.
1 THE METHOD STAYS if each of the two rivals has a higher error on the schedule, interval above 0: (a) the whole network taught by the own cuff readings: trained on the training people, then
again on the own readings of the person, plus the average rest of these readings; its best of 18 settings is chosen on the training people. (b) The network that is updated without true
readings, with everything else as in the method; its best of six settings is chosen on the volunteers.
2 THE WHOLE NETWORK AS A SIGNAL inside the method, in place of the closed last layer. It is taken if it lowers the error on the schedule by at least 0.1 mmHg, interval below 0; then every
rival gets it too and the comparison is run again. Otherwise the closed last layer stays: it is one formula and needs no training on a graphics card.
3 HARM is reported for every method: the share of the people whose error is more than 2 mmHg above that of the last reading kept, and for the update without true readings also above that of
the method with the frozen network, with and without own readings."""
PLANS = {"schedule": None, "1 at the start": 1, "3 at the start": 3, "no own reading": 0}
METHOD, WHOLE, UPDATED = "the method", "the method with the whole network as signal", "the method with a network updated without true readings"
TAUGHT, PULLED, OFFSET = "whole network taught by the own readings", "whole network, own average pulled to the guess", "whole network, last offset"
SIMPLE, KEPT = "own average and time of day", "last reading kept"
VOLUNTEERS = int(os.environ.get("EXP2_SMALL", "50"))
T0, OUT = time.time(), Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_last_rivals"))
NAMES_B = [f"{lr:g}, {m} steps" for lr in (1e-4, 3e-4, 1e-3) for m in (5, 20)]
NAMES_C = [f"{lr:g}, {n} steps" for lr in (3e-4, 1e-3) for n in (1, 3, 10)]


def before(teach):
    own = np.flatnonzero(teach)
    return [own[own < i] for i in range(len(teach))]


def mixed(y, s, m, teach, gain, k):
    """Start level + gain x signal + the average rest of the own readings, pulled to 0 as if k more readings had shown no rest."""
    x = np.nan_to_num(m) * gain
    r, out = y - s - x, s + x
    for i, o in enumerate(before(teach)):
        if len(o):
            out[i] += r[o].sum() / (len(o) + k)
    return out


def offset(y, teach, v):
    out = np.full(len(y), np.nan)
    for i, o in enumerate(before(teach)):
        if len(o):
            move = v[i] - v[o[-1]]
            out[i] = y[o[-1]] + (move if np.isfinite(move) else 0)
    return out


def taught(d, s, own, teach, now, told, ok, k):
    """The same with the person's own network. now: its value at every moment; told: the sum of its values at the own readings before; own: what questions and clock say of these values."""
    y, x, out = d["y"][:, 0], np.where(ok, np.nan_to_num(now) - own, 0.), np.full(len(s), np.nan)
    for i, o in enumerate(before(teach)):
        out[i] = s[i] + x[i] + ((y - s)[o].sum() - told[i] + own[o[ok[o]]].sum()) / (len(o) + k) if len(o) else s[i] + x[i]
    return out


def job(f):
    X.torch.set_num_threads(1)
    N = np.load(next(p for p in FILES if p.endswith(f"fold_{f}.npz")))
    tr, te = N["train"], N["test"]
    T, E = [P[i] for i in tr], [P[i] for i in te]
    fold = np.random.default_rng([20261230, 0]).permutation(np.arange(len(P)) % len(FILES))
    r = np.random.default_rng([20261230, 0, f])
    assert (r.permutation(np.flatnonzero(fold != f)) == tr).all() and set(te) <= set(np.flatnonzero(fold == f))
    start, th0 = M.Start(T, [d["y"] for d in T]), [X.torch.tensor(v, dtype=X.D64) for v in M.SURGERY]
    cut = lambda v, i: v[BASE[i]:BASE[i + 1]]
    s = {i: start(P[i]) for i in np.r_[tr, te]}
    sched = {(i, p): M.schedule("Aurora-BP", P[i]["t"], P[i]["clock"], P[i]["home"], k) for i in np.r_[tr, te] for p, k in PLANS.items()}
    est, note = {}, {}

    def freed(v):
        own = M.Start(T, [cut(v, i) for i in tr])
        return {i: cut(v, i) - own(P[i]) for i in np.r_[tr, te]}, own

    def model(m, j):
        return M.Model([(P[i]["t"], (P[i]["y"] - s[i])[:, j], m[i][:, j]) for i in tr[:VOLUNTEERS]], th0[j], zero=True)

    run = lambda q, m, j, i, p: q.run(P[i]["t"], (P[i]["y"] - s[i])[:, j], m[i][:, j], sched[i, p][0])[0] + s[i][:, j]
    error = lambda e, i, p, j=0: np.abs(e - P[i]["y"][:, j])[sched[i, p][1]].mean()
    can = lambda who, p: [i for i in who if sched[i, p][1].any()]
    # the signal of the method, once more from the development file: must be the one that script 41 calculated from the windows
    a, b = M.signal(M.SIGNALS[4], T, E, start, r)
    frozen, _ = freed(N["frozen"])
    same = max(np.nanmax(np.abs(v - frozen[i])) for i, v in zip(np.r_[tr, te], a + b) if np.isfinite(v).any())
    whole, own = freed(N["A"])
    for name, m in ((METHOD, frozen), (WHOLE, whole)):
        for j in (0, 1):
            q = model(m, j)
            for p in PLANS:
                for i in te:
                    est[name, p, j, i] = run(q, m, j, i, p)
    # C: six settings, chosen on the volunteers
    six = []
    for c in range(len(NAMES_C)):
        m, _ = freed(N["C"][c])
        q = model(m, 0)
        six.append((np.mean([error(run(q, m, 0, i, "schedule"), i, "schedule") for i in can(tr[:VOLUNTEERS], "schedule")]), m, q))
        for p in PLANS:
            for i in te:
                est["C " + NAMES_C[c], p, 0, i] = run(q, m, 0, i, p)
    best = int(np.argmin([v[0] for v in six]))
    note["C"] = best
    q = model(six[best][1], 1)
    for p in PLANS:
        for i in te:
            est[UPDATED, p, 0, i], est[UPDATED, p, 1, i] = est["C " + NAMES_C[best], p, 0, i], run(q, six[best][1], 1, i, p)
    # the rivals that need no experts
    ok = {i: np.isfinite(cut(N["A"], i)[:, 0]) for i in np.r_[tr, te]}
    z = [(np.nan_to_num(whole[i][:, 0]), (P[i]["y"] - s[i])[:, 0]) for i in tr]
    slope = sum(((x - x.mean()) * (v - v.mean())).mean() for x, v in z) / sum(((x - x.mean()) ** 2).mean() for x, _ in z)
    for p in PLANS:
        pick = lambda grid, make: min(grid, key=lambda g: np.mean([error(make(i, *g), i, p) for i in can(tr, p)]))
        make = lambda i, c, k: mixed(P[i]["y"][:, 0], s[i][:, 0], whole[i][:, 0], sched[i, p][0], c * slope, k)
        g = pick([(c, k) for c in (.5, .75, 1., 1.25) for k in (.25, .5, 1, 2, 4)], make)
        for i in te:
            est[PULLED, p, 0, i] = make(i, *g)
            est[SIMPLE, p, 0, i], est[KEPT, p, 0, i] = (M.simple(P[i]["y"][:, 0], sched[i, p][0], start.time(P[i])[:, 0])[k] for k in (3, 0)) if PLANS[p] != 0 else (s[i][:, 0], s[i][:, 0])
            if PLANS[p] != 0:
                est[OFFSET, p, 0, i] = offset(P[i]["y"][:, 0], sched[i, p][0], whole[i][:, 0] + s[i][:, 0])
            for j in (1,):
                est[KEPT, p, j, i] = M.simple(P[i]["y"][:, j], sched[i, p][0], start.time(P[i])[:, j])[0] if PLANS[p] != 0 else s[i][:, j]
        if p in ("schedule", "3 at the start"):
            a = ["schedule", "3 at the start"].index(p)
            make = lambda i, c, k: taught(P[i], s[i][:, 0], own(P[i])[:, 0], sched[i, p][0], cut(N["now"][a, c], i)[:, 0], cut(N["before"][a, c], i)[:, 0], ok[i], k)
            g = pick([(c, k) for c in range(len(NAMES_B)) for k in (.5, 1, 2)], make)
            note["B", p] = g
            for i in te:
                est[TAUGHT, p, 0, i] = make(i, *g)
    out = [(i, name, p, j, error(e, i, p, j), abs((e - P[i]["y"][:, j])[P[i]["home"]].mean())) for (name, p, j, i), e in est.items() if sched[i, p][1].any()]
    return f, out, note, same, N["choice"], N["told"]


P = M.worn(os.environ.get("EXP2_DEV") or glob.glob("/kaggle/input/**/exp2_worn/dev.npz", recursive=True)[0])
BASE = np.r_[0, np.cumsum([len(d["t"]) for d in P])]
FILES = sorted(glob.glob((os.environ.get("EXP2_NETWORKS") or "/kaggle/input/**/exp2_networks") + "/fold_*.npz", recursive=True))


def table(head, lines):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for v in lines:
        print("| " + " | ".join(v) + " |")


if __name__ == "__main__":
    print(RULES + "\n", flush=True)
    R, notes, choices, same = [], [], [], []
    with get_context("fork").Pool(int(os.environ.get("EXP2_CORES", os.cpu_count()))) as pool:
        for f, a, b, c, d, e in pool.imap_unordered(job, range(len(FILES))):
            R += a; notes.append(b); same.append(c); choices.append((f, *d, *e))
            print(f"  fold {f} done, {time.time() - T0:.0f} s", flush=True)
    A = pd.DataFrame(R, columns=["person", "name", "plan", "bp", "mae", "level"])
    OUT.mkdir(parents=True, exist_ok=True)
    A.to_csv(OUT / "last_rivals.csv.gz", index=False)
    Z = A.set_index(["bp", "name", "plan", "person"])
    people = np.sort(A[(A.bp == 0) & (A.name == METHOD) & (A.plan == "schedule")].person.unique())
    boot = M.redraws(np.random.default_rng(20261230), len(people))
    val = lambda name, p, j=0, what="mae": Z.loc[(j, name, p), what].reindex(people).values
    print(f"{len(people)} people. The signal of the method from the windows and from the development file: largest difference {max(same):.3f} mmHg")
    table(["fold", "learning rate of A", "usual training mode", "epochs", "share explained, whole network: SBP", "DBP", "closed last layer: SBP", "DBP"], [[f"{v[0]:.0f}", f"{v[1]:g}", "yes" if v[2] else "no", f"{v[3]:.0f}", *[f"{x:.3f}" for x in v[4:]]] for v in sorted(choices)])
    print("chosen for the personal training (setting, readings added to the average): " + "; ".join(f"{p}: " + ", ".join(f"({NAMES_B[n['B', p][0]]}, {n['B', p][1]})" for n in notes) for p in ("schedule", "3 at the start")))
    print("chosen for the update without true readings: " + "; ".join(NAMES_C[n["C"]] for n in notes))
    LIST = [METHOD, WHOLE, UPDATED, TAUGHT, PULLED, OFFSET, SIMPLE, KEPT]
    there = lambda n, p, j=0: (j, n, p) in Z.index.droplevel("person").unique()
    print("\nSBP: mean error in mmHg; in brackets: minus the method (95% interval)")
    table(["method", *PLANS], [[n, *[(f"{val(n, p).mean():.2f}" + ("" if n == METHOD else f" ({M.say(val(n, p) - val(METHOD, p), boot)})")) if there(n, p) else "-" for p in PLANS]] for n in LIST])
    print("without own reading the last two lines are the simple guess\n\nDBP")
    table(["method", *PLANS], [[n, *[f"{val(n, p, 1).mean():.2f}" + ("" if n == METHOD else f" ({M.say(val(n, p, 1) - val(METHOD, p, 1), boot)})") for p in PLANS]] for n in (METHOD, WHOLE, UPDATED, KEPT)])
    print("\nError of the person's average without an own reading, SBP: " + "; ".join(f"{n} {val(n, 'no own reading', 0, 'level').mean():.2f}" + ("" if n == METHOD else f" ({M.say(val(n, 'no own reading', 0, 'level') - val(METHOD, 'no own reading', 0, 'level'), boot)})") for n in (METHOD, WHOLE, UPDATED, SIMPLE)))
    print("\nAll settings of the update without true readings, SBP on the schedule and without own reading (minus the method)")
    table(["learning rate, steps", "schedule", "no own reading", "people more than 2 mmHg worse than with the frozen network: schedule", "no own reading"],
          [[n, *[f"{val('C ' + n, p).mean():.2f} ({M.say(val('C ' + n, p) - val(METHOD, p), boot)})" for p in ("schedule", "no own reading")], *[f"{np.mean(val('C ' + n, p) - val(METHOD, p) > 2):.1%}" for p in ("schedule", "no own reading")]] for n in NAMES_C])
    print("\nPeople whose SBP error on the schedule is more than 2 mmHg above that of the last reading kept: " + "; ".join(f"{n} {np.mean(val(n, 'schedule') - val(KEPT, 'schedule') > 2):.1%}" for n in LIST[:-1]))
    print(f"People whose SBP error is more than 2 mmHg above that of the method: {UPDATED}: " + ", ".join(f"{p} {np.mean(val(UPDATED, p) - val(METHOD, p) > 2):.1%}" for p in PLANS) + "; more than 2 mmHg below: " + ", ".join(f"{p} {np.mean(val(UPDATED, p) - val(METHOD, p) < -2):.1%}" for p in PLANS))
    gaps = {n: M.interval(val(n, "schedule") - val(METHOD, "schedule"), boot) for n in (WHOLE, TAUGHT, UPDATED)}
    print(f"\nRULE 1: the method {'STAYS' if min(gaps[TAUGHT][1], gaps[UPDATED][1]) > 0 else 'must be thought over'}: " + "; ".join(f"{n} {m:+.2f} ({lo:+.2f} to {hi:+.2f})" for n, (m, lo, hi) in gaps.items() if n != WHOLE))
    m, lo, hi = gaps[WHOLE]
    print(f"RULE 2: the whole network as a signal is {'TAKEN' if m <= -.1 and hi < 0 else 'NOT taken'}: {m:+.2f} mmHg ({lo:+.2f} to {hi:+.2f}) on the schedule")
    print(f"DONE {time.time() - T0:.0f} s")
