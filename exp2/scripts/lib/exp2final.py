"""Experiment 2: the method as it is frozen for the locked tests, and the one report that answers the main questions.

settle() learns what a place or device needs from the people who teach it and returns plain numbers. write() and read() keep them in one file with a fingerprint. Frozen.run() uses only these
numbers and what is known of one person at each moment. answers() turns the errors into the yes or no of the plan. The rehearsal and every locked run use these functions and nothing else."""
import hashlib
import os
import re

import numpy as np

import exp2lib as X
import exp2method as M

torch, D64 = X.torch, X.D64
LOWEST, WIDEST = 90., 25.                                             # a number is shown only if the lower end of the range is at least 90 mmHg and the range at most 25 mmHg to each side
BEST = {"Boston": "mean of the last three", "Aurora-BP": "own average and time of day"}                              # the best simple rule on development people
START = ("beta", "at", "sd", "gamma", "mean")
FEW = (0, 1, 2, 3, 5)                                                 # own readings at the start; with the regular schedule these are the cases that teach the range
age_of = lambda t, teach, n: np.where(n > 0, t - np.r_[t[teach], np.nan][np.maximum(n - 1, 0)], np.nan)


def cases(place, d):
    """The teaching readings of every case that a real person can have: a few at the start, the regular schedule, and in hospital also one reading every four hours."""
    t = d["t"] - d["t"][0]
    if place == "two visits":                                         # main question 3: readings at rest only, all of them judge
        return [np.arange(len(t)) < k for k in (0, 1, 3)]
    out = [M.schedule(place, t, d.get("clock"), d.get("home"), k)[0] for k in (*FEW, None)]
    return out + [np.isin(np.arange(len(t)), X.spaced(t, 240)) & (t <= 960)] if place == "Boston" else out


def settle(place, people, values, volunteers, level=True, parts=5):
    """people: everybody who teaches the start level. values: for each of them the signal, (readings, 2), from a network that has not seen this person, NaN where there is none.
    volunteers: positions in `people` of those who teach the 14 numbers, the start weights and the range. level=False: a place without questions and clock (hospital), whose average the
    volunteers teach."""
    out = {"place": np.array(place), "level": np.array(level)}
    if level:
        start, own = M.Start(people, [d["y"] for d in people]), M.Start(people, values)
        out |= {f"start_{k}": np.asarray(getattr(start, k), float) for k in START} | {f"own_{k}": np.asarray(getattr(own, k), float) for k in START}
    rest = lambda i: people[i]["y"] - start(people[i]) if level else people[i]["y"]
    free = lambda i: values[i] - own(people[i]) if level else values[i]
    part = np.arange(len(volunteers)) % parts
    for j in (0, 1):
        th0, seqs = torch.tensor(M.SURGERY[j], dtype=D64), [(people[i]["t"] - people[i]["t"][0], rest(i)[:, j], free(i)[:, j]) for i in volunteers]
        model, R = M.Model(seqs, th0, zero=level), []
        for q in range(parts):
            m = M.Model([seqs[k] for k in np.flatnonzero(part != q)], th0, zero=level)
            for k in np.flatnonzero(part == q):
                t, y, v = seqs[k]
                life = people[volunteers[k]]["home"] & (np.arange(len(t)) > 0) if place == "Aurora-BP" else np.arange(len(t)) > (0 if place == "Boston" else -1)
                for teach in cases(place, people[volunteers[k]]):
                    c, h, n = m.run(t, y, v, teach)
                    R.append(np.c_[np.full(len(t), k), n, age_of(t, teach, n), np.abs(c - y) / h][life])
        R = np.concatenate(R)
        out |= {f"numbers_{j}": model.th.numpy(), f"shares_{j}": model.pi, f"averages_{j}": np.asarray(model.mu, float), f"range_{j}": M.learn_range(R[:, 0], R[:, 1], R[:, 2], R[:, 3]).numbers}
    return out


def fingerprint(d):
    """One number for a set of frozen numbers, independent of how the file is packed."""
    h = hashlib.sha256()
    for k in sorted(d):
        v = np.asarray(d[k])
        h.update(k.encode() + str(v.shape).encode() + (str(v).encode() if v.dtype.kind in "UOb" else np.ascontiguousarray(v, "<f8").tobytes()))
    return h.hexdigest()


def write(path, d):
    np.savez(path, **d)
    return fingerprint(d)


def read(path, sha=None):
    d = {k: v for k, v in np.load(path).items()}
    if sha and fingerprint(d) != sha:
        raise SystemExit("the frozen numbers are not those of the registration")
    return d


class Frozen:
    def __init__(self, d):
        self.place, self.level = str(d["place"]), bool(d["level"])
        part = lambda name: self.formula({k: d[f"{name}_{k}"] for k in START})
        self.start, self.own = (part("start"), part("own")) if self.level else (None, None)
        self.models, self.factor = [], []
        for j in (0, 1):
            m = M.Model([], None, th=torch.tensor(d[f"numbers_{j}"], dtype=D64), zero=self.level)
            m.mu, m.pi = d[f"averages_{j}"], d[f"shares_{j}"]
            self.models.append(m)
            self.factor.append(lambda n, age, b=d[f"range_{j}"]: np.maximum(1., np.exp(M.line(n, age) @ b)))

    @staticmethod
    def formula(d):
        s = object.__new__(M.Start)
        for k, v in d.items():
            setattr(s, k, v)
        return s

    def guess(self, d):
        """The simple guess (questions and clock), or the average of the place."""
        return self.start(d) if self.level else np.repeat([[self.models[j].mu[0] for j in (0, 1)]], len(d["t"]), 0)

    def run(self, d, value, teach):
        """Every moment of one person: estimate and half width of the repaired 90% range (moments, 2), own readings seen so far, and whether a number is shown. Only the readings marked in
        `teach` are used, each only after its moment."""
        t, y = d["t"] - d["t"][0], np.where(teach[:, None], d["y"], 0.)
        s, m = (self.start(d), value - self.own(d)) if self.level else (np.zeros((len(t), 2)), value)
        est, half = np.zeros((len(t), 2)), np.zeros((len(t), 2))
        for j in (0, 1):
            c, h, n = self.models[j].run(t, y[:, j] - s[:, j], m[:, j], teach)
            est[:, j], half[:, j] = c + s[:, j], h * self.factor[j](n, age_of(t, teach, n))
        return est, half, n, (n > 0) & (est[:, 0] - half[:, 0] >= LOWEST) & (half[:, 0] <= WIDEST)

    def simple(self, d, teach):
        """The four simple rules (rules, moments, 2)."""
        clock = self.start.time(d) if self.level else np.zeros((len(d["t"]), 2))
        return np.stack([M.simple(d["y"][:, j], teach, clock[:, j]) for j in (0, 1)], 2)


# ------------------------------------------------------------------ the answers of the plan (sections 2 and 11)
def person_errors(est, y, judge):
    """One number per person: average size of the error over the judged readings, SBP and DBP."""
    return np.abs(est - y)[judge].mean(0)


def answers(rows, best, rng, levels=(95., 97.5, 98.333)):
    """rows: one dict per person with the errors of the method (m), the four simple rules (r: 4, 2) and, per judged reading, the size of the error of the method minus that of the last reading
    kept (d: readings, 2). best: name of the best simple rule. Prints and returns the three rules of main questions 1 and 2; the intervals for every step of Holm's correction."""
    m, r = np.array([v["m"] for v in rows]), np.array([v["r"] for v in rows])
    boot, b = M.redraws(rng, len(rows)), M.RULES.index(best)
    out = {}
    for name, ref, need in ((f"against '{best}'", b, 0.), ("against the last reading kept", 0, -.5)):
        gap = m[:, 0] - r[:, ref, 0]
        out[name] = {q: M.interval(gap, boot, q) for q in levels}
        print(f"  {name}: {m[:, 0].mean():.2f} against {r[:, ref, 0].mean():.2f} mmHg; " + "; ".join("{}% interval {:+.2f} ({:+.2f} to {:+.2f})".format(f"{q:g}", *v) for q, v in out[name].items())
              + f"; asked for: mean {'below 0' if need == 0 else 'at most -0.5'} and interval below 0")
        out[name]["yes"] = {q: bool(v[0] < 0 and v[0] <= need and v[2] < 0) for q, v in out[name].items()}
    who = np.repeat(np.arange(len(rows)), [len(v["d"]) for v in rows])
    raw, chance = M.harm(np.concatenate([v["d"][:, :1] for v in rows]), who, rng)
    out["harm"] = (raw, chance, raw - chance <= .05)
    print(f"  people more than 2 mmHg worse than with the last reading kept (SBP): {raw:.1%}, by chance alone {chance:.1%}; asked for: at most 5 points above chance")
    for q in levels:
        print(f"  all three rules at {q:g}%: {'YES' if all(out[k]['yes'][q] for k in list(out)[:2]) and out['harm'][2] else 'NO'}")
    return out


# ------------------------------------------------------------------ main question 3: no own reading, people at rest
def no_reading(F, d, v):
    """One person without any own reading: size of the error of the person's average for the method (SBP, DBP) and for the simple guess (SBP, DBP), and the share of readings inside the range."""
    est, half, _, _ = F.run(d, v, np.zeros(len(d["t"]), bool))
    return (*np.abs((est - d["y"]).mean(0)), *np.abs((F.guess(d) - d["y"]).mean(0)), *(np.abs(est - d["y"]) <= half).mean(0))


def answer_3(rows, rng, levels=(95., 97.5, 98.333)):
    """rows: no_reading() of every judged person. Prints and returns the rule of main question 3: lower error of the person's average than the simple guess, interval below 0."""
    a = np.array(rows)
    boot, gap = M.redraws(rng, len(a)), a[:, 0] - a[:, 2]
    out = {q: M.interval(gap, boot, q) for q in levels}
    print(f"  error of the person's average, method against simple guess: SBP {a[:, 0].mean():.2f} against {a[:, 2].mean():.2f} mmHg: " + "; ".join("{:g}% interval {:+.2f} ({:+.2f} to {:+.2f})".format(q, *v) for q, v in out.items())
          + f"; asked for: interval below 0\n  DBP {a[:, 1].mean():.2f} against {a[:, 3].mean():.2f} ({M.say(a[:, 1] - a[:, 3], boot)}); inside the 90% range: SBP {a[:, 4].mean():.1%}, DBP {a[:, 5].mean():.1%}; spread of the gain between people (SD) {gap.std(ddof=1):.2f} mmHg")
    for q in levels:
        print(f"  the rule at {q:g}%: {'YES' if out[q][2] < 0 else 'NO'}")
    return out


def day_old(d, v):
    """Two visits, one reading a day old: the average of the first three readings of visit 1 stands for one own reading, then come the readings of visit 2, which judge. None if there are not three or
    no second visit."""
    a, b = np.flatnonzero(d["visit"] == 0)[:3], np.flatnonzero(d["visit"] == 1)
    if len(a) < 3 or not len(b):
        return None
    mean = lambda x: x[a][np.isfinite(x[a]).all(1)].mean(0) if np.isfinite(x[a]).all(1).any() else np.full(x.shape[1], np.nan)
    join = lambda x: np.r_[x[a].mean(), x[b]]
    n = 1 + len(b)
    return {"t": join(d["t"]), "clock": join(d["clock"]), "home": np.zeros(n, bool), "y": np.r_[mean(d["y"])[None], d["y"][b]], "answers": d["answers"]}, np.r_[mean(v)[None], v[b]], np.arange(n) == 0


# ------------------------------------------------------------------ the three answers together, and the lock
def holm(passes, levels=(98.333, 97.5, 95.)):
    """passes: question -> {level: yes or no}. Holm's correction for three questions: each yes opens the next, easier level."""
    yes = []
    for q in levels:
        ready = [k for k in passes if k not in yes and passes[k][q]]
        if not ready:
            break
        yes.append(ready[0])
    return {k: k in yes for k in passes}


def unlocked(place):
    """Locked people are opened only by a run that carries the address of the public registration and the date of the second yes of the student and the guide (written into it by bundle.py)."""
    reg, yes = os.environ.get("EXP2_REGISTERED", ""), os.environ.get("EXP2_SECOND_YES", "")
    if not (reg.startswith("https://") and re.match(r"20\d\d-\d\d-\d\d\b.+", yes)):
        raise SystemExit(f"{place}: LOCKED. This run has no public registration and no second yes. Nothing was opened.")
    print(f"{place}: opened once. Registration: {reg}. Second yes: {yes}.", flush=True)
