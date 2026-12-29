"""Experiment 2, pilot steps I and J (development only): repair after the STOP of step E, then one check on other people.

Step E failed its own rule: with one real cuff reading an hour the method was only 0.20 mmHg better than keeping the last reading. Reason: the experts could not
change how much people differ from each other, and hardly how slowly pressure moves, so everybody was pulled to the average. Two repairs:
  A. more experts: people differ less or more, memory up to six times longer;
  B. the place learns its own 14 numbers from the cuff readings of its first people, starting from the surgery numbers (each device could do this by
     sending 14 slopes per round, never a pressure).
Both also have experts that keep the last reading (at least 10% of the start), and 2% of the weight returns to the place's shares after each reading.

RULES, fixed on 29 December 2026 before any result of this script.
Step I (choice, on the 376 used ICU patients of step E, so it proves nothing): of A and B, each with 50 people of the place, take the one with the lower mean
SBP error with readings 60 min apart, provided that it is (1) at least 0.5 mmHg below the last reading held, with the 95% interval below 0, and (2) below the
mean of all readings, the mean of the last three and the boosting. If neither is: no new method; the paper then only measures how cuff readings age.
Step J (check, once, on the used ICU patients whose cuff readings were not looked at before; the same file, other people): GO if the chosen repair, with
readings 60 min apart, (1) has a mean SBP error at least 0.5 mmHg below the last reading held, with the 95% interval below 0, (2) is below the two simple
averages, and (3) leaves fewer people more than 2 mmHg worse than holding (SBP or DBP) than the method of step E. Otherwise STOP: no new method."""
import glob
import os

os.environ["EXP2_PEOPLE"] = glob.glob("/kaggle/input/**/exp2_fresh_icu_ppg/people.npz", recursive=True)[0]  # the only change to 12_rethink.py: PPG alone
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent))
import exp2lib as X  # noqa: E402

torch, T0 = X.torch, time.time()
GAPS, NAME = [0, 30, 60, 120], {0: "every reading", 30: "30 min apart", 60: "60 min apart", 120: "120 min apart"}
find = lambda env, pat: os.environ.get(env) or glob.glob(pat, recursive=True)[0]


def surgery():
    D = np.load(find("EXP2_IN", "/kaggle/input/**/exp2_pilot/minutes.npz"))
    L, out = D["length"], []
    off = np.r_[0, np.cumsum(L)]
    for i in range(len(L)):
        Y, R = D["Y"][off[i]:off[i + 1]].astype(float), D["P"][off[i]:off[i + 1]].astype(float).mean(1)
        R = np.stack([np.nanmean(R[max(0, t - 2):t + 1], 0) if np.isfinite(R[max(0, t - 2):t + 1, 0]).any() else [np.nan] * 2 for t in range(len(R))])
        s, q = np.flatnonzero(np.isfinite(Y[:, 0]) & np.isfinite(R[:, 0])), np.flatnonzero(np.isfinite(Y[:, 0]))
        if len(s) and (q > s[0]).sum() >= 45:
            out.append((np.r_[s[0], q[q > s[0]]], Y, R))
    return out


def draws(P, j, rng, sd=8., k=3):
    out = []
    for q, Y, R in P:
        for _ in range(k):
            g = [q[0]]
            while len(g) < 24:
                r = q[q >= g[-1] + max(1, np.exp(rng.uniform(np.log(3), np.log(120))))]
                if not len(r):
                    break
                g.append(r[0])
            g = np.array(g)
            out.append((g.astype(float), Y[g, j] + rng.normal(0, sd, len(g)), R[g, j]))
    return out


def refit(seqs, start, steps=300):
    """The 14 numbers of a new place: best forecast of every cuff reading from the earlier ones and the network, held near `start` where the readings say little."""
    n = max(len(s[0]) for s in seqs)
    t, y, m, sy, sm = (np.zeros((len(seqs), n)) for _ in range(5))
    for a, (q, r, v) in enumerate(seqs):
        k = len(q)
        t[a, :k], y[a, :k], sy[a, :k], m[a, :k], sm[a, :k] = q, r, 1, np.nan_to_num(v), np.isfinite(v)
    D64 = X.D64
    tt, seen = torch.tensor(t, dtype=D64), torch.tensor(np.stack([sm, sy], 2).reshape(len(t), 2 * n), dtype=D64)
    z, is_y = torch.tensor(np.stack([m, y], 2).reshape(len(t), 2 * n), dtype=D64), torch.tensor(np.tile([0., 1.], n), dtype=D64)
    th = start.clone().requires_grad_(True)
    opt, scale = torch.optim.Adam([th], lr=.05), torch.tensor([20., 20.] + [1.] * 12, dtype=D64)
    for s in range(steps):
        p = {k: v[..., None, None] for k, v in X.unpack(th).items()}
        L = torch.linalg.cholesky(X.joint(p, tt, seen))
        u = torch.linalg.solve_triangular(L, ((z - th[0] * is_y - th[1] * (1 - is_y)) * seen)[..., None], upper=False)[..., 0]
        nll = (.5 * torch.clamp(u ** 2, max=25.) + torch.log(torch.diagonal(L, dim1=-2, dim2=-1))) * seen
        loss = (nll * (is_y + .1 * (1 - is_y))).sum() + .5 * (((th - start) / scale) ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
        if s == int(.7 * steps):
            opt.param_groups[0]["lr"] = .015
    return th.detach()


def wide_types(th):
    """Repair A: also how much people differ (variance x 1/3, 1, 3) and memory x 1/3, 1, 3, 6."""
    lab = [(a, b, c, d, e) for e in (1 / 3, 1., 3.) for d in (.25, 1.) for c in X.GAIN for b in (1 / 3, 1., 3., 6.) for a in X.RESTLESS]
    q = th.repeat(len(lab), 1)
    for k, (a, b, c, d, e) in enumerate(lab):
        for n in ("s1", "s2"):
            q[k, X.AT[n]] += .5 * np.log(a)
        for n in ("t1", "t2"):
            q[k, X.AT[n]] += np.log(b)
        q[k, X.AT["gA"]] *= c; q[k, X.AT["gD"]] *= c; q[k, X.AT["sR"]] += .5 * np.log(d); q[k, X.AT["sA"]] += .5 * np.log(e)
    return q, np.array(lab)


KEEP = [(a, d) for d in (.25, 1.) for a in X.RESTLESS]


def add_keep(d, th, t, y, tq):
    p = {k: float(v) for k, v in X.unpack(th).items()}
    grow = lambda dt, a: 2 * a * (p["s1"] * (1 - np.exp(-dt / p["t1"])) + p["s2"] * (1 - np.exp(-dt / p["t2"])))
    n, first = len(t), p["sA"] + p["s1"] + p["s2"] + p["sR"]
    G, S, Q, V = np.zeros((len(KEEP), n, 3)), np.zeros((len(KEEP), n)), np.zeros((len(KEEP), len(tq), 3)), np.zeros((len(KEEP), len(tq)))
    k = d["n"]
    for e, (a, c) in enumerate(KEEP):
        sd = np.sqrt(np.r_[first, grow(np.diff(t), a) + 2 * c * p["sR"]])
        G[e, :, 0], S[e] = np.r_[y[0], np.diff(y)] / sd, np.log(sd)
        G[e, 0, 1] = 1 / sd[0]
        Q[e, :, 0], V[e] = y[k - 1], grow(tq - t[k - 1], a) + c * p["sR"]
    return {**d, "G": np.concatenate([d["G"], G]), "S": np.concatenate([d["S"], S]), "Q": np.concatenate([d["Q"], Q]), "V": np.concatenate([d["V"], V])}


def weights(d, mu, pi, back=.02):
    l, w, out = X.surprise(d, mu), pi / pi.sum(), []
    for k in range(l.shape[1] + 1):
        out.append(w)
        if k < l.shape[1]:
            v = np.log(np.maximum(w, 1e-300)) + l[:, k]
            v = np.exp(v - v.max())
            w = (1 - back) * v / v.sum() + back * pi / pi.sum()
    return np.stack(out, 1)[:, d["n"]]


def answer(d, w, mu, noise2):
    e = d["Q"][..., 0] + mu[0] * d["Q"][..., 1] + mu[1] * d["Q"][..., 2]
    c = (w * e).sum(0)
    return c, 1.645 * np.sqrt((w * (d["V"] + noise2[:, None] + e ** 2)).sum(0) - c ** 2)


def floor(pi, keep, f=.1):
    s = pi[keep].sum()
    if s >= f:
        return pi
    q = pi.copy()
    q[keep] = f * (pi[keep] / s if s > 0 else 1 / keep.sum())
    q[~keep] *= (1 - f) / q[~keep].sum()
    return q


def rows(t, y, m, r, q):
    k = np.searchsorted(t[r], t[q] - 1e-9, side="left")
    last, cum = r[k - 1], np.cumsum(y[r]) / np.arange(1, len(r) + 1)
    return np.c_[y[last], t[q] - t[last], cum[k - 1], [y[r][:c].std() for c in k], k, m[q], m[q] - m[last]], y[q] - y[last]


def boost(F, z):
    return HistGradientBoostingRegressor(loss="absolute_error", max_iter=150, learning_rate=.06, max_leaf_nodes=8, min_samples_leaf=30, l2_regularization=5., random_state=0).fit(F, z)


class Model:
    """Experts around one set of 14 numbers, with the shares learned from the cuff readings of `who`."""

    def __init__(self, th, j, who, g, make=lambda th: X.make_types(th, (.25, 1.)), keep=True, silent=False, personal=True):
        self.th, self.j, (self.ty, lab) = th, j, make(th)
        K = len(lab)
        self.keep = np.r_[np.zeros(K, bool), np.ones(len(KEEP), bool)]
        self.noise2 = np.r_[np.exp(2 * self.ty[:, X.AT["sR"]].numpy()), [c * float(X.unpack(th)["sR"]) for _, c in KEEP]]
        pi0 = np.r_[np.full(K, .9 / K), np.full(len(KEEP), .1 / len(KEEP))]
        if not keep:
            pi0 = np.where(self.keep, 0, pi0) / pi0[~self.keep].sum()
        ok = np.r_[lab[:, 2] == 0, np.ones(len(KEEP), bool)] if silent else None
        self.mu, pi = X.hospital({i: self.table(P[i], g) for i in who}, list(who), th[:2].numpy(), pi0, allowed=ok)
        self.pi = floor(pi, self.keep) if keep else pi
        self.back, self.personal = .02 if keep else 0., personal
        if not personal:
            self.pi = np.r_[(lab[:, :4] == 1).all(1), np.zeros(len(KEEP), bool)].astype(float)

    def table(self, d, g):
        r, q, j = X.spaced(d["t"], g), np.arange(1, len(d["t"])), self.j
        e = X.entry(self.ty, d["t"][r], d["y"][r, j], d["m"][r, j], d["t"][q], d["m"][q, j], d["y"][q, j])
        return add_keep(e, self.th, d["t"][r], d["y"][r, j], d["t"][q])

    def __call__(self, d, g):
        e = self.table(d, g)
        w = weights(e, self.mu, self.pi, self.back) if self.personal else np.repeat(self.pi[:, None], len(e["n"]), 1)
        return (*answer(e, w, self.mu, self.noise2), e)


FRESH = glob.glob("/kaggle/input/**/exp2_fresh_icu/people.npz", recursive=True)
D = np.load(os.environ.get("EXP2_PEOPLE") or (FRESH or glob.glob("/kaggle/input/**/exp2_real_icu/people.npz", recursive=True))[0])
print("RULES" + __doc__.split("RULES")[1].replace("\n", " ") + f"\n\nTHIS RUN: step {'J, other people (the check)' if FRESH else 'I, the people of step E (the choice)'}")
off = np.r_[0, np.cumsum(D["n"])]
P = [{k: D[k][a:b].astype(float) for k in ("t", "y", "m", "art")} for a, b in zip(off[:-1], off[1:])]
print(f"{len(P)} people, {off[-1]} real cuff readings")
rng = np.random.default_rng(20261231)
SUR = surgery()
theta = {j: X.fit(draws(SUR, j, rng), 8.) for j in (0, 1)}
print(f"surgery numbers learned ({time.time() - T0:.0f} s)", flush=True)
BASE = ["last reading held", "mean of all readings", "mean of the last three readings"]
MAIN = ["A: more experts (50)", "B: own numbers from 50 people"]
M = BASE + ["boosting, all readings of 50 ICU people", "step E: shares only (50)", MAIN[0], "B: own numbers from 25 people", MAIN[1], "B: own numbers from 100 people", "B (50), no signals",
            "B (50), without the person's own speed", "B (50), without the keep experts", "B (50), numbers from all their readings", "best case: numbers from all other folds"]
fold, out, cover, learned = rng.permutation(np.arange(len(P)) % 4), [], [], []


def seq(i, j, g):
    r = X.spaced(P[i]["t"], g)[:24]
    return P[i]["t"][r] - P[i]["t"][0], P[i]["y"][r, j], P[i]["m"][r, j]


for j in (0, 1):
    for f in range(4):
        tr = rng.permutation(np.flatnonzero(fold != f))
        full = refit([seq(i, j, 0) for i in tr], theta[j])
        for g in GAPS:                                               # the place sees only the readings that are allowed at this distance
            own = {n: refit([seq(i, j, g) for i in tr[:n]], theta[j]) for n in (25, 50, 100)}
            dense = refit([seq(i, j, 0) for i in tr[:50]], theta[j]) if g else own[50]
            learned += [(j, g, f"{n} people", *[float(v) for v in X.unpack(th).values()]) for n, th in own.items()] + ([(j, g, "all other folds", *[float(v) for v in X.unpack(full).values()])] if g == 0 else [])
            mods = {"step E: shares only (50)": Model(theta[j], j, tr[:50], g, keep=False), MAIN[0]: Model(theta[j], j, tr[:50], g, make=wide_types),
                    **{f"B: own numbers from {n} people": Model(own[n], j, tr[:n], g) for n in (25, 50, 100)}, "B (50), no signals": Model(own[50], j, tr[:50], g, silent=True),
                    "B (50), without the person's own speed": Model(own[50], j, tr[:50], g, personal=False), "B (50), without the keep experts": Model(own[50], j, tr[:50], g, keep=False),
                    "B (50), numbers from all their readings": Model(dense, j, tr[:50], g), "best case: numbers from all other folds": Model(full, j, tr, g)}
            Z = [rows(P[i]["t"], P[i]["y"][:, j], P[i]["m"][:, j], X.spaced(P[i]["t"], g), np.arange(1, len(P[i]["t"]))) for i in tr[:50]]
            B = boost(np.concatenate([a for a, _ in Z]), np.concatenate([b for _, b in Z]))
            for i in np.flatnonzero(fold == f):
                d, E = P[i], {}
                r = X.spaced(d["t"], g)
                for name, mod in mods.items():
                    E[name], h, e = mod(d, g)
                    cover += [(name, g, j, i, x, y) for x, y in zip(np.abs(E[name] - e["truth"]) <= h, h)]
                k, y = e["n"], d["y"][:, j]
                E[BASE[0]], E[BASE[1]], E[BASE[2]] = e["held"], e["mean"], np.array([y[r][max(0, a - 3):a].mean() for a in k])
                E["boosting, all readings of 50 ICU people"] = e["held"] + B.predict(rows(d["t"], y, d["m"][:, j], r, np.arange(1, len(d["t"])))[0])
                age, line = d["t"][1:] - d["t"][r][k - 1], d["art"][1:, j]
                for name in M:
                    out += [(name, g, j, i, a, v, u - v, u - s, w) for a, (u, v, s, w) in enumerate(zip(E[name], e["truth"], line, age))]
        print(f"  {'SBP' if j == 0 else 'DBP'} fold {f + 1} done, {time.time() - T0:.0f} s", flush=True)
A = pd.DataFrame(out, columns=["method", "gap", "bp", "person", "k", "truth", "e", "line", "age"])
A["a"] = A.e.abs()
T, W = A.groupby(["method", "gap", "person", "bp"]).a.mean().unstack(), {m: A[A.method == m].set_index(["gap", "bp", "person", "k"]).a.sort_index() for m in M}
people = np.sort(A.person.unique())
boot = rng.integers(0, len(people), (3000, len(people)))
head = " | ".join(NAME[g] for g in GAPS) + " |\n|" + "---|" * 5
print("\nSBP / DBP error (mmHg), judged by the next real cuff reading\n| method | " + head)
for m in M:
    print(f"| {m} | " + " | ".join(f"{T.loc[(m, g)][0].mean():.1f} / {T.loc[(m, g)][1].mean():.1f}" for g in GAPS) + " |")
for ref in (BASE[0], BASE[2]):
    print(f"\nSBP error minus '{ref}' (95% interval); people more than 2 mmHg worse in SBP or DBP [share by chance]; more than 5 mmHg worse\n| method | " + head)
    for m in M:
        if m == ref:
            continue
        c = []
        for g in GAPS:
            d = (T.loc[(m, g)] - T.loc[(ref, g)]).loc[people].values
            lo, hi = np.percentile(d[:, 0][boot].mean(1), [2.5, 97.5])
            z = [(W[m].loc[(g, j)] - W[ref].loc[(g, j)]) for j in (0, 1)]
            by, v = [x.index.get_level_values(0).values for x in z], [x.values for x in z]
            n, ch = np.maximum(np.bincount(by[0], minlength=len(P)), 1), []
            for _ in range(100):
                s = rng.choice([-1., 1.], len(v[0]))
                ch.append(np.mean(((np.bincount(by[0], s * v[0], minlength=len(P)) / n > 2) | (np.bincount(by[1], s * v[1], minlength=len(P)) / n > 2))[people]))
            c.append(f"{d[:, 0].mean():+.2f} ({lo:+.2f} to {hi:+.2f}); {(d > 2).any(1).mean():.0%} [{np.mean(ch):.0%}]; {(d > 5).any(1).mean():.0%}")
        print(f"| {m} | " + " | ".join(c) + " |")
bins, tags = [0, 20, 40, 75, 150, 1e9], ["under 20 min", "20-40", "40-75", "75-150", "over 150"]
A["ab"] = pd.cut(A.age, bins, labels=tags)
print("\nSBP error by the age of the last reading (all gaps together, each person once per cell)\n| method | " + " | ".join(tags) + " |\n|" + "---|" * 6)
Z = A[A.bp == 0].groupby(["method", "ab", "person"], observed=True).a.mean().groupby(["method", "ab"], observed=True).mean()
for m in M:
    print(f"| {m} | " + " | ".join(f"{Z.loc[(m, t)]:.1f}" for t in tags) + " |")
print("| people | " + " | ".join(str(A[(A.ab == t) & (A.method == M[0])].person.nunique()) for t in tags) + " |")
C = pd.DataFrame(cover, columns=["method", "gap", "bp", "person", "inside", "half"]).groupby(["method", "gap", "bp"])[["inside", "half"]].mean()
print("\n90% interval for the next cuff reading: share inside, half width; SBP | DBP\n| method | " + head)
for m in M[4:]:
    print(f"| {m} | " + " | ".join(f"{C.loc[(m, g, 0)].inside:.0%}, {C.loc[(m, g, 0)].half:.0f} \\| {C.loc[(m, g, 1)].inside:.0%}, {C.loc[(m, g, 1)].half:.0f}" for g in GAPS) + " |")
S = A[(A.bp == 0) & (A.gap == 60)]
print("\nSBP reading minus truth and mean size of the error, 60 min apart, by true SBP: under 100 | 100-140 | over 140")
for m in M:
    q = S[S.method == m]
    print(f"  {m}: " + " | ".join(f"{q[(q.truth >= a) & (q.truth < b)].e.mean():+.1f}, {q[(q.truth >= a) & (q.truth < b)].a.mean():.1f}" for a, b in ((0, 100), (100, 140), (140, 400))))
A["b"] = A.line.abs()
n = A[(A.method == M[0]) & (A.gap == 0) & A.b.notna()].groupby(["person", "bp"]).size().unstack().min(axis=1)
who = np.sort(n[n >= 3].index.values)
U = A[A.person.isin(who)].groupby(["method", "gap", "person", "bp"]).b.mean().unstack()
two = rng.integers(0, len(who), (3000, len(who)))
print(f"\nJudged by the arterial line at the same moment, {len(who)} people: SBP / DBP error; SBP error minus the last reading held (95% interval)\n| method | " + head)
for m in M:
    c = []
    for g in GAPS:
        d = (U.loc[(m, g)][0] - U.loc[(M[0], g)][0]).loc[who].values
        lo, hi = np.nanpercentile(np.nanmean(d[two], 1), [2.5, 97.5])
        c.append(f"{U.loc[(m, g)][0].mean():.1f} / {U.loc[(m, g)][1].mean():.1f}" + (f"; {np.nanmean(d):+.2f} ({lo:+.2f} to {hi:+.2f})" if m != M[0] else ""))
    print(f"| {m} | " + " | ".join(c) + " |")
L = pd.DataFrame(learned, columns=["bp", "gap", "n", *X.NAMES])
for j in (0, 1):
    p = {k: float(v) for k, v in X.unpack(theta[j]).items()}
    f = lambda r: ", ".join(f"{k} {(r[k] ** .5 if k[0] == 's' else r[k]):.1f}" for k in X.NAMES)
    print(f"\n{'SBP' if j == 0 else 'DBP'} numbers, surgery: {f(p)}")
    for (g, n), q in L[(L.bp == j) & L.gap.isin([0, 60])].groupby(["gap", "n"]):
        print(f"   this place, {NAME[g]}, {n} (median of folds): {f(q[X.NAMES].median())}")
print(f"DONE {time.time() - T0:.0f} s")
