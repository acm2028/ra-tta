"""Experiment 2, pilot step F (development only, same used ICU patients and real cuff readings as step E).

1. How long is a cuff reading worth something? Error by the age of the last reading.
2. Safety: 'keep the last reading' becomes one of the experts inside the method, with at least 10% of the starting weight. The total log score of the mixture can
   then never fall more than ln(10) = 2.3 below that of the kept reading, whatever this person does.
3. Change over time: after every reading a small part of the weight goes back to the hospital's shares (fixed share), so a person who changes is followed.
4. How many people look 'harmed' by chance alone? The two errors of every reading are swapped at random.
5. Stronger competitors with the same readings: gradient boosting trained on surgery, or on the cuff readings of the same 50 ICU people; the last reading plus the network's change.
Nothing here decides about go or stop; step E does."""
import glob
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent))
import exp2lib as X  # noqa: E402

T0, GAPS, NAME = time.time(), [0, 30, 60, 120], {0: "every reading", 30: "30 min apart", 60: "60 min apart", 120: "120 min apart"}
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


# ------------------------------------------------------------------ the kept reading as experts of the mixture
KEEP = [(a, d) for d in (.25, 1.) for a in X.RESTLESS]


def add_keep(d, th, t, y, tq):
    """Twelve experts that keep the last reading; they differ in how fast they think it ages and in the cuff's noise."""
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


def weights(d, mu, pi, back=0.):
    """Weights before every reading; with back > 0 a part of the weight returns to the hospital's shares after each reading."""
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


# ------------------------------------------------------------------ boosting: the usual way to use a reading, its age and the signals
def rows(t, y, m, r, q):
    """Features for moments q from readings r (indices): last reading, its age, mean and spread so far, how many, network now and its change since the reading."""
    k = np.searchsorted(t[r], t[q] - 1e-9, side="left")
    ok = k > 0
    k, q = k[ok], q[ok]
    last = r[k - 1]
    cum = np.cumsum(y[r]) / np.arange(1, len(r) + 1)
    sd = np.array([y[r][:c].std() for c in k])
    return np.c_[y[last], t[q] - t[last], cum[k - 1], sd, k, m[q], m[q] - m[last]], y[q] - y[last], q


def boost(F, z):
    return HistGradientBoostingRegressor(loss="absolute_error", max_iter=150, learning_rate=.06, max_leaf_nodes=8, min_samples_leaf=30, l2_regularization=5., random_state=0).fit(F, z)


# ------------------------------------------------------------------ load
D = np.load(find("EXP2_PEOPLE", "/kaggle/input/**/exp2_real_icu/people.npz"))
off = np.r_[0, np.cumsum(D["n"])]
P = [{k: D[k][a:b].astype(float) for k in ("t", "y", "m", "art")} for a, b in zip(off[:-1], off[1:])]
print(f"{len(P)} people, {off[-1]} real cuff readings")
rng = np.random.default_rng(20261231)
SUR, theta, shares = surgery(), {}, {}
for j in (0, 1):
    theta[j] = X.fit(draws(SUR, j, rng), 8.)
    ty, lab = X.make_types(theta[j], (.25, 1.))
    tab = {}
    for i, (q, Y, R) in enumerate(SUR):
        r = X.spaced(q.astype(float), 30)
        e = X.entry(ty, q[r], Y[q[r], j] + rng.normal(0, 8, len(r)), R[q[r], j], q[1:], R[q[1:], j], Y[q[1:], j])
        tab[i] = add_keep(e, theta[j], q[r].astype(float), e["y"], q[1:].astype(float))
    shares[j] = X.hospital(tab, range(len(SUR)), theta[j][:2].numpy(), np.full(len(lab) + len(KEEP), 1 / (len(lab) + len(KEEP))), strength=2)[1]
    print(f"{'SBP' if j == 0 else 'DBP'}: share of the 'keep the last reading' experts in surgery {shares[j][len(lab):].sum():.0%} ({time.time() - T0:.0f} s)", flush=True)
B0 = {}
for j in (0, 1):
    F, Z = [], []
    for q, Y, R in SUR:
        r = X.spaced(q.astype(float), 30)
        y = Y[q, j].copy(); y[r] += rng.normal(0, 8, len(r))
        f, z, k = rows(q.astype(float), y, R[q, j], r, np.setdiff1d(np.arange(len(q))[::3], r))
        F.append(f); Z.append(z)
    B0[j] = boost(np.concatenate(F), np.concatenate(Z))

M = ["last reading held", "mean of all readings", "mean of the last three readings", "last reading + change of the network", "boosting, copied from surgery", "boosting, trained on 50 ICU people", "trust copied from surgery",
     "adaptive trust (step E)", "+ keep-expert, at least 10%", "+ keep-expert and following change (2%)", "+ keep-expert and following change (5%)", "+ keep-expert, PPG and ECG switched off"]
fold, out, cover = rng.permutation(np.arange(len(P)) % 4), [], []
for j in (0, 1):
    th = theta[j]
    ty, lab = X.make_types(th, (.25, 1.))
    K, mu0 = len(lab), th[:2].numpy()
    keep = np.r_[np.zeros(K, bool), np.ones(len(KEEP), bool)]
    noise2 = np.r_[np.exp(2 * ty[:, X.AT["sR"]].numpy()), [c * np.exp(2 * float(th[X.AT["sR"]])) for _, c in KEEP]]
    main = (np.r_[lab, np.full((len(KEEP), 4), -1)] == [1, 1, 1, 1]).all(1).astype(float)
    silent = np.r_[lab[:, 2] == 0, np.ones(len(KEEP), bool)]
    no_keep = shares[j] * ~keep / shares[j][~keep].sum()
    for g in GAPS:
        tab = {}
        for i, d in enumerate(P):
            r, q = X.spaced(d["t"], g), np.arange(1, len(d["t"]))
            e = X.entry(ty, d["t"][r], d["y"][r, j], d["m"][r, j], d["t"][q], d["m"][q, j], d["y"][q, j])
            tab[i] = add_keep(e, th, d["t"][r], d["y"][r, j], d["t"][q])
            tab[i]["age"], tab[i]["r"] = d["t"][q] - d["t"][r][e["n"] - 1], r
        for f in range(4):
            tr = rng.permutation(np.flatnonzero(fold != f))[:50]
            muA, piA = X.hospital(tab, tr, mu0, no_keep)
            muB, piB = X.hospital(tab, tr, mu0, shares[j])
            piB = floor(piB, keep)
            muC, piC = X.hospital(tab, tr, mu0, shares[j], allowed=silent)
            piC = floor(piC, keep)
            FZ = [rows(P[i]["t"], P[i]["y"][:, j], P[i]["m"][:, j], tab[i]["r"], np.arange(1, len(P[i]["t"]))) for i in tr]
            B1 = boost(np.concatenate([a for a, _, _ in FZ]), np.concatenate([b for _, b, _ in FZ]))
            for i in np.flatnonzero(fold == f):
                d, p = tab[i], P[i]
                if len(d["truth"]) < 3:
                    continue
                n, r = d["n"], d["r"]
                Fe = rows(p["t"], p["y"][:, j], p["m"][:, j], r, np.arange(1, len(p["t"])))[0]
                step = p["m"][1:, j] - p["m"][r, j][n - 1]
                E = [d["held"], d["mean"], np.array([d["y"][max(0, k - 3):k].mean() for k in n]), d["held"] + np.nan_to_num(step), d["held"] + B0[j].predict(Fe), d["held"] + B1.predict(Fe), answer(d, np.repeat(main[:, None], len(n), 1), mu0, noise2)[0]]
                for name, (mu, pi, back) in zip(M[7:], ((muA, piA, 0.), (muB, piB, 0.), (muB, piB, .02), (muB, piB, .05), (muC, piC, 0.))):
                    c, h = answer(d, weights(d, mu, pi, back), mu, noise2)
                    E.append(c)
                    cover += [(name, g, j, i, a, abs(x - y) <= w, w) for x, y, w, a in zip(c, d["truth"], h, d["age"])]
                for name, e in zip(M, E):
                    out += [(name, g, j, i, k, a, x - y, y) for k, (x, y, a) in enumerate(zip(e, d["truth"], d["age"]))]
A = pd.DataFrame(out, columns=["method", "gap", "bp", "person", "k", "age", "e", "truth"])
A["a"] = A.e.abs()
print(f"all methods done after {time.time() - T0:.0f} s", flush=True)
T = A.groupby(["method", "gap", "person", "bp"]).a.mean().unstack()
people = np.sort(A.person.unique())
boot = rng.integers(0, len(people), (3000, len(people)))
print("\nSBP / DBP error (mmHg), judged by the next real cuff reading\n| method | " + " | ".join(NAME[g] for g in GAPS) + " |\n|" + "---|" * 5)
for m in M:
    print(f"| {m} | " + " | ".join(f"{T.loc[(m, g)][0].mean():.1f} / {T.loc[(m, g)][1].mean():.1f}" for g in GAPS) + " |")
# harm, and what chance alone would show
W = {m: A[A.method == m].set_index(["gap", "bp", "person", "k"]).a.sort_index() for m in M}
print("\nSBP error minus the held reading (95% interval); people more than 2 mmHg worse than holding in SBP or DBP, in brackets the share that chance alone would give; more than 5 mmHg worse\n| method | " + " | ".join(NAME[g] for g in GAPS) + " |\n|" + "---|" * 5)
for m in M[1:]:
    c = []
    for g in GAPS:
        d = (T.loc[(m, g)] - T.loc[(M[0], g)]).loc[people].values
        lo, hi = np.percentile(d[:, 0][boot].mean(1), [2.5, 97.5])
        z = [(W[m].loc[(g, j)] - W[M[0]].loc[(g, j)]) for j in (0, 1)]
        by = [x.index.get_level_values(0).values for x in z]
        v = [x.values for x in z]
        n = np.maximum(np.bincount(by[0], minlength=len(P)), 1)
        ch = []
        for _ in range(200):
            s = rng.choice([-1., 1.], len(v[0]))
            ch.append(np.mean(((np.bincount(by[0], s * v[0], minlength=len(P)) / n > 2) | (np.bincount(by[1], s * v[1], minlength=len(P)) / n > 2))[people]))
        c.append(f"{d[:, 0].mean():+.2f} ({lo:+.2f} to {hi:+.2f}); {(d > 2).any(1).mean():.0%} [{np.mean(ch):.0%}]; {(d > 5).any(1).mean():.0%}")
    print(f"| {m} | " + " | ".join(c) + " |")
# the age of a reading
bins, tags = [0, 20, 40, 75, 150, 1e9], ["under 20 min", "20-40", "40-75", "75-150", "over 150"]
A["ab"] = pd.cut(A.age, bins, labels=tags)
print("\nError by the age of the last reading (all input gaps together, each person counts once per cell), SBP\n| method | " + " | ".join(tags) + " |\n|" + "---|" * 6)
Z = A[A.bp == 0].groupby(["method", "ab", "person"], observed=True).a.mean().groupby(["method", "ab"], observed=True).mean()
cnt = A[(A.bp == 0) & (A.method == M[0])].groupby("ab", observed=True).person.nunique()
for m in M:
    print(f"| {m} | " + " | ".join(f"{Z.loc[(m, t)]:.1f}" for t in tags) + " |")
print("| people | " + " | ".join(str(cnt[t]) for t in tags) + " |")
C = pd.DataFrame(cover, columns=["method", "gap", "bp", "person", "age", "inside", "half"])
C["ab"] = pd.cut(C.age, bins, labels=tags)
print("\n90% interval: how often it holds the next cuff reading, and half width in mmHg, SBP, by age of the last reading\n| method | " + " | ".join(tags) + " | all SBP | all DBP |\n|" + "---|" * 8)
for m in M[7:]:
    q = C[(C.method == m) & (C.bp == 0)]
    print(f"| {m} | " + " | ".join(f"{q[q.ab == t].inside.mean():.0%}, {q[q.ab == t].half.mean():.0f}" for t in tags) + f" | {q.inside.mean():.0%}, {q.half.mean():.0f} | {C[(C.method == m) & (C.bp == 1)].inside.mean():.0%}, {C[(C.method == m) & (C.bp == 1)].half.mean():.0f} |")
S = A[(A.bp == 0) & (A.gap == 60)]
print("\nSBP reading minus truth and mean error, inputs 60 min apart, by true SBP: under 100 | 100-140 | over 140")
for m in (M[0], M[5], M[6], M[7], M[8]):
    q = S[S.method == m]
    print(f"  {m}: " + " | ".join(f"{q[(q.truth >= a) & (q.truth < b)].e.mean():+.1f}, {q[(q.truth >= a) & (q.truth < b)].a.mean():.1f}" for a, b in ((0, 100), (100, 140), (140, 400))))
# how long a reading is worth more than the person's own average, from the numbers learned on real cuff readings
life = {}
for where, seqs in (("ICU, real cuff", {j: [(d["t"][:24] - d["t"][0], d["y"][:24, j], d["m"][:24, j]) for d in P] for j in (0, 1)}),):
    for j in (0, 1):
        life[where, j] = X.fit(seqs[j], 6.)
for j in (0, 1):
    life["surgery, arterial line", j] = theta[j]
grid = np.arange(0, 1441, 1.)
print("\nFrom the fitted numbers: SD between people, SD within a person, noise of one cuff reading; correlation of a person's BP with itself after 15/30/60/120/240 min; minutes until the last reading is a worse guess than the person's own average")
for (where, j), th in sorted(life.items()):
    p = {k: float(v) for k, v in X.unpack(th).items()}
    s2 = p["s1"] + p["s2"]
    rho = (p["s1"] * np.exp(-grid / p["t1"]) + p["s2"] * np.exp(-grid / p["t2"])) / s2
    r2 = 64. if where.startswith("surgery") else p["sR"]
    worse = np.flatnonzero(2 * s2 * (1 - rho) + r2 > s2)
    print(f"  {'SBP' if j == 0 else 'DBP'}, {where}: {p['sA'] ** .5:.1f}, {s2 ** .5:.1f}, {r2 ** .5:.1f}; " + "/".join(f"{rho[int(k)]:.2f}" for k in (15, 30, 60, 120, 240)) + f"; {int(grid[worse[0]]) if len(worse) else 'never'}")
# what a device would need
d = max(P, key=lambda d: len(d["t"]))
n, t1 = min(24, len(d["t"]) - 1), time.time()
X.torch.set_num_threads(1)
ty, lab = X.make_types(theta[0], (.25, 1.))
for _ in range(20):
    e = X.entry(ty, d["t"][:n], d["y"][:n, 0], d["m"][:n, 0], d["t"][n:n + 1], d["m"][n:n + 1, 0], d["y"][n:n + 1, 0])
    X.weights(e, theta[0][:2].numpy(), shares[0][:len(lab)])
print(f"\none new estimate from {n} readings with {len(lab)} variants, done from scratch on one processor core: {(time.time() - t1) / 20 * 1000:.0f} ms | numbers kept per person: {3 * n} readings and times, {len(lab) + len(KEEP)} weights per BP value | sent to the hospital per person: {len(lab) + len(KEEP) + 2} numbers per BP value, no signal")
print(f"DONE {time.time() - T0:.0f} s")
