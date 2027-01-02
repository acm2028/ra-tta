"""Experiment 2, pilot step K (development only): which part of the chosen method does the work? Same people as step J, after its decision.

The chosen method (the place learns its own 14 numbers) against versions of itself, person by person: ECG and PPG or PPG alone or no signals, with and without the
person's own speed, with 0 to 100 people to learn from, and with numbers learned earlier from the 376 people of step E. Also: does the method warn of a low or high next
reading better than the last reading does (weak point 2 of step I)? This describes the method. It decides nothing.
Functions: the same text as in 12_rethink.py."""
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


def people(path):
    D = np.load(path)
    off = np.r_[0, np.cumsum(D["n"])]
    return [{k: D[k][a:b].astype(float) for k in ("t", "y", "m", "art")} for a, b in zip(off[:-1], off[1:])]


def seq(d, j, g):
    r = X.spaced(d["t"], g)[:24]
    return d["t"][r] - d["t"][0], d["y"][r, j], d["m"][r, j]


BOTH, ALONE, OLD = (people(find(v, f"/kaggle/input/**/{f}/people.npz")) for v, f in (("EXP2_BOTH", "exp2_fresh_icu"), ("EXP2_ALONE", "exp2_fresh_icu_ppg"), ("EXP2_OLD", "exp2_real_icu")))
rng = np.random.default_rng(20261232)
SUR = surgery()
theta = {j: X.fit(draws(SUR, j, rng), 8.) for j in (0, 1)}
print(f"{len(BOTH)} people of step J, {len(OLD)} of step E; surgery numbers learned ({time.time() - T0:.0f} s)", flush=True)
COUNTS, GAPS = [0, 5, 10, 25, 50, 100], [30, 60, 120]
HELD, FULL, PPG, ZERO = "last reading held", "ECG and PPG, 50 people", "PPG alone, 50 people", "PPG alone, 0 people"
NONE, SAME, HIST = "no signals, 50 people", "ECG and PPG, 50 people, one speed for everybody", "ECG and PPG, learned earlier from the 376 people of step E"
fold, out, warn = rng.permutation(np.arange(len(BOTH)) % 4), [], []


def judge(name, mod, src, te, g, j):
    for i in te:
        c, h, e = mod(src[i], g)
        if j == 0 and g == 60 and name in (FULL, PPG):
            warn.extend((name, i, *v) for v in zip(e["truth"], c, h / 1.645, e["held"]))
        out.append((name, g, j, i, np.abs(c - e["truth"]).mean(), (np.abs(c - e["truth"]) <= h).mean(), h.mean()))
        if name == HIST:
            out.append((HELD, g, j, i, np.abs(e["held"] - e["truth"]).mean(), np.nan, np.nan))


for j in (0, 1):                                                     # P: the people from whom a Model learns
    for g in GAPS:
        P = OLD
        judge(HIST, Model(refit([seq(d, j, g) for d in OLD], theta[j]), j, np.arange(len(OLD)), g), BOTH, range(len(BOTH)), g, j)
    print(f"  {'SBP' if j == 0 else 'DBP'}: learned earlier, done, {time.time() - T0:.0f} s", flush=True)
    for f in range(4):
        tr, te = rng.permutation(np.flatnonzero(fold != f)), np.flatnonzero(fold == f)
        for g in GAPS:
            P = BOTH
            th = refit([seq(P[i], j, g) for i in tr[:50]], theta[j])
            for name, kw in ((FULL, {}), (NONE, {"silent": True}), (SAME, {"personal": False})):
                judge(name, Model(th, j, tr[:50], g, **kw), BOTH, te, g, j)
            P = ALONE
            for n in COUNTS:
                judge(f"PPG alone, {n} people", Model(refit([seq(P[i], j, g) for i in tr[:n]], theta[j]) if n else theta[j], j, tr[:n], g), ALONE, te, g, j)
        print(f"  {'SBP' if j == 0 else 'DBP'} fold {f + 1} done, {time.time() - T0:.0f} s", flush=True)
A = pd.DataFrame(out, columns=["method", "gap", "bp", "person", "a", "inside", "half"])
T, who = A.set_index(["method", "gap", "bp", "person"]).a, np.arange(len(BOTH))
boot = rng.integers(0, len(who), (4000, len(who)))
head = " | ".join(f"{g} min apart" for g in GAPS) + " |\n|" + "---|" * (len(GAPS) + 1)
NAMES = [HELD] + [f"PPG alone, {n} people" for n in COUNTS] + [FULL, NONE, SAME, HIST]
print("\nSBP / DBP error (mmHg), judged by the next real cuff reading; SBP minus the last reading held (95% interval); people more than 2 mmHg worse in SBP or DBP\n| method | " + head)
diff = lambda a, b, g, j=0: (T.loc[(a, g, j)] - T.loc[(b, g, j)]).loc[who].values
ci = lambda d: f"{d.mean():+.2f} ({np.percentile(d[boot].mean(1), 2.5):+.2f} to {np.percentile(d[boot].mean(1), 97.5):+.2f})"
for m in NAMES:
    print(f"| {m} | " + " | ".join(f"{T.loc[(m, g, 0)].mean():.1f} / {T.loc[(m, g, 1)].mean():.1f}" + ("" if m == HELD else f"; {ci(diff(m, HELD, g))}; {((diff(m, HELD, g) > 2) | (diff(m, HELD, g, 1) > 2)).mean():.0%}") for g in GAPS) + " |")
print("\nWhat each part adds: SBP error of the first minus the second (95% interval)\n| pair | " + head)
for a, b, words in ((FULL, NONE, "ECG and PPG against no signals"), (PPG, NONE, "PPG alone against no signals"), (PPG, FULL, "PPG alone against ECG and PPG"), (FULL, SAME, "the person's own speed against one speed for all"), (PPG, ZERO, "50 people of this place against none"),
                    (HIST, FULL, "numbers of the 376 earlier people against 50 people of the group")):
    print(f"| {words} | " + " | ".join(ci(diff(a, b, g)) for g in GAPS) + " |")
C = A.dropna().groupby(["method", "gap", "bp"])[["inside", "half"]].mean()
print("\n90% interval: share inside, half width, SBP: " + "; ".join(f"{m}: " + ", ".join(f"{C.loc[(m, g, 0)].inside:.0%} {C.loc[(m, g, 0)].half:.0f}" for g in GAPS) for m in (PPG, FULL)))


def area(x, y):
    """How often a reading with the event is ranked above one without (AUROC)."""
    r = pd.Series(x).rank().values
    n = y.sum()
    return (r[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


V = pd.DataFrame(warn, columns=["method", "person", "truth", "c", "sd", "held"])
where = [np.flatnonzero(V[V.method == FULL].person.values == i) for i in who]
print("\nDoes it warn? One reading every 60 min; ranking of the next SBP reading (AUROC, 95% interval over people)\n| next reading | how many | last reading held | " + FULL + " | " + PPG + " | " + PPG + " minus held |\n|" + "---|" * 6)
from scipy.stats import norm  # noqa: E402
for words, L, low in (("below 90 mmHg", 90, True), ("below 100 mmHg", 100, True), ("above 140 mmHg", 140, False), ("above 160 mmHg", 160, False)):
    a = V[V.method == FULL]
    y = (a.truth < L).values if low else (a.truth > L).values
    sign = -1 if low else 1
    score = {"held": sign * a.held.values, **{m: norm.cdf(sign * (V[V.method == m].c.values - L) / V[V.method == m].sd.values) for m in (FULL, PPG)}}
    B = []
    for _ in range(400):
        k = np.concatenate([where[i] for i in rng.integers(0, len(where), len(where))])
        B.append([area(v[k], y[k]) for v in score.values()])
    B = np.array(B)
    f = lambda v, q: f"{v:.3f} ({np.percentile(q, 2.5):.3f} to {np.percentile(q, 97.5):.3f})"
    full = [area(v, y) for v in score.values()]
    print(f"| {words} | {y.sum()} of {len(y)} | " + " | ".join(f(v, B[:, n]) for n, v in enumerate(full)) + f" | {full[2] - full[0]:+.3f} ({np.percentile(B[:, 2] - B[:, 0], 2.5):+.3f} to {np.percentile(B[:, 2] - B[:, 0], 97.5):+.3f}) |")
print(f"DONE {time.time() - T0:.0f} s")
