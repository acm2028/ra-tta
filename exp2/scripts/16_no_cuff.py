"""Experiment 2, pilot step M (analysis only, on people of experiment 1 that are already used up): people without a cuff, and what each part of the method is worth.

M1. The same frozen method, but the person has 0, 1, 2, 3 or 5 cuff readings at the start of the stay and none later. Every variant is judged on the same later
    readings (from the sixth on). With 0 readings the person gets the network plus what 50 other people of the place taught (volunteers with a cuff).
M2. Parts, one reading an hour: number of experts, reset share, share of the experts that keep the last reading, which of the 14 numbers the place must learn,
    and own weights against the weights learned on another person (is there really something personal to learn?).
M3. Safety: error by the size of the LAST reading (known at the time), error of the 20% least certain estimates, true harm after taking out reading noise.

RULES, fixed on 29 December 2026 before any result of this script. They only decide what version 2 of the plan proposes; no code of the method is changed.
(a) Without any own cuff reading the plan may show a number only if the SBP error is at least 0.5 mmHg below the constant value, 95% interval below 0.
    Otherwise it shows a range and an average over many days, no number.
(b) A part is proposed for removal if the smaller version is at most 0.05 mmHg worse in SBP, the upper end of the 95% interval is at most +0.10, and the share of
    people more than 2 mmHg worse than the last reading held rises by at most 1 point.
(c) "Learns the person's own ageing speed" stays a claim only if own weights beat the weights of another person, 95% interval below 0."""
import glob
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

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


def few(ty, th, t, y, m, k):
    """All readings of a person as moments to estimate; only the first k cuff readings are ever seen, the network's values always. As X.person and add_keep."""
    n, K, p = len(t), len(ty), {a: v[:, None, None] for a, v in X.unpack(ty).items()}
    D64, sy = X.D64, (np.arange(n) < k).astype(float)
    seen = np.ones(2 * n); seen[0::2], seen[1::2] = np.isfinite(m), sy
    sn, tt = torch.tensor(seen, dtype=D64), torch.tensor(t, dtype=D64)
    L = torch.linalg.cholesky(X.joint(p, tt, sn))
    rhs = np.zeros((2 * n, 3))
    rhs[0::2, 0], rhs[1::2, 0], rhs[1::2, 1], rhs[0::2, 2] = np.nan_to_num(m), y * sy, sy, seen[0::2]
    U = torch.linalg.solve_triangular(L, torch.tensor(rhs, dtype=D64).expand(K, -1, -1), upper=False)
    G, S = U[:, 1::2].numpy()[:, :k], torch.log(torch.diagonal(L, dim1=-2, dim2=-1))[:, 1::2].numpy()[:, :k]
    bb, bm, mm = X.cov(p, (tt[:, None] - tt[None]).abs())
    kb, km = torch.zeros(K, 2 * n, n, dtype=D64), torch.zeros(K, 2 * n, n, dtype=D64)
    kb[:, 1::2], kb[:, 0::2], km[:, 1::2], km[:, 0::2] = bb, bm, bm, mm
    V = torch.linalg.solve_triangular(L, torch.cat([kb, km], 2) * sn[:, None], upper=False)
    before = torch.tensor((np.repeat(t, 2)[:, None] < t[None] - 1e-9).astype(float), dtype=D64)
    Vb, Vm = V[..., :n] * before, V[..., n:] * before
    b0, c0, m0 = (v[..., 0] for v in X.cov(p, torch.zeros(1, 1, dtype=D64)))
    c, vm = c0 - (Vb * Vm).sum(1), m0 + p["sW"][..., 0] - (Vm ** 2).sum(1)
    gain = c / vm * torch.tensor(np.isfinite(m).astype(float), dtype=D64)
    Mb, Mm = torch.einsum("ket,kei->kti", Vb, U), torch.einsum("ket,kei->kti", Vm, U)
    Q = torch.stack([Mb[..., 0] + gain * (torch.tensor(np.nan_to_num(m), dtype=D64) - Mm[..., 0]), 1 - Mb[..., 1] + gain * Mm[..., 1], -Mb[..., 2] - gain * (1 - Mm[..., 2])], 2)
    d = {"G": G, "S": S, "Q": Q.numpy(), "V": (b0 - (Vb ** 2).sum(1) - gain * c).numpy(), "n": np.minimum(np.arange(n), k)}
    if not k:                                                        # nothing to keep: the keep experts say the average of the place, and get no weight
        E = len(KEEP)
        return {**d, "G": np.zeros((K + E, 0, 3)), "S": np.zeros((K + E, 0)), "Q": np.concatenate([d["Q"], np.tile([0., 1., 0.], (E, n, 1))]), "V": np.concatenate([d["V"], np.ones((E, n))])}
    e = {**d, "n": np.maximum(d["n"], 1)}                            # the first moment itself is never judged
    return {**add_keep(e, th, t[:k], y[:k], t), "n": d["n"]}


def refit_some(seqs, start, free):
    """As refit, but only the numbers in `free` may move."""
    mask = torch.tensor([n in free for n in X.NAMES], dtype=X.D64)
    n = max(len(s[0]) for s in seqs)
    t, y, m, sy, sm = (np.zeros((len(seqs), n)) for _ in range(5))
    for a, (q, r, v) in enumerate(seqs):
        k = len(q)
        t[a, :k], y[a, :k], sy[a, :k], m[a, :k], sm[a, :k] = q, r, 1, np.nan_to_num(v), np.isfinite(v)
    D64 = X.D64
    tt, seen = torch.tensor(t, dtype=D64), torch.tensor(np.stack([sm, sy], 2).reshape(len(t), 2 * n), dtype=D64)
    z, is_y = torch.tensor(np.stack([m, y], 2).reshape(len(t), 2 * n), dtype=D64), torch.tensor(np.tile([0., 1.], n), dtype=D64)
    move = torch.zeros(14, dtype=D64, requires_grad=True)
    opt, scale = torch.optim.Adam([move], lr=.05), torch.tensor([20., 20.] + [1.] * 12, dtype=D64)
    for s in range(300):
        th = start + move * mask
        p = {k: v[..., None, None] for k, v in X.unpack(th).items()}
        L = torch.linalg.cholesky(X.joint(p, tt, seen))
        u = torch.linalg.solve_triangular(L, ((z - th[0] * is_y - th[1] * (1 - is_y)) * seen)[..., None], upper=False)[..., 0]
        nll = (.5 * torch.clamp(u ** 2, max=25.) + torch.log(torch.diagonal(L, dim1=-2, dim2=-1))) * seen
        loss = (nll * (is_y + .1 * (1 - is_y))).sum() + .5 * (((th - start) / scale) ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
        if s == 210:
            opt.param_groups[0]["lr"] = .015
    return (start + move * mask).detach()


def area(x, y):
    r = pd.Series(x).rank().values
    n = y.sum()
    return (r[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n)) if 0 < n < len(y) else np.nan


ALONE = people(find("EXP2_ALONE", "/kaggle/input/**/exp2_fresh_icu_ppg/people.npz"))
rng = np.random.default_rng(20261233)
SUR = surgery()
theta = {j: X.fit(draws(SUR, j, rng), 8.) for j in (0, 1)}
FEW, FROM, VOL = [0, 1, 2, 3, 5], 5, [5, 10, 25, 100]
P = ALONE
print("RULES" + __doc__.split("RULES")[1].replace("\n", " ") + f"\n\n{len(P)} people, network fed by PPG alone; surgery numbers learned ({time.time() - T0:.0f} s)", flush=True)
fold = rng.permutation(np.arange(len(P)) % 4)
one, parts, last, mean_of = [], [], [], []
long = [i for i, d in enumerate(P) if len(d["t"]) >= FROM + 3]
print(f"{len(long)} of them have at least {FROM + 3} readings; hours from the first to the last reading, quartiles: {np.percentile([(P[i]['t'][-1] - P[i]['t'][0]) / 60 for i in long], [25, 50, 75]).round(1).tolist()}")
SPREAD, TIME, SIG = ["sA", "s1", "s2", "sR"], ["t1", "t2"], ["gA", "gD", "sO", "sE", "tE", "sW"]
SETS = {"means and shares only": [], "+ the four spreads": ["mu_b", "mu_m"] + SPREAD, "+ spreads and speeds": ["mu_b", "mu_m"] + SPREAD + TIME, "+ spreads and signals": ["mu_b", "mu_m"] + SPREAD + SIG}
for j in (0, 1):
    for f in range(4):
        tr, te = rng.permutation(np.flatnonzero(fold != f)), np.flatnonzero(fold == f)
        who = tr[:50]
        # ------------------------------------------------------------ M1: 0 to 5 readings at the start
        th0 = refit([seq(P[i], j, 0) for i in who], theta[j])
        here, there = Model(th0, j, who, 0), Model(theta[j], j, who[:0], 0)
        crowd = {v: Model(refit([seq(P[i], j, 0) for i in tr[:v]], theta[j]), j, tr[:v], 0) for v in VOL}
        const = np.mean([P[i]["y"][:, j].mean() for i in who])
        for i in np.intersect1d(te, long):
            d = P[i]
            t, y, m = d["t"] - d["t"][0], d["y"][:, j], d["m"][:, j]
            q = np.arange(FROM, len(t))
            E, H, age = {"constant value of the place": np.full(len(q), const), "network as trained": np.where(np.isfinite(m[q]), m[q], const)}, {}, {}
            for k in FEW:
                for tag, mod in (("", here),) + (((" (numbers from surgery, no volunteers)", there), *((f" ({v} volunteers)", md) for v, md in crowd.items())) if k < 2 else ()):
                    e = few(mod.ty, mod.th, t, y, m, k)
                    pi = mod.pi if k else np.where(mod.keep, 0, mod.pi) / mod.pi[~mod.keep].sum()
                    c, h = answer(e, weights(e, mod.mu, pi, mod.back), mod.mu, mod.noise2)
                    name = f"method, {k} readings" + tag
                    E[name], H[name] = c[q], h[q]
                if k:
                    see = np.isfinite(m[:k])
                    off = (y[:k][see] - m[:k][see]).mean() if see.any() else np.nan
                    E[f"mean of the first {k}"], E[f"last of the first {k}"] = np.full(len(q), y[:k].mean()), np.full(len(q), y[k - 1])
                    E[f"network + offset of the first {k}"] = np.where(np.isfinite(m[q] + off), m[q] + off, y[:k].mean())
            e = here.table(d, 0)
            c, h = answer(e, weights(e, here.mu, here.pi, here.back), here.mu, here.noise2)
            E["every reading so far: last one held"], E["every reading so far: mean"], E["every reading so far: method"], H["every reading so far: method"] = e["held"][q - 1], e["mean"][q - 1], c[q - 1], h[q - 1]
            for name, v in E.items():
                a, h = np.abs(v - y[q]), H.get(name)
                one += [(name, j, i, (t[w] - t[0]) / 60, a[z], np.nan if h is None else a[z] <= h[z], np.nan if h is None else h[z]) for z, w in enumerate(q)]
                g = np.isfinite(m[q])
                r = np.corrcoef(v[g], y[q][g])[0, 1] if g.sum() >= 4 and np.ptp(v[g]) > 1e-9 and np.ptp(y[q][g]) > 0 else np.nan
                mean_of.append((name, j, i, v.mean(), y[q].mean(), r))
        # ------------------------------------------------------------ M2 and M3: one reading an hour
        G60 = 60
        th = refit([seq(P[i], j, G60) for i in who], theta[j])
        mod = Model(th, j, who, G60)
        lab = X.make_types(th, (.25, 1.))[1]
        K, keep = len(lab), mod.keep
        pi0 = np.r_[np.full(K, .9 / K), np.full(len(KEEP), .1 / len(KEEP))]
        T50 = {i: mod.table(P[i], G60) for i in who}
        yes = np.ones(K, bool)
        sp, si, no = lab[:, 1] == 1, lab[:, 2] == 1, lab[:, 3] == 1
        SUB = {"full: 108 + 12 experts": yes, "restless x speed x signals (54 + 12)": no, "restless x signals (18 + 12)": sp & no, "restless x speed (18 + 12)": si & no, "restless x cuff noise (12 + 12)": sp & si, "restless only (6 + 12)": sp & si & no}
        MIX = {}
        for name, s in SUB.items():
            mu, pi = X.hospital(T50, list(who), th[:2].numpy(), pi0, allowed=np.r_[s, np.ones(len(KEEP), bool)])
            MIX[name] = (mu, floor(pi, keep), .02)
        mu, pi = MIX["full: 108 + 12 experts"][:2]
        raw = X.hospital(T50, list(who), th[:2].numpy(), pi0)[1]
        for v in (0., .01, .05, .1):
            MIX[f"reset {v:.0%}"] = (mu, pi, v)
        for v in (0., .25, .5):
            MIX[f"keep experts at least {v:.0%}"] = (mu, floor(raw, keep, v) if v else raw, .02)
        E = {i: mod.table(P[i], G60) for i in te}
        some = {n: Model(refit_some([seq(P[i], j, G60) for i in who], theta[j], fr) if fr else theta[j], j, who, G60) for n, fr in SETS.items()}
        for i in te:
            e = E[i]
            ans = {n: answer(e, weights(e, a, b, c), a, mod.noise2) for n, (a, b, c) in MIX.items()}
            ans["place weights only, nothing learned about the person"] = answer(e, np.repeat(pi[:, None], len(e["n"]), 1), mu, mod.noise2)
            only = np.r_[(lab == 1).all(1), np.zeros(len(KEEP), bool)].astype(float)
            ans["one expert: the numbers of the place"] = answer(e, np.repeat(only[:, None], len(e["n"]), 1), mu, mod.noise2)
            pool = [z for z in te if z != i and E[z]["G"].shape[1] >= e["n"].max()] or [z for z in te if z != i]
            for turn in range(3):
                z = pool[rng.integers(len(pool))]
                w = weights({**E[z], "n": np.minimum(e["n"], E[z]["G"].shape[1])}, mu, pi)
                ans[f"weights of another person {turn}"] = answer(e, w, mu, mod.noise2)
            for n, md in some.items():
                c, h, _ = md(P[i], G60)
                ans["place learns: " + n] = (c, h)
            c0, h0 = ans["full: 108 + 12 experts"]
            for n, (c, h) in ans.items():
                parts.append((n, j, i, np.abs(c - e["truth"]).mean(), (np.abs(c - e["truth"]) <= h).mean(), h.mean()))
            parts.append(("last reading held", j, i, np.abs(e["held"] - e["truth"]).mean(), np.nan, np.nan))
            last += [(j, i, *v) for v in zip(e["truth"], c0, h0, e["held"], e["mean"])]
        print(f"  {'SBP' if j == 0 else 'DBP'} fold {f + 1} done, {time.time() - T0:.0f} s", flush=True)

# ================================================================ M1
A = pd.DataFrame(one, columns=["method", "bp", "person", "hours", "a", "inside", "half"]).astype({"inside": float, "half": float})
T = A.groupby(["method", "bp", "person"]).a.mean()
who = np.sort(A.person.unique())
boot = rng.integers(0, len(who), (4000, len(who)))
ci = lambda d, b=boot: f"{d.mean():+.2f} ({np.percentile(d[b].mean(1), 2.5):+.2f} to {np.percentile(d[b].mean(1), 97.5):+.2f})"
get = lambda n, j=0: T.loc[(n, j)].loc[who].values
C = A.dropna().groupby(["method", "bp"])[["inside", "half"]].mean()
print(f"\nM1. {len(who)} people, the same later readings for every row (sixth reading and later)\n| cuff readings of the person | method SBP / DBP | mean of these readings | last of these readings | network + offset | method minus mean of these, SBP (95% interval) | minus last | minus network + offset | 90% range SBP: inside, half width |\n|" + "---|" * 9)
f2 = lambda n: f"{get(n).mean():.1f} / {get(n, 1).mean():.1f}"
c0 = "constant value of the place"
for n in ("method, 0 readings (numbers from surgery, no volunteers)", "method, 0 readings"):
    print(f"| 0{' (no volunteers either)' if 'surgery' in n else ''} | {f2(n)} | - | - | - | against the constant value {f2(c0)}: {ci(get(n) - get(c0))}; DBP {ci(get(n, 1) - get(c0, 1))} | - | against the network as trained {f2('network as trained')}: {ci(get(n) - get('network as trained'))} | {C.loc[(n, 0)].inside:.0%}, {C.loc[(n, 0)].half:.0f} |")
for k in FEW[1:]:
    n = f"method, {k} readings"
    print(f"| {k} | {f2(n)} | {f2(f'mean of the first {k}')} | {f2(f'last of the first {k}')} | {f2(f'network + offset of the first {k}')} | {ci(get(n) - get(f'mean of the first {k}'))} | {ci(get(n) - get(f'last of the first {k}'))} | {ci(get(n) - get(f'network + offset of the first {k}'))} | {C.loc[(n, 0)].inside:.0%}, {C.loc[(n, 0)].half:.0f} |")
n = "every reading so far: method"
print(f"| every reading so far | {f2(n)} | {f2('every reading so far: mean')} | {f2('every reading so far: last one held')} | - | {ci(get(n) - get('every reading so far: mean'))} | {ci(get(n) - get('every reading so far: last one held'))} | - | {C.loc[(n, 0)].inside:.0%}, {C.loc[(n, 0)].half:.0f} |")
print("\nHow many people of the place must have a cuff, so that the others can do without? SBP / DBP error; SBP minus the constant value (95% interval); 90% range SBP\n| volunteers | the others have no reading | the others have one reading |\n|---|---|---|")
for v, tag in [(0, " (numbers from surgery, no volunteers)")] + [(v, f" ({v} volunteers)") for v in VOL[:3]] + [(50, "")] + [(VOL[3], f" ({VOL[3]} volunteers)")]:
    print(f"| {v} | " + " | ".join(f"{f2(n)}; {ci(get(n) - get(c0))}; {C.loc[(n, 0)].inside:.0%}, {C.loc[(n, 0)].half:.0f}" for n in (f"method, 0 readings{tag}", f"method, 1 readings{tag}")) + " |")
print("\nWhat one more reading buys (SBP, method): " + "; ".join(f"{a} to {b}: {ci(get(f'method, {b} readings') - get(f'method, {a} readings'))}" for a, b in zip(FEW, FEW[1:])))
bins, tags = [0, 3, 6, 9, 12, 99], ["under 3 h", "3-6 h", "6-9 h", "9-12 h", "over 12 h"]
A["hb"] = pd.cut(A.hours, bins, labels=tags)
Z = A[A.bp == 0].groupby(["method", "hb", "person"], observed=True).a.mean().groupby(["method", "hb"], observed=True).agg(["mean", "size"])
print("\nSBP error by the hours since the start (the readings were taken at the start)\n| | " + " | ".join(tags) + " |\n|" + "---|" * 6)
for n in (c0, "method, 0 readings", "last of the first 1", "method, 1 readings", "mean of the first 3", "method, 3 readings", "every reading so far: last one held", "every reading so far: method"):
    print(f"| {n} | " + " | ".join(f"{Z.loc[(n, t), 'mean']:.1f}" if (n, t) in Z.index else "-" for t in tags) + " |")
print("| people | " + " | ".join(str(int(Z.loc[(c0, t), "size"])) if (c0, t) in Z.index else "0" for t in tags) + " |")
B = pd.DataFrame(mean_of, columns=["method", "bp", "person", "guess", "truth", "r"])
print("\nThe average of the rest of the stay (SBP): error of the average; ranking of people with an average of 130 or more, 140 or more (AUROC, 95% interval); correlation of the ups and downs within a person")
for n in (c0, "network as trained", "method, 0 readings (numbers from surgery, no volunteers)", "method, 0 readings", "last of the first 1", "method, 1 readings", "mean of the first 3", "method, 3 readings"):
    b = B[(B.method == n) & (B.bp == 0)].set_index("person").loc[who]
    s = []
    for L in (130, 140):
        y = (b.truth >= L).values
        v = [area(b.guess.values[k], y[k]) for k in boot[:1000]]
        s.append(f"{area(b.guess.values, y):.2f} ({np.nanpercentile(v, 2.5):.2f} to {np.nanpercentile(v, 97.5):.2f}), {y.sum()} people")
    print(f"  {n}: error {np.abs(b.guess - b.truth).mean():.1f}; {' | '.join(s)}; r {b.r.mean():+.2f} (half of the people above {b.r.median():+.2f})")

# ================================================================ M2
R = pd.DataFrame(parts, columns=["method", "bp", "person", "a", "inside", "half"]).astype({"inside": float, "half": float})
R["method"] = R.method.str.replace(r"weights of another person \d", "weights of another person", regex=True)
T = R.groupby(["method", "bp", "person"]).a.mean()
who = np.arange(len(P))
boot = rng.integers(0, len(who), (4000, len(who)))
C = R.groupby(["method", "bp"])[["inside", "half"]].mean()
H, F = "last reading held", "full: 108 + 12 experts"
worse = lambda n: ((get(n) - get(H) > 2) | (get(n, 1) - get(H, 1) > 2)).mean()
print(f"\nM2. {len(who)} people, one reading an hour, PPG alone; judged by the next cuff reading\n| version | SBP / DBP | SBP minus the last reading held (95% interval) | SBP minus the full method | people more than 2 mmHg worse than holding | 90% range SBP |\n|" + "---|" * 6)
for n in [H, F] + [n for n in R.method.unique() if n not in (H, F)]:
    print(f"| {n} | {f2(n)} | " + ("- | - | - | - |" if n == H else f"{ci(get(n) - get(H), boot)} | {'-' if n == F else ci(get(n) - get(F), boot)} | {worse(n):.0%} | {C.loc[(n, 0)].inside:.0%}, {C.loc[(n, 0)].half:.0f} |"))
print(f"own weights minus the weights of another person: SBP {ci(get(F) - get('weights of another person'), boot)}, DBP {ci(get(F, 1) - get('weights of another person', 1), boot)}")
print(f"own weights minus the place's weights: SBP {ci(get(F) - get('place weights only, nothing learned about the person'), boot)}, DBP {ci(get(F, 1) - get('place weights only, nothing learned about the person', 1), boot)}")

# ================================================================ M3
L = pd.DataFrame(last, columns=["bp", "person", "truth", "c", "h", "held", "mean"])
S = L[L.bp == 0]
print("\nM3. SBP, one reading an hour. By the LAST reading (known when the estimate is made): readings, people; mean error (bias), mean size, root mean square\n| last reading | held | method |\n|---|---|---|")
for a, b, w in ((0, 100, "below 100"), (100, 140, "100 to 140"), (140, 400, "140 or more")):
    s = S[(S.held >= a) & (S.held < b)]
    f3 = lambda v: f"{(v - s.truth).mean():+.1f}, {(v - s.truth).abs().mean():.1f}, {((v - s.truth) ** 2).mean() ** .5:.1f}"
    print(f"| {w} ({len(s)} readings, {s.person.nunique()} people) | {f3(s.held)} | {f3(s.c)} |")
f3 = lambda v: f"{(v - S.truth).mean():+.1f}, {(v - S.truth).abs().mean():.1f}, {((v - S.truth) ** 2).mean() ** .5:.1f}"
print(f"| all | {f3(S.held)} | {f3(S.c)} |")
q = S.h.quantile([.2, .4, .6, .8]).values
print("\nDoes the range know when it is wrong? SBP by the half width of the 90% range, five equal groups: half width, error of the method, error of holding, inside")
for g, s in S.groupby(np.digitize(S.h, q)):
    print(f"  group {g + 1}: {s.h.mean():.0f}; {(s.c - s.truth).abs().mean():.1f}; {(s.held - s.truth).abs().mean():.1f}; {((s.c - s.truth).abs() <= s.h).mean():.0%}")
print("\nHarm of a person after taking out reading noise (SBP, method minus holding): normal model, mean and spread of the TRUE differences between people")
D = S.assign(d=(S.c - S.truth).abs() - (S.held - S.truth).abs()).groupby("person").d.agg(["mean", "var", "size"])
D = D[D["size"] >= 4]
pool = (D["var"] * (D["size"] - 1)).sum() / (D["size"] - 1).sum()


def true_spread(d, v):
    """Mean and spread between people by maximum likelihood on a grid."""
    grid = np.linspace(0, 6, 241)
    best = None
    for tau in grid:
        w = 1 / (v + tau ** 2)
        mu = (w * d).sum() / w.sum()
        ll = -.5 * (np.log(v + tau ** 2) + (d - mu) ** 2 * w).sum()
        if best is None or ll > best[0]:
            best = (ll, mu, tau)
    return best[1:]


d, v = D["mean"].values, pool / D["size"].values
mu, tau = true_spread(d, v)
bs = np.array([true_spread(d[k], v[k]) for k in rng.integers(0, len(d), (300, len(d)))])
print(f"  {len(d)} people with at least 4 estimates; mean {mu:+.2f}, spread between people {tau:.2f} mmHg (95% interval {np.percentile(bs[:, 1], 2.5):.2f} to {np.percentile(bs[:, 1], 97.5):.2f}); seen spread {d.std():.2f}")
for x in (0, 1, 2, 3, 5):
    s = norm.sf((x - bs[:, 0]) / np.maximum(bs[:, 1], 1e-6))
    print(f"  truly more than {x} mmHg worse: {norm.sf((x - mu) / max(tau, 1e-6)):.1%} ({np.percentile(s, 2.5):.1%} to {np.percentile(s, 97.5):.1%}); seen: {(d > x).mean():.1%}")
OUT = Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_no_cuff"))
OUT.mkdir(parents=True, exist_ok=True)
for name, t in (("start", A), ("parts", R), ("last", L), ("averages", B)):
    t.to_csv(OUT / f"{name}.csv.gz", index=False)
print(f"DONE {time.time() - T0:.0f} s")
