"""Experiment 2, pilot step N (analysis only, on people of experiment 1 that are already used up): the smaller version that step M points to, all changes together, on
OTHER people than step M used, and a repair for ranges that were too narrow after few readings.

FULL:  108 + 12 experts, 2% of the weight returns to the start, the place learns all 14 numbers.
SMALL: 18 + 12 experts (no variants of speed and cuff noise), no return, the place learns six numbers (two means and four spreads).
People: the 376 used ICU patients of step E (step M used the 399 of step J). Network values as step E stored them (ECG and PPG).
REPAIR of the range: 40 of the 50 volunteers teach, the other 10 are predicted, five times over. The factor that makes the 90% range hold for 90% of their readings (every volunteer
counts the same) is learned apart for 0, 1, 2, 3 to 4 and 5 or more own readings, and then used for everybody else.

RULES, fixed on 29 December 2026 before any result of this script. They only decide what version 2 of the plan proposes; no code of the method is changed.
(a) SMALL is proposed if, with one reading an hour, its SBP error is at most 0.05 mmHg above FULL, the upper end of the 95% interval at most +0.10, and people more than 2 mmHg worse
    than the last reading held (SBP or DBP) rise by at most 1 point; and if with 0, 1, 2, 3 and 5 readings at the start its SBP error is at most 0.15 mmHg above FULL each time.
    If not, one part goes back, in this order: all 14 numbers, the 2% return, 108 experts. The first version that passes is proposed.
(b) The REPAIR is proposed if the 90% range of SBP of the proposed version then holds 86 to 94% for 0, 1, 2, 3 and 5 readings at the start and for one reading an hour.
(c) No decision, second look at rule (a) of step M: error without an own reading against the constant value, in these other people."""
import glob
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent))
import exp2lib as X  # noqa: E402

torch, T0 = X.torch, time.time()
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


P = people(find("EXP2_OLD", "/kaggle/input/**/exp2_real_icu/people.npz"))
rng = np.random.default_rng(20261234)
SUR = surgery()
theta = {j: X.fit(draws(SUR, j, rng), 8.) for j in (0, 1)}
FEW, FROM, GAP = [0, 1, 2, 3, 5], 5, 60
SIX = ["mu_b", "mu_m", "sA", "s1", "s2", "sR"]
print("RULES" + __doc__.split("RULES")[1].replace("\n", " ") + f"\n\n{len(P)} people of step E; surgery numbers learned ({time.time() - T0:.0f} s)", flush=True)
fold = rng.permutation(np.arange(len(P)) % 4)
long = [i for i, d in enumerate(P) if len(d["t"]) >= FROM + 3]
print(f"{len(long)} of them have at least {FROM + 3} readings")


def version(tr, j, g, small_set, back, numbers):
    """A model taught by the people `tr`: which experts, which return, which numbers of the place."""
    seqs = [seq(P[i], j, g) for i in tr]
    th = refit(seqs, theta[j]) if numbers == 14 else refit_some(seqs, theta[j], SIX)
    m = Model(th, j, tr, g)
    if small_set:
        lab = X.make_types(th, (.25, 1.))[1]
        ok = np.r_[(lab[:, 1] == 1) & (lab[:, 3] == 1), np.ones(len(KEEP), bool)]
        K = len(lab)
        pi0 = np.r_[np.full(K, .9 / K), np.full(len(KEEP), .1 / len(KEEP))]
        m.mu, pi = X.hospital({i: m.table(P[i], g) for i in tr}, list(tr), th[:2].numpy(), pi0, allowed=ok)
        m.pi = floor(pi, m.keep)
    m.back = back
    return m


def start(m, d, j, k):
    """Estimates from the sixth reading on when only the first k readings were seen: estimate, half width, truth."""
    t, y, v = d["t"] - d["t"][0], d["y"][:, j], d["m"][:, j]
    q = np.arange(FROM, len(t))
    e = few(m.ty, m.th, t, y, v, k)
    pi = m.pi if k else np.where(m.keep, 0, m.pi) / m.pi[~m.keep].sum()
    c, h = answer(e, weights(e, m.mu, pi, m.back), m.mu, m.noise2)
    return c[q], h[q], y[q]


group = lambda n: np.digitize(n, [1, 2, 3, 5])                         # 0 | 1 | 2 | 3-4 | 5 or more own readings


def factors(tr, j, spec):
    """Five times: 40 volunteers teach, 10 are predicted. The factor on the half width so that 90% of the volunteers' readings lie inside, by number of own readings."""
    got = {g: [] for g in range(5)}
    for f in range(5):
        out, teach = tr[f::5], np.setdiff1d(tr, tr[f::5])
        a, b = version(teach, j, 0, *spec), version(teach, j, GAP, *spec)
        for i in out:
            d = P[i]
            for k in FEW[:4]:
                if len(d["t"]) >= FROM + 3:
                    c, h, y = start(a, d, j, k)
                    got[group(k)].append(np.abs(c - y) / h)
            c, h, e = b(d, GAP)
            r = np.abs(c - e["truth"]) / h
            for g in range(1, 5):
                s = r[group(np.asarray(e["n"])) == g]
                if len(s):
                    got[g].append(s)
    out = np.ones(5)
    for g, L in got.items():
        if L:
            v, w = np.concatenate(L), np.concatenate([np.full(len(s), 1 / len(s)) for s in L])
            o = np.argsort(v)
            out[g] = v[o][np.searchsorted(np.cumsum(w[o]) / w.sum(), .9)]
    return out


SPEC = {"full": (False, .02, 14), "small": (True, 0., 6), "small + 14 numbers": (True, 0., 14), "small + 14 numbers + return": (True, .02, 14)}
REP = ("small", "small + 14 numbers")
one, hour, fac = [], [], []
for j in (0, 1):
    for f in range(4):
        tr, te = rng.permutation(np.flatnonzero(fold != f))[:50], np.flatnonzero(fold == f)
        const = np.mean([P[i]["y"][:, j].mean() for i in tr])
        F = {n: factors(tr, j, SPEC[n]) for n in REP}
        fac += [(n, j, *(float(v) for v in F[n].round(2))) for n in REP]
        H = {n: version(tr, j, GAP, *s) for n, s in SPEC.items()}
        S = {n: version(tr, j, 0, *s) for n, s in SPEC.items()}
        for i in te:
            for n, m in H.items():
                c, h, e = m(P[i], GAP)
                a = np.abs(c - e["truth"])
                hh = h * F[n][group(np.asarray(e["n"]))] if n in REP else h
                hour.append((n, j, i, a.mean(), (a <= h).mean(), h.mean(), (a <= hh).mean(), hh.mean(), np.abs(e["held"] - e["truth"]).mean(), np.abs(e["mean"] - e["truth"]).mean()))
        for i in np.intersect1d(te, long):
            y = P[i]["y"][:, j]
            q = np.arange(FROM, len(y))
            one.append(("constant value of the place", j, i, np.abs(const - y[q]).mean(), np.nan, np.nan, np.nan, np.nan))
            for k in FEW:
                for n, m in S.items():
                    c, h, z = start(m, P[i], j, k)
                    a, hh = np.abs(c - z), h * (F[n][group(k)] if n in REP else 1)
                    one.append((f"{n}, {k} readings", j, i, a.mean(), (a <= h).mean(), h.mean(), (a <= hh).mean(), hh.mean()))
                if k:
                    one.append((f"mean of the first {k}", j, i, np.abs(y[:k].mean() - y[q]).mean(), np.nan, np.nan, np.nan, np.nan))
                    one.append((f"last of the first {k}", j, i, np.abs(y[k - 1] - y[q]).mean(), np.nan, np.nan, np.nan, np.nan))
        print(f"  {'SBP' if j == 0 else 'DBP'} fold {f + 1} done, {time.time() - T0:.0f} s", flush=True)

R = pd.DataFrame(hour, columns=["v", "bp", "i", "a", "inside", "half", "inside2", "half2", "held", "mean"]).set_index(["v", "bp"]).sort_index()
who = np.arange(len(P))
get = lambda n, c="a", j=0: R.loc[(n, j)].set_index("i")[c].loc[who].values
boot = rng.integers(0, len(who), (10000, len(who)))
ci = lambda d, b=boot: f"{d.mean():+.2f} ({np.percentile(d[b].mean(1), 2.5):+.2f} to {np.percentile(d[b].mean(1), 97.5):+.2f})"
worse = lambda n: ((get(n) - get(n, "held") > 2) | (get(n, j=1) - get(n, "held", 1) > 2)).mean()
print(f"\nN1. {len(P)} people, one reading an hour, judged by the next cuff reading. Last reading held {get('full', 'held').mean():.1f} / {get('full', 'held', 1).mean():.1f}, mean of all own readings "
      f"{get('full', 'mean').mean():.1f} / {get('full', 'mean', 1).mean():.1f}\n| version | SBP / DBP | SBP minus the last reading held (95% interval) | SBP minus FULL | DBP minus FULL | people more than 2 mmHg worse than holding | 90% range SBP: inside, half width |\n|" + "---|" * 7)
for n in SPEC:
    d = get(n) - get("full")
    print(f"| {n} | {get(n).mean():.1f} / {get(n, j=1).mean():.1f} | {ci(get(n) - get(n, 'held'))} | {'-' if n == 'full' else ci(d)} | {'-' if n == 'full' else ci(get(n, j=1) - get('full', j=1))} | {worse(n):.1%} | {get(n, 'inside').mean():.0%}, {get(n, 'half').mean():.0f} |")
A = pd.DataFrame(one, columns=["v", "bp", "i", "a", "inside", "half", "inside2", "half2"]).set_index(["v", "bp"]).sort_index()
w2 = np.sort(np.array(long))
g2 = lambda n, c="a", j=0: A.loc[(n, j)].set_index("i")[c].loc[w2].values
b2 = rng.integers(0, len(w2), (10000, len(w2)))
c0 = "constant value of the place"
print(f"\nN2. {len(w2)} people, the same later readings (sixth and later) for every row. Constant value {g2(c0).mean():.1f} / {g2(c0, j=1).mean():.1f}\n| own readings at the start | FULL SBP / DBP | SMALL | SMALL + 14 numbers | mean of these readings | last of these |\n|" + "---|" * 6)
f2 = lambda n: f"{g2(n).mean():.1f} / {g2(n, j=1).mean():.1f}"
for k in FEW:
    print(f"| {k} | {f2(f'full, {k} readings')} | {f2(f'small, {k} readings')} | {f2(f'small + 14 numbers, {k} readings')} | {f2(f'mean of the first {k}') if k else '-'} | {f2(f'last of the first {k}') if k else '-'} |")
passed = None
for n in ("small", "small + 14 numbers", "small + 14 numbers + return"):
    d = get(n) - get("full")
    hi = np.percentile(d[boot].mean(1), 97.5)
    few_d = [(g2(f"{n}, {k} readings") - g2(f"full, {k} readings")).mean() for k in FEW]
    ok = d.mean() <= .05 and hi <= .10 and worse(n) - worse("full") <= .01 + 1e-9 and max(few_d) <= .15
    print(f"  rule (a), {n}: {'PASSES' if ok else 'fails'} (one an hour: difference {d.mean():+.3f}, upper end {hi:+.3f}, people worse {worse(n) - worse('full'):+.1%}; "
          f"{' / '.join(map(str, FEW))} readings at the start: {' / '.join(f'{v:+.2f}' for v in few_d)})")
    if ok and passed is None:
        passed = n
print(f"  proposed: {passed or 'FULL'}")

V = passed if passed in REP else "small + 14 numbers"
print(f"\nN3. The version '{V}' in detail\n| own readings at the start | minus the mean of these readings, SBP (95% interval) | minus the last of these | 90% range SBP before the repair: inside, half width | after |\n|" + "---|" * 5)
for k in FEW:
    s = f"{V}, {k} readings"
    print(f"| {k} | {ci(g2(s) - g2(f'mean of the first {k}'), b2) if k else '-'} | {ci(g2(s) - g2(f'last of the first {k}'), b2) if k else '-'} | {g2(s, 'inside').mean():.0%}, {g2(s, 'half').mean():.0f} | {g2(s, 'inside2').mean():.0%}, {g2(s, 'half2').mean():.0f} |")
print(f"  rule (c), no own reading minus the constant value: SBP {ci(g2(f'{V}, 0 readings') - g2(c0), b2)}, DBP {ci(g2(f'{V}, 0 readings', j=1) - g2(c0, j=1), b2)}")
print("  what one more reading buys (SBP): " + "; ".join(f"{a} to {b}: {ci(g2(f'{V}, {b} readings') - g2(f'{V}, {a} readings'), b2)}" for a, b in zip(FEW, FEW[1:])))
print(f"  one reading an hour: range before the repair {get(V, 'inside').mean():.0%}, {get(V, 'half').mean():.0f}; after {get(V, 'inside2').mean():.0%}, {get(V, 'half2').mean():.0f}")
for n in REP:
    held = {f"{k} at the start": g2(f"{n}, {k} readings", "inside2").mean() for k in FEW} | {"one an hour": get(n, "inside2").mean()}
    print(f"  rule (b), {n}: {'PASSES' if all(.86 <= v <= .94 for v in held.values()) else 'fails'} ({', '.join(f'{a} {v:.1%}' for a, v in held.items())}); DBP "
          + ", ".join(f"{k} {g2(f'{n}, {k} readings', 'inside2', 1).mean():.0%}" for k in FEW) + f", one an hour {get(n, 'inside2', 1).mean():.0%}")
    for jj, bp in ((0, "SBP"), (1, "DBP")):
        print(f"    factors on the half width, {bp}, by 0 | 1 | 2 | 3-4 | 5 or more own readings, four folds: " + " ; ".join(str(list(v[2:])) for v in fac if v[0] == n and v[1] == jj))
OUT = Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_small_version"))
OUT.mkdir(parents=True, exist_ok=True)
R.reset_index().to_csv(OUT / "hour.csv.gz", index=False)
A.reset_index().to_csv(OUT / "start.csv.gz", index=False)
print(f"DONE {time.time() - T0:.0f} s")
