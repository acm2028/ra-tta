"""Experiment 2, pilot step O (analysis only, on people of experiment 1 that are already used up): a 90% range that also holds when the last reading is old, and a rule
that says when the device may not show a number.

METHOD as version 2 of the plan proposes it: 108 + 12 experts, 14 numbers of the place from 50 volunteers (all their readings), nothing returns to the start weights.
REPAIR. 40 of the 50 volunteers teach, the other 10 are predicted, five times over, each in every schedule a real person can have: 0, 1, 2, 3 or 5 readings at the start and
none later, one an hour, one every four hours. From their errors a factor on the half width is learned, every volunteer counts the same, and the range is never made narrower.
  cells : one factor for each number of own readings (0 | 1 | 2 | 3-4 | 5 or more) and age of the last one (up to 90 min | up to 4 h | older)
  smooth: the logarithm of the factor is a straight line in log(1 + hours since the last reading), with its own level for each number of own readings
Step N failed because it did not look at the age of the last reading and let the range become narrower.

RULES, fixed on 30 December 2026 before any result of this script.
(a) Choice, on the 376 used ICU patients of step E: of the two repairs the one whose 90% range of SBP is closest to 90% in its worst group. Groups: 0, 1, 2, 3, 5 readings at the
    start, one an hour, one every four hours, last reading under 1 h, 1 to 4 h, over 4 h old. If they differ by less than half a point there, the one with the narrower range.
(b) Check, once, on the 399 used ICU patients of step J (PPG alone): the chosen repair is adopted for the plan if the range holds 85 to 95% of the SBP readings in every one of these
    groups (the limits of version 2, section S). If not, the range stays open and nothing may be registered.
(c) Low pressure: 'no number if the lower end of the repaired range is below 90 mmHg' is adopted if, on the 399 with one reading an hour, at most 5% of the numbers shown are
    followed by a cuff reading below 90 mmHg. The share of moments without a number is reported, whatever it is.
Everything else that is printed describes and decides nothing."""
import glob
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import eye as speye
from scipy.sparse import hstack

sys.path.insert(0, os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent))
import exp2lib as X  # noqa: E402

torch, T0 = X.torch, time.time()
find = lambda env, pat: os.environ.get(env) or glob.glob(pat, recursive=True)[0]
FEW, FROM = [0, 1, 2, 3, 5], 5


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
    """Experts around the 14 numbers of a place, with the start weights learned from all cuff readings of `who`."""

    def __init__(self, th, j, who, P):
        self.th, self.j, (self.ty, lab) = th, j, X.make_types(th, (.25, 1.))
        K = len(lab)
        self.keep = np.r_[np.zeros(K, bool), np.ones(len(KEEP), bool)]
        self.noise2 = np.r_[np.exp(2 * self.ty[:, X.AT["sR"]].numpy()), [c * float(X.unpack(th)["sR"]) for _, c in KEEP]]
        pi0 = np.r_[np.full(K, .9 / K), np.full(len(KEEP), .1 / len(KEEP))]
        self.mu, pi = X.hospital({i: self.table(P[i], 0) for i in who}, list(who), th[:2].numpy(), pi0)
        self.pi = floor(pi, self.keep)

    def table(self, d, g):
        r, q, j = X.spaced(d["t"], g), np.arange(1, len(d["t"])), self.j
        e = X.entry(self.ty, d["t"][r], d["y"][r, j], d["m"][r, j], d["t"][q], d["m"][q, j], d["y"][q, j])
        return add_keep(e, self.th, d["t"][r], d["y"][r, j], d["t"][q])

    def run(self, d):
        """Every schedule of one person: rows of (schedule, reading, estimate, half width, truth, own readings seen, minutes since the last one, last reading)."""
        j, t, out = self.j, d["t"] - d["t"][0], []
        y, v = d["y"][:, j], d["m"][:, j]
        for k in FEW:
            q = np.arange(max(k, 1), len(t))
            if not len(q):
                continue
            e = few(self.ty, self.th, t, y, v, k)
            pi = self.pi if k else np.where(self.keep, 0, self.pi) / self.pi[~self.keep].sum()
            c, h = answer(e, X.weights(e, self.mu, pi), self.mu, self.noise2)
            out.append(np.c_[np.full(len(q), k), q, c[q], h[q], y[q], np.full(len(q), k), t[q] - t[k - 1] if k else np.zeros(len(q)), np.full(len(q), y[k - 1] if k else np.nan)])
        for g in (60, 240):
            e = self.table(d, g)
            c, h = answer(e, X.weights(e, self.mu, self.pi), self.mu, self.noise2)
            q = np.arange(1, len(t))
            out.append(np.c_[np.full(len(q), g), q, c, h, e["truth"], e["n"], t[q] - t[X.spaced(d["t"], g)][e["n"] - 1], e["held"]])
        return np.concatenate(out)


COLS = ["plan", "q", "c", "h", "truth", "n", "age", "held"]


def people(path):
    D = np.load(path)
    off = np.r_[0, np.cumsum(D["n"])]
    return [{k: D[k][a:b].astype(float) for k in ("t", "y", "m", "art")} for a, b in zip(off[:-1], off[1:])]


def seq(d, j):
    return d["t"][:24] - d["t"][0], d["y"][:24, j], d["m"][:24, j]


def few(ty, th, t, y, m, k):
    """All readings of a person as moments to estimate; only the first k cuff readings are ever seen, the network's values always (step M)."""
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


# ------------------------------------------------------------------ the two repairs
own = lambda n: np.digitize(n, [1, 2, 3, 5])                         # 0 | 1 | 2 | 3-4 | 5 or more own readings
old = lambda age: np.digitize(age, [90.0001, 240.0001])              # up to 90 min | up to 4 h | older


def high(v, w, people):
    """The value that holds 90% of the weight, a little more because `people` volunteers are few."""
    o = np.argsort(v)
    return v[o][min(np.searchsorted(np.cumsum(w[o]) / w.sum(), min(.9 * (1 + 1 / people), 1) - 1e-12), len(v) - 1)]


def learn_cells(R):
    F = np.ones((5, 3))
    for a in range(5):
        A = R[own(R.n) == a]
        for b in range(3):
            C = A[old(A.age) == b]
            C = C if C.i.nunique() >= 10 else A
            if C.i.nunique() >= 10:
                F[a, b] = max(1., high(C.r.values, 1 / C.groupby("i").r.transform("size").values, C.i.nunique()))
    return lambda n, age: F[own(n), old(age)]


def line(n, age):
    a = own(n)
    return np.c_[np.eye(5)[a], np.where(a > 0, np.log1p(age / 60), 0)]


def learn_smooth(R):
    A, z = line(R.n.values, R.age.values), np.log(np.maximum(R.r.values, 1e-3))
    w = 1 / R.assign(a=own(R.n)).groupby(["i", "a"]).r.transform("size").values
    tau, n, k = min(.9 * (1 + 1 / R.i.nunique()), .99), len(z), A.shape[1]
    s = linprog(np.r_[np.zeros(k), tau * w, (1 - tau) * w], A_eq=hstack([A, speye(n), -speye(n)]).tocsr(), b_eq=z, bounds=[(-3, 3)] * k + [(0, None)] * (2 * n), method="highs")
    b = s.x[:k] if s.status == 0 else np.zeros(k)
    return lambda n, age: np.maximum(1., np.exp(line(n, age) @ b))


REPAIR = {"cells": learn_cells, "smooth": learn_smooth}


def study(P, theta, rng, tag):
    """Every person of a group is predicted once by a method taught by 50 others; the ranges are given before and after both repairs."""
    fold, out = rng.permutation(np.arange(len(P)) % 4), []
    for j in (0, 1):
        for f in range(4):
            tr, te = rng.permutation(np.flatnonzero(fold != f))[:50], np.flatnonzero(fold == f)
            R = []
            for a in range(5):
                teach = np.setdiff1d(tr, tr[a::5])
                m = Model(refit([seq(P[i], j) for i in teach], theta[j]), j, teach, P)
                R += [pd.DataFrame(m.run(P[i]), columns=COLS).assign(i=i) for i in tr[a::5]]
            R = pd.concat(R, ignore_index=True)
            R["r"] = (R.c - R.truth).abs() / R.h
            F = {k: g(R) for k, g in REPAIR.items()}
            m = Model(refit([seq(P[i], j) for i in tr], theta[j]), j, tr, P)
            E = pd.concat([pd.DataFrame(m.run(P[i]), columns=COLS).assign(i=i, long=len(P[i]["t"]) >= FROM + 3) for i in te], ignore_index=True)
            for k, g in F.items():
                E[k] = E.h * g(E.n.values, E.age.values)
            const = np.mean([P[i]["y"][:, j].mean() for i in tr])
            out.append(E.assign(bp=j, const=const))
            print(f"  {tag}, {'SBP' if j == 0 else 'DBP'} fold {f + 1} done, {time.time() - T0:.0f} s; mean factor, SBP or DBP, cells {(E.cells / E.h).mean():.2f}, smooth {(E.smooth / E.h).mean():.2f}", flush=True)
    E = pd.concat(out, ignore_index=True)
    return E[(E.plan >= 60) | (E.long & (E.q >= FROM))].reset_index(drop=True)          # with readings only at the start, everybody is judged from the sixth reading on


GROUPS = {**{f"{k} at the start": (lambda k: lambda E: E.plan == k)(k) for k in FEW}, "one an hour": lambda E: E.plan == 60, "one every four hours": lambda E: E.plan == 240,
          "last under 1 h": lambda E: (E.n > 0) & (E.age <= 60), "last 1 to 4 h": lambda E: (E.n > 0) & (E.age > 60) & (E.age <= 240), "last over 4 h": lambda E: (E.n > 0) & (E.age > 240)}


def holds(E, j, h):
    """Share of readings inside and mean half width in every group; every person counts the same."""
    out = {}
    for g, f in GROUPS.items():
        S = E[(E.bp == j) & f(E)]
        a = S.assign(x=(S.c - S.truth).abs() <= S[h], w=S[h]).groupby("i")[["x", "w"]].mean()
        out[g] = (a.x.mean(), a.w.mean(), len(a))
    return out


rng = np.random.default_rng(20261236)
SUR = surgery()
theta = {j: X.fit(draws(SUR, j, rng), 8.) for j in (0, 1)}
print("RULES" + __doc__.split("RULES")[1].replace("\n", " ") + f"\n\nsurgery numbers learned ({time.time() - T0:.0f} s)", flush=True)
ALL = {}
for tag, env, pat in (("choice", "EXP2_OLD", "/kaggle/input/**/exp2_real_icu/people.npz"), ("check", "EXP2_ALONE", "/kaggle/input/**/exp2_fresh_icu_ppg/people.npz")):
    P = people(find(env, pat))
    print(f"\n{tag}: {len(P)} people, {sum(len(d['t']) for d in P)} real cuff readings", flush=True)
    ALL[tag] = study(P, theta, rng, tag)

best = None
for tag, E in ALL.items():
    for j, bp in ((0, "SBP"), (1, "DBP")):
        H = {h: holds(E, j, h) for h in ("h", "cells", "smooth")}
        print(f"\nO1. {tag}, {bp}: share of readings inside the 90% range, mean half width (mmHg)\n| group | people | before | repair 'cells' | repair 'smooth' |\n|---|---|---|---|---|")
        for g in GROUPS:
            print(f"| {g} | {H['h'][g][2]} | " + " | ".join(f"{H[h][g][0]:.1%}, {H[h][g][1]:.0f}" for h in H) + " |")
        worst = {h: max(abs(v[0] - .9) for v in H[h].values()) for h in H}
        wide = {h: np.mean([v[1] for v in H[h].values()]) for h in H}
        print("  worst distance from 90%: " + ", ".join(f"{h} {100 * worst[h]:.1f} points" for h in H) + "; mean half width " + ", ".join(f"{h} {wide[h]:.1f}" for h in H))
        if tag == "choice" and j == 0:
            best = min(("cells", "smooth"), key=lambda h: worst[h]) if abs(worst["cells"] - worst["smooth"]) >= .005 else min(("cells", "smooth"), key=lambda h: wide[h])
            print(f"  RULE (a): the repair '{best}' is chosen")
        if tag == "check" and j == 0:
            ok = all(.85 <= v[0] <= .95 for v in H[best].values())
            print(f"  RULE (b): '{best}' {'PASSES' if ok else 'fails'} (lowest {min(v[0] for v in H[best].values()):.1%}, highest {max(v[0] for v in H[best].values()):.1%}; asked for 85 to 95%)")
        low = {g: E[(E.bp == j) & f(E)].groupby("i").apply(lambda s: ((s.c - s.truth).abs() <= s[best or 'cells']).mean(), include_groups=False) for g, f in GROUPS.items() if "at" in g or "one" in g}
        print("  people for whom fewer than 75% of their readings lie inside, after the repair: " + ", ".join(f"{g} {(v < .75).mean():.0%}" for g, v in low.items()))

ci = lambda d, b: f"{d.mean():+.2f} ({np.percentile(d[b].mean(1), 2.5):+.2f} to {np.percentile(d[b].mean(1), 97.5):+.2f})"
for tag, E in ALL.items():
    S = E[(E.bp == 0) & (E.plan == 60)].copy()
    S["a"], S["b"] = (S.c - S.truth).abs(), (S.held - S.truth).abs()
    M = S.groupby("i")[["a", "b"]].mean()
    boot = rng.integers(0, len(M), (5000, len(M)))
    print(f"\nO2. {tag}, SBP, one reading an hour ({len(M)} people): method {M.a.mean():.1f}, last reading kept {M.b.mean():.1f}; difference {ci((M.a - M.b).values, boot)}")
    print("Where is low pressure missed? readings, people; mean error of the last reading kept; mean error of the method (plus = shown too high)")
    for name, f in (("next reading below 100", S.truth < 100), ("  and the last one also below 100", (S.truth < 100) & (S.held < 100)), ("  but the last one 100 or more (a fall)", (S.truth < 100) & (S.held >= 100)),
                    ("next reading below 90", S.truth < 90), ("  and the last one also below 90", (S.truth < 90) & (S.held < 90)), ("  but the last one 90 or more (a fall)", (S.truth < 90) & (S.held >= 90)),
                    ("last reading below 100 (known at the time)", S.held < 100), ("last reading 140 or more (known at the time)", S.held >= 140)):
        s = S[f]
        print(f"  {name}: {len(s)}, {s.i.nunique()}; {(s.held - s.truth).mean():+.1f}; {(s.c - s.truth).mean():+.1f}")
    print(f"O3. {tag}: no number if the lower end of the repaired range ('{best}') is below a limit; SBP")
    print("| schedule | limit | moments without a number (people counted the same) | numbers shown that are followed by a reading below the limit | the same without the rule | readings below the limit that came while no number was shown | error of the numbers shown |\n|---|---|---|---|---|---|---|")
    for plan, name in ((60, "one an hour"), (240, "one every four hours"), (1, "1 at the start"), (3, "3 at the start")):
        Z = E[(E.bp == 0) & (E.plan == plan)]
        for lim in (90, 100):
            show = Z.c - Z[best] >= lim
            miss = Z.truth[show] < lim
            print(f"| {name} | {lim} | {(~show).groupby(Z.i).mean().mean():.0%} | {miss.mean():.1%} of {show.sum()} | {(Z.truth < lim).mean():.1%} | {(~show)[Z.truth < lim].mean():.0%} of {(Z.truth < lim).sum()} | {(Z.c - Z.truth).abs()[show].mean():.1f} against {(Z.c - Z.truth).abs().mean():.1f} for all |")
            if tag == "check" and plan == 60 and lim == 90:
                verdict = f"RULE (c): {'ADOPTED' if miss.mean() <= .05 else 'not adopted'} ({miss.mean():.1%} of the numbers shown are followed by a reading below 90; asked for at most 5%)"
    print(f"O4. {tag}: how good is a number, by the half width of its repaired range? all schedules with at least one own reading, SBP: moments, share within 10 / 15 / 20 mmHg of the next cuff reading, mean error")
    Z = E[(E.bp == 0) & (E.n > 0)]
    for lo, hi in ((0, 15), (15, 20), (20, 25), (25, 30), (30, 35), (35, 99)):
        s = Z[(Z[best] >= lo) & (Z[best] < hi)]
        if len(s) >= 50:
            a = (s.c - s.truth).abs()
            print(f"  half width {lo} to {hi}: {len(s)}; {(a <= 10).mean():.0%} / {(a <= 15).mean():.0%} / {(a <= 20).mean():.0%}; {a.mean():.1f}")
print("\n" + verdict)
OUT = Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_range"))
OUT.mkdir(parents=True, exist_ok=True)
for tag, E in ALL.items():
    E.to_csv(OUT / f"{tag}.csv.gz", index=False)
print(f"DONE {time.time() - T0:.0f} s")
