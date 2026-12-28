"""Experiment 2, pilot step D (development only): can the device learn, from its own cuff readings alone, how far to trust a reading?

Step C showed that trust learned on surgery patients is wrong for ICU patients. Here one small statistical model (a Gaussian process with 14 numbers)
is learned on surgery patients. It says how blood pressure wanders and how the frozen network follows it. 54 "types of person" are made from it: BP more or
less restless, wandering faster or slower, signals useful, half useful or useless. In use, every new cuff reading shows how good each type's estimate was
just before it, and the weights of the types change: for this person, and slowly for the whole hospital. No arterial line is needed for that.
Same people as in step C: 280 surgery and 192 ICU patients already used in experiment 1. Nobody new. The networks are not trained."""
import glob
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.float64)
T0, OUT = time.time(), Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_adaptive"))
OUT.mkdir(parents=True, exist_ok=True)


def trail(a, w):
    v, s = np.isfinite(a), np.where(np.isfinite(a), a, 0).astype(np.float64)
    c, n = np.cumsum(s, 1), np.cumsum(v, 1)
    c[:, w:], n[:, w:] = c[:, w:] - c[:, :-w].copy(), n[:, w:] - n[:, :-w].copy()
    return np.where(n > 0, c / np.maximum(n, 1), np.nan)


class Pop:
    """People as arrays (person, time step). step: minutes between two time steps. R: mean of the three networks over the last three steps."""

    def __init__(self, D, step, least):
        L = D["length"]
        off, self.N, T, self.step = np.r_[0, np.cumsum(L)], len(L), int(L.max()), step

        def pad(a):
            b = np.full((self.N, T) + a.shape[1:], np.nan)
            for i in range(self.N):
                b[i, :L[i]] = a[off[i]:off[i + 1]]
            return b
        self.Y, self.R = pad(D["Y"]), trail(pad(D["P"]).mean(2), 3)
        good, y = np.isfinite(self.Y[..., 0]) & np.isfinite(self.R[..., 0]), np.isfinite(self.Y[..., 0])
        self.start = np.array([np.argmax(g) if g.any() else T for g in good])
        self.end = np.array([T - np.argmax(q[::-1]) if q.any() else 0 for q in y])
        n = np.array([y[i, self.start[i] + 1:self.end[i]].sum() for i in range(self.N)])
        self.keep = np.flatnonzero(n >= least)

    def scored(self, i):
        t = np.arange(self.start[i] + 1, self.end[i])
        return t[np.isfinite(self.Y[i, t, 0])]

    def plan(self, i, gap):
        """Reading times: the first usable moment, then the first moment with a reference at least `gap` minutes after the last one."""
        out = [self.start[i]]
        for t in self.scored(i):
            if (t - out[-1]) * self.step >= gap - 1e-6:
                out.append(t)
        return np.array(out)


# ---------------------------------------------------------------- the model: 14 numbers for each of SBP and DBP
NAMES = ["mu_b", "mu_m", "sA", "s1", "t1", "s2", "t2", "gA", "gD", "sO", "sE", "tE", "sW", "sR"]
LOG = np.array([n not in ("mu_b", "mu_m", "gA", "gD") for n in NAMES])


def first_guess(sd):
    return torch.tensor([115., 115., *np.log([12., 8., 10., 12., 90.]), .5, .5, *np.log([6., 5., 30., 2., max(sd, .7)])])


def unpack(th):
    """th (..., 14) -> dict of tensors; standard deviations are squared."""
    p = {n: (th[..., i].exp() if LOG[i] else th[..., i]) for i, n in enumerate(NAMES)}
    return {n: (v ** 2 if n[0] == "s" else v) for n, v in p.items()}


def cov(p, dt):
    """Covariances between BP and BP, BP and network, network and network at time differences dt; p's tensors must broadcast to dt."""
    D = p["s1"] * torch.exp(-dt / p["t1"]) + p["s2"] * torch.exp(-dt / p["t2"])
    return p["sA"] + D, p["gA"] * p["sA"] + p["gD"] * D, p["gA"] ** 2 * p["sA"] + p["gD"] ** 2 * D + p["sO"] + p["sE"] * torch.exp(-dt / p["tE"])


def joint(p, t, seen):
    """Covariance of network and reading at the reading times, in the order network 1, reading 1, network 2, reading 2, ... (batch, 2n, 2n)."""
    n = t.shape[-1]
    bb, bm, mm = cov(p, (t[..., :, None] - t[..., None, :]).abs())
    C = torch.zeros(bb.shape[:-2] + (2 * n, 2 * n))
    eye = torch.eye(n)
    C[..., 1::2, 1::2], C[..., 0::2, 0::2], C[..., 1::2, 0::2], C[..., 0::2, 1::2] = bb + p["sR"] * eye, mm + p["sW"] * eye, bm, bm
    C = C * seen[..., :, None] * seen[..., None, :]
    return C + torch.diag_embed((1 - seen) + 1e-6)


def fit(pop, people, j, sd, rng, steps=350, n=24):
    """Learn the 14 numbers: the best forecast of every reading from the earlier readings and the network. Readings at random times, 3 to 120 minutes apart."""
    t, y, m = np.full((3 * len(people), n), 0.), np.zeros((3 * len(people), n)), np.zeros((3 * len(people), n))
    sy, sm = np.zeros_like(y), np.zeros_like(y)
    for a, i in enumerate(np.repeat(people, 3)):
        s, k = pop.scored(i), pop.start[i]
        got = [k]
        while len(got) < n:
            q = s[s >= got[-1] + max(1, np.exp(rng.uniform(np.log(3), np.log(120))) / pop.step)]
            if not len(q):
                break
            got.append(q[0])
        g, r = np.array(got), len(got)
        t[a, :r], y[a, :r], sy[a, :r] = g * pop.step, pop.Y[i, g, j] + rng.normal(0, sd, r), 1
        q = pop.R[i, g, j]
        m[a, :r], sm[a, :r] = np.nan_to_num(q), np.isfinite(q)
    t, seen = torch.tensor(t), torch.tensor(np.stack([sm, sy], 2).reshape(len(t), 2 * n))
    z, is_y = torch.tensor(np.stack([m, y], 2).reshape(len(t), 2 * n)), torch.tensor(np.tile([0., 1.], n))
    th0 = first_guess(sd)
    th0[0], th0[1] = float((y * sy).sum() / sy.sum()), float((m * sm).sum() / sm.sum())
    th = th0.clone().requires_grad_(True)
    opt = torch.optim.Adam([th], lr=.04)
    scale = torch.tensor([20., 20.] + [1.] * 12)
    for s in range(steps):
        p = {k: v[..., None, None] for k, v in unpack(th).items()}
        L = torch.linalg.cholesky(joint(p, t, seen))
        u = torch.linalg.solve_triangular(L, ((z - th[0] * is_y - th[1] * (1 - is_y)) * seen)[..., None], upper=False)[..., 0]
        nll = (.5 * u ** 2 + torch.log(torch.diagonal(L, dim1=-2, dim2=-1))) * seen
        loss = (nll * (is_y + .1 * (1 - is_y))).sum() / 3 + .5 * (((th - th0) / scale) ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
        if s == int(.7 * steps):
            opt.param_groups[0]["lr"] = .01
    return th.detach()


RESTLESS, SPEED, GAIN = [1 / 16, 1 / 8, 1 / 4, 1 / 2, 1., 2.], [1 / 3, 1., 3.], [0., .5, 1.]
TYPES = [(a, b, c) for c in GAIN for b in SPEED for a in RESTLESS]
READ_ONLY = np.array([c == 0 for _, _, c in TYPES])
MAIN = TYPES.index((1., 1., 1.))


def make_types(th):
    q = th.repeat(len(TYPES), 1)
    for k, (a, b, c) in enumerate(TYPES):
        q[k, NAMES.index("s1")] += .5 * np.log(a); q[k, NAMES.index("s2")] += .5 * np.log(a)
        q[k, NAMES.index("t1")] += np.log(b); q[k, NAMES.index("t2")] += np.log(b)
        q[k, NAMES.index("gA")] *= c; q[k, NAMES.index("gD")] *= c
    return q


def person(types, t, y, m, tq, mq):
    """One person, all types at once. Everything is linear in the two hospital means (mu_b, mu_m), so they can be changed later at no cost.
    G (type, reading, 3): scaled surprise of each reading = G0 - mu_b G1 - mu_m G2; S: log of its expected spread.
    Q (type, moment, 3): estimate = Q0 + mu_b Q1 + mu_m Q2, from the readings before that moment and the network now."""
    n, p = len(t), {k: v[:, None, None] for k, v in unpack(types).items()}
    seen = np.ones(2 * n)
    seen[0::2] = np.isfinite(m)
    seen_t, tt = torch.tensor(seen), torch.tensor(t)
    L = torch.linalg.cholesky(joint(p, tt, seen_t))
    rhs = np.zeros((2 * n, 3))
    rhs[0::2, 0], rhs[1::2, 0], rhs[1::2, 1], rhs[0::2, 2] = np.nan_to_num(m), y, 1, seen[0::2]
    U = torch.linalg.solve_triangular(L, torch.tensor(rhs).expand(len(types), -1, -1), upper=False)
    G, S = U[:, 1::2].numpy(), torch.log(torch.diagonal(L, dim1=-2, dim2=-1))[:, 1::2].numpy()
    dt = (tt[:, None] - torch.tensor(tq)[None]).abs()
    bb, bm, mm = cov(p, dt)
    kb, km = torch.zeros(len(types), 2 * n, len(tq)), torch.zeros(len(types), 2 * n, len(tq))
    kb[:, 1::2], kb[:, 0::2], km[:, 1::2], km[:, 0::2] = bb, bm, bm, mm
    V = torch.linalg.solve_triangular(L, torch.cat([kb, km], 2) * seen_t[:, None], upper=False)
    before = torch.tensor((np.repeat(t, 2)[:, None] < tq[None] - 1e-9).astype(float))
    Vb, Vm = V[..., :len(tq)] * before, V[..., len(tq):] * before
    b0, c0, m0 = cov(p, torch.zeros(1, 1))
    gain = ((c0[..., 0] - (Vb * Vm).sum(1)) / (m0[..., 0] + p["sW"][..., 0] - (Vm ** 2).sum(1))) * torch.tensor(np.isfinite(mq).astype(float))
    Mb, Mm = torch.einsum("ket,kei->kti", Vb, U), torch.einsum("ket,kei->kti", Vm, U)
    Q = torch.stack([Mb[..., 0] + gain * (torch.tensor(np.nan_to_num(mq)) - Mm[..., 0]), 1 - Mb[..., 1] + gain * Mm[..., 1], -Mb[..., 2] - gain * (1 - Mm[..., 2])], 2)
    return G, S, Q.numpy()


def table(pop, people, types, j, gap, sd, seed):
    """Everything that is needed later, for each person: surprises, estimates, truth. Readings are the same for every method and every set of types."""
    out = {}
    for i in people:
        r, s = pop.plan(i, gap), pop.scored(i)
        y = pop.Y[i, r, j] + np.random.default_rng([seed, i, j, int(min(gap, 9999))]).normal(0, sd, len(r))
        G, S, Q = person(types, r * pop.step, y, pop.R[i, r, j], s * pop.step, pop.R[i, s, j])
        n = np.searchsorted(r, s, side="left")                      # readings before this moment
        out[i] = {"G": G, "S": S, "Q": Q, "n": n, "truth": pop.Y[i, s, j], "held": y[n - 1], "mean": (np.cumsum(y) / np.arange(1, len(y) + 1))[n - 1], "y": y, "m": pop.R[i, s, j]}
    return out


def surprise(d, mu):
    u = d["G"][..., 0] - mu[0] * d["G"][..., 1] - mu[1] * d["G"][..., 2]
    return -.5 * np.minimum(u ** 2, 16) - d["S"]                    # (type, reading); one wild reading cannot decide alone


def hospital(tab, people, mu0, pi0, strength=10., rounds=60, allowed=None):
    """Hospital level: average BP, average network output and the shares of the types, from the cuff readings of `people` only."""
    if len(people):
        k = len(people) / (len(people) + strength)
        mu = (1 - k) * mu0 + k * np.array([np.mean([tab[i]["y"].mean() for i in people]), np.mean([np.nanmean(tab[i]["m"]) for i in people])])
    else:
        mu = mu0
    base = pi0 if allowed is None else np.where(allowed, pi0, 0) / pi0[allowed].sum()
    if not len(people):
        return mu, base
    l, pi = np.stack([surprise(tab[i], mu).sum(1) for i in people]), base.copy()
    for _ in range(rounds):
        w = np.log(np.maximum(pi, 1e-300)) + l
        w = np.exp(w - w.max(1, keepdims=True))
        w /= w.sum(1, keepdims=True)
        pi = (w.sum(0) + strength * base) / (len(people) + strength)
    return mu, pi


def estimate(d, mu, pi, learn=True):
    """Estimate at every moment. learn: the person's own readings change the weights of the types."""
    w = np.log(np.maximum(pi, 1e-300))[:, None] + (np.c_[np.zeros(len(pi)), np.cumsum(surprise(d, mu), 1)] if learn else np.zeros((len(pi), d["G"].shape[1] + 1)))
    w = np.exp(w - w.max(0))
    w = (w / w.sum(0))[:, d["n"]]
    return (w * (d["Q"][..., 0] + mu[0] * d["Q"][..., 1] + mu[1] * d["Q"][..., 2])).sum(0)


def one(d, e):
    a = np.abs(e - d["truth"])
    return a.mean(), (a > 15).mean()


GAPS = [10, 15, 30, 60, 120, 1e9]
NAME = {10: "10 min", 15: "15 min", 30: "30 min", 60: "60 min", 120: "120 min", 1e9: "only the first"}
FLAT = np.full(len(TYPES), 1 / len(TYPES))
ONLY = np.eye(len(TYPES))[MAIN]


def surgery(S, sd, rng):
    """Everything learned on other surgery patients (5 groups)."""
    rows, f = [], rng.permutation(np.arange(len(S.keep)) % 5)
    for q in range(5):
        tr, te = S.keep[f != q], S.keep[f == q]
        for j in (0, 1):
            th = fit(S, tr, j, sd, rng)
            ty, mu = make_types(th), th[:2].numpy()
            _, pi = hospital(table(S, tr, ty, j, 30, sd, 1), tr, mu, FLAT, strength=2)
            for g in GAPS:
                t = table(S, te, ty, j, g, sd, 2)
                for i, d in t.items():
                    for name, e in {"reading held": d["held"], "mean of all readings": d["mean"], "one trust for all": estimate(d, mu, ONLY, False), "+ learns the person": estimate(d, mu, pi),
                                    "+ learns the person, no signals": estimate(d, mu, np.where(READ_ONLY, pi + 1e-4, 0) / (pi + 1e-4)[READ_ONLY].sum())}.items():
                        rows.append((i, g, name, j, *one(d, e)))
    return pd.DataFrame(rows, columns=["person", "gap", "method", "bp", "error", "over15"])


def icu(S, I, sd, rng):
    rows, f, shares, fits = [], rng.permutation(np.arange(len(I.keep)) % 4), {}, {}
    for j in (0, 1):
        th = fit(S, S.keep, j, sd, rng)
        ty, mu0 = make_types(th), th[:2].numpy()
        _, pi0 = hospital(table(S, S.keep, ty, j, 30, sd, 1), S.keep, mu0, FLAT, strength=2)
        fits["surgery", j], shares["surgery", j] = th, pi0
        own = [fit(I, I.keep[f != q], j, sd, rng) for q in range(4)]
        fits["ICU", j] = own[0]
        for g in GAPS:
            tab = table(I, I.keep, ty, j, g, sd, 2)
            for q in range(4):
                tr, te = rng.permutation(I.keep[f != q]), I.keep[f == q]
                E = {"one trust for all, from surgery": (mu0, ONLY, False), "+ learns the person": (mu0, pi0, True)}
                for n in (10, 25, 50, 100):
                    E[f"+ learns person and hospital ({n} people)"] = (*hospital(tab, tr[:n], mu0, pi0), True)
                E["+ learns the hospital only (50 people)"] = (*hospital(tab, tr[:50], mu0, pi0), False)
                E["person and hospital (50), no signals"] = (*hospital(tab, tr[:50], mu0, pi0 + 1e-4, allowed=READ_ONLY), True)
                if g == 30 and q == 0:
                    shares["ICU, 100 people", j] = hospital(tab, tr[:100], mu0, pi0)[1]
                for i in te:
                    d = tab[i]
                    for name, e in {"reading held": d["held"], "mean of all readings": d["mean"], **{k: estimate(d, *v) for k, v in E.items()}}.items():
                        rows.append((i, g, name, j, *one(d, e)))
                ty2, mu2 = make_types(own[q]), own[q][:2].numpy()                       # upper limit: learned on ICU patients with an arterial line
                _, pi2 = hospital(table(I, tr, ty2, j, 30, sd, 1), tr, mu2, FLAT, strength=2) if g == GAPS[0] else (None, shares["own", j, q])
                shares["own", j, q] = pi2
                for i, d in table(I, te, ty2, j, g, sd, 2).items():
                    rows.append((i, g, "learned on ICU patients with arterial line", j, *one(d, estimate(d, mu2, pi2))))
    return pd.DataFrame(rows, columns=["person", "gap", "method", "bp", "error", "over15"]), shares, fits


def show(A, label, rng, versus):
    P = A.pivot_table(index=["method", "gap", "person"], columns="bp", values="error")
    X = A[A.bp == 0].set_index(["method", "gap", "person"]).over15
    methods, people = list(dict.fromkeys(A.method)), np.sort(A.person.unique())
    boot = rng.integers(0, len(people), (3000, len(people)))
    print(f"\n===== {label}: {len(people)} people =====\nSBP / DBP error (mmHg) and share of time with an SBP error above 15 mmHg, by time between readings")
    print("| method | " + " | ".join(NAME[g] for g in GAPS) + " |\n|" + "---|" * (len(GAPS) + 1))
    for m in methods:
        print(f"| {m} | " + " | ".join(f"{P.loc[(m, g)][0].mean():.1f} / {P.loc[(m, g)][1].mean():.1f}, {X.loc[(m, g)].mean():.0%}" for g in GAPS) + " |")
    for ref in versus:
        print(f"\nSBP error minus '{ref}' (95% interval); people made worse / better by more than 2 mmHg in SBP or DBP")
        print("| method | " + " | ".join(NAME[g] for g in GAPS[1:]) + " |\n|" + "---|" * len(GAPS))
        for m in methods:
            if m == ref:
                continue
            c = []
            for g in GAPS[1:]:
                d = (P.loc[(m, g)] - P.loc[(ref, g)]).loc[people].values
                lo, hi = np.percentile(d[:, 0][boot].mean(1), [2.5, 97.5])
                c.append(f"{d[:, 0].mean():+.2f} ({lo:+.2f} to {hi:+.2f}); {(d > 2).any(1).mean():.0%} / {(d < -2).any(1).mean():.0%}")
            print(f"| {m} | " + " | ".join(c) + " |")
    print(flush=True)


CODE = r'''
import numpy as np, glob, torch
import torch.nn as nn
import torch.nn.functional as F
torch.set_grad_enabled(False)
FS = 125
class ResBlock(nn.Module):
    def __init__(self, i, o, k, drop):
        super().__init__()
        self.b1, self.c1 = nn.BatchNorm1d(i), nn.Conv1d(i, o, k, stride=2, padding=k // 2, bias=False)
        self.b2, self.c2 = nn.BatchNorm1d(o), nn.Conv1d(o, o, k, padding=k // 2, bias=False)
        self.skip, self.drop = nn.Conv1d(i, o, 1, stride=2, bias=False), nn.Dropout(drop)
    def forward(self, x):
        h = F.relu(self.b1(x))
        return self.skip(h) + self.c2(self.drop(F.relu(self.b2(self.c1(h)))))
class Encoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        w = list(m["widths"])
        self.stem = nn.Conv1d(2, w[0], 15, stride=2, padding=7, bias=False)
        self.blocks = nn.Sequential(*[ResBlock(a, b, m["kernel"], m["dropout"]) for a, b in zip([w[0]] + w[:-1], w)])
        self.norm, self.proj = nn.BatchNorm1d(w[-1]), nn.Linear(2 * w[-1], m["latent"])
    def forward(self, x):
        h = F.relu(self.norm(self.blocks(self.stem(x))))
        return self.proj(torch.cat([h.mean(-1), h.amax(-1)], 1))
def load(seed):
    k = torch.load(glob.glob(f"/kaggle/input/**/ratta_work/models/vitaldb_reg_mixup_seed{seed}.pt", recursive=True)[0], map_location="cpu", weights_only=False)
    e, h, s = Encoder(k["model_cfg"]).eval(), nn.Linear(k["model_cfg"]["latent"], 2).eval(), k["state"]
    e.load_state_dict({a[8:]: v for a, v in s.items() if a.startswith("encoder.")})
    h.load_state_dict({a[5:]: v for a, v in s.items() if a.startswith("head.")})
    return e, h, s["y_mean"].numpy(), s["y_sd"].numpy()
def read(models, x):
    P, Z = [], []
    for e, h, mu, sd in models:
        z = torch.cat([e(torch.from_numpy(x[i:i + 1024])) for i in range(0, len(x), 1024)])
        Z.append(z.numpy()); P.append(h(z).numpy() * sd + mu)
    return np.stack(P, 1), np.stack(Z, 1)
'''


def icu_steps():
    """The 192 MIMIC development patients, read by the surgery models with the code of pilot step A."""
    ns = {}
    torch.set_default_dtype(torch.float32)
    exec(Path(os.environ["EXP2_CODE"]).read_text() if "EXP2_CODE" in os.environ else CODE, ns)
    split = json.loads(Path(glob.glob("/kaggle/input/**/ratta_work/splits/split_27b33bc9.json", recursive=True)[0]).read_text())["patients"]
    models = [ns["load"](s) for s in (0, 1, 2)]
    with np.load(glob.glob("/kaggle/input/**/ratta_work/train/mimic.npz", recursive=True)[0]) as f:
        sub, seg, y, x = f["subject"].astype(str), f["segment"], f["pulsedb"], f["x"]
    out = {k: [] for k in ("Y", "P", "length")}
    for s in [s for s in np.unique(sub) if split.get(f"mimic:{s}") == "dev"]:
        i = np.flatnonzero(sub == s)
        i = i[np.argsort(seg[i], kind="stable")]
        out["Y"].append(y[i]); out["P"].append(ns["read"](models, x[i].astype(np.float32))[0]); out["length"].append(len(i))
    torch.set_default_dtype(torch.float64)                           # the network code works with 32 bits and without gradients; the rest does not
    torch.set_grad_enabled(True)
    return {k: np.array(v) if k == "length" else np.concatenate(v) for k, v in out.items()}


if __name__ == "__main__":
    S = Pop(np.load(os.environ.get("EXP2_IN") or glob.glob("/kaggle/input/**/exp2_pilot/minutes.npz", recursive=True)[0]), 1., 45)
    I = Pop(dict(np.load(os.environ["EXP2_ICU"])) if "EXP2_ICU" in os.environ else icu_steps(), 100 / 60, 100)
    print(f"surgery {len(S.keep)} people, ICU {len(I.keep)} people, {len(TYPES)} types ({time.time() - T0:.0f} s)", flush=True)
    for sd, note in ((8., "readings with a random error, SD 8 mmHg"), (0., "exact readings")):
        rng = np.random.default_rng(20261230)
        A = surgery(S, sd, rng)
        A.to_csv(OUT / f"surgery_sd{sd:.0f}.csv", index=False)
        show(A, f"SURGERY, {note}", rng, ["reading held", "+ learns the person, no signals"])
        B, shares, fits = icu(S, I, sd, rng)
        B.to_csv(OUT / f"icu_sd{sd:.0f}.csv", index=False)
        show(B, f"ICU, learned on SURGERY patients, then only cuff readings, {note}", rng, ["reading held", "one trust for all, from surgery"])
        for (h, j), th in fits.items():
            print(f"{h}, {'SBP' if j == 0 else 'DBP'}: " + ", ".join(f"{n} {(v.exp() if l else v):.2f}" for n, v, l in zip(NAMES, th, LOG)))
        for k, v in shares.items():
            if len(k) == 2:
                T = np.array(TYPES)
                print(f"shares of the types, {k[0]}, {'SBP' if k[1] == 0 else 'DBP'}: restless " + ", ".join(f"x{a:g} {v[T[:, 0] == a].sum():.0%}" for a in RESTLESS) + " | speed "
                      + ", ".join(f"x{b:.2g} {v[T[:, 1] == b].sum():.0%}" for b in SPEED) + " | signals " + ", ".join(f"x{c:g} {v[T[:, 2] == c].sum():.0%}" for c in GAIN))
        print(f"({time.time() - T0:.0f} s)", flush=True)
    print("DONE")
