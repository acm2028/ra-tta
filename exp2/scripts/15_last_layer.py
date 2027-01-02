"""Experiment 2, pilot step L (development only): can the pulse signal say more about changes of blood pressure?

With real cuff readings the signals added almost nothing in the ICU (step I). The frozen network was trained to give the level of blood pressure of a stranger. What the
method needs is the change inside one person. So only the last layer is learned again, by one closed formula: inside each person, the features of the frozen
network (PPG alone, three training runs) are fitted to blood pressure after the person's own average is taken away from both. Nothing else is trained; no GPU.
Learned on the training people of experiment 1 (1,300 ICU and 1,293 surgery patients, 60 windows each), tested on its development people (192 ICU) and on
the 266 surgery patients of steps B to H. All already used.

RULE, fixed on 29 December 2026 before any result: the new last layer is kept if, with one cuff reading (random error SD 8) an hour, the SBP error is at least 0.3 mmHg
lower than with the network's own output (PPG alone) in the ICU, with the 95% interval below 0, and not more than 0.3 mmHg higher in surgery (upper end of the
95% interval). Three versions are compared: learned in surgery, in the ICU, in both. "Both" is the main one, because it must also serve a third hospital."""
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent))
import exp2lib as X  # noqa: E402

torch, T0, GAPS = X.torch, time.time(), [30, 60]
one = lambda pat: glob.glob(f"/kaggle/input/**/ratta_work/{pat}", recursive=True)[0]
OLD, NEW = "network output", ["last layer from surgery", "last layer from the ICU", "last layer from both"]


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
    """The chosen method of step I: the place's own 14 numbers, 108 + 12 experts, shares from the cuff readings of `who`. People: dicts with t, y (readings), m, line."""

    def __init__(self, th, j, P, who, g, silent=False):
        self.th, self.j, (self.ty, lab) = th, j, X.make_types(th, (.25, 1.))
        K = len(lab)
        self.keep = np.r_[np.zeros(K, bool), np.ones(len(KEEP), bool)]
        ok = np.r_[lab[:, 2] == 0, np.ones(len(KEEP), bool)] if silent else None
        self.mu, pi = X.hospital({i: self.table(P[i], g, True) for i in who}, list(who), th[:2].numpy(), np.r_[np.full(K, .9 / K), np.full(len(KEEP), .1 / len(KEEP))], allowed=ok)
        self.pi = floor(pi, self.keep)
        self.noise2 = np.zeros(K + len(KEEP))

    def table(self, d, g, short=False):
        r, j = X.spaced(d["t"], g), self.j
        q = r[1:] if short and len(r) > 1 else np.arange(1, len(d["t"]))
        return add_keep(X.entry(self.ty, d["t"][r], d["y"][r, j], d["m"][r, j], d["t"][q], d["m"][q, j], d["line"][q, j]), self.th, d["t"][r], d["y"][r, j], d["t"][q])

    def __call__(self, d, g):
        e = self.table(d, g)
        return answer(e, weights(e, self.mu, self.pi), self.mu, self.noise2)[0], e


def data():
    """Training people: features and blood pressure per window. Test people: times, line, features per moment."""
    if "EXP2_TEST" in os.environ:                                    # artificial: five features follow blood pressure inside a person, the network output only weakly
        r, tr, te = np.random.default_rng(0), {}, {}
        for place, f, n in (("surgery", "s.npz", 40), ("ICU", "i.npz", 60)):
            D = np.load(Path(os.environ["EXP2_TEST"]) / f)
            o, people = np.r_[0, np.cumsum(D["length"])], []
            for a, b in zip(o[:-1], o[1:]):
                Y = D["Y"][a:b].astype(float)
                F = np.c_[Y + r.normal(0, 9, Y.shape) + r.normal(0, 30, 2), r.normal(0, 1, (b - a, 6))]
                people.append((np.arange(b - a) * (1. if place == "surgery" else 100 / 60), Y, F, D["P"][a:b].mean(1).astype(float)))
            tr[place] = tuple(np.concatenate(v) for v in ([p[2][::5] for p in people[:n // 2]], [p[1][::5] for p in people[:n // 2]], [[k] * len(p[1][::5]) for k, p in enumerate(people[:n // 2])]))
            ok = np.isfinite(tr[place][0]).all(1) & np.isfinite(tr[place][1]).all(1)
            tr[place] = tuple(v[ok] for v in tr[place])
            te[place] = people[n // 2:]
        return tr, te
    models = [X.load(s) for s in (0, 1, 2)]

    def features(x):
        x = x.astype(np.float32).copy()
        x[:, 0] = 0
        with torch.no_grad():
            Z = [torch.cat([e(torch.from_numpy(x[i:i + 1024])) for i in range(0, len(x), 1024)]) for e, *_ in models]
            out = np.mean([h(z).numpy() * sd + mu for z, (_, h, mu, sd) in zip(Z, models)], 0)
        return np.concatenate([z.numpy() for z in Z], 1), out

    split = json.loads(Path(one("splits/split_27b33bc9.json")).read_text())["patients"]
    tr, te = {}, {"surgery": [], "ICU": []}
    for place, name, lab in (("ICU", "mimic", "pulsedb"), ("surgery", "vitaldb", "y")):
        with np.load(one(f"train/{name}.npz")) as f:
            sub, y, x = f["subject"].astype(str), f[lab].astype(float), f["x"]
            seg = f["segment"] if "segment" in f.files else np.arange(len(sub))
        F, Y, G = [], [], []
        for k, s in enumerate(np.unique(sub)):
            i = np.flatnonzero(sub == s)
            i = i[np.argsort(seg[i], kind="stable")]
            if place == "ICU" and split.get(f"mimic:{s}") == "dev":
                z, m = features(x[i])
                te["ICU"].append((np.arange(len(i)) * 100 / 60, y[i], z, m))
                continue
            i = i[np.unique(np.linspace(0, len(i) - 1, 60).astype(int))]
            i = i[np.isfinite(y[i]).all(1)]
            if len(i) >= 20:
                F.append(features(x[i])[0]); Y.append(y[i]); G.append(np.full(len(i), k))
        tr[place] = (np.concatenate(F), np.concatenate(Y), np.concatenate(G))
        del x
        print(f"  {place}: {len(F)} training people, {len(tr[place][0])} windows, {F[0].shape[1]} features, {time.time() - T0:.0f} s", flush=True)
    M = np.load(glob.glob("/kaggle/input/**/exp2_pilot/minutes.npz", recursive=True)[0])
    files = {int(Path(f).stem): f for f in glob.glob("/kaggle/input/**/ratta_work/streams/*.npz", recursive=True)}
    o = np.r_[0, np.cumsum(M["length"])]
    for i, c in enumerate(M["case"]):
        d = np.load(files[int(c)])
        use = np.flatnonzero(d["level"] >= 1)
        z, m = features(d["x"][use])
        at, T = d["minute"].astype(int)[use], int(M["length"][i])
        Z, R = np.full((T, z.shape[1]), np.nan), np.full((T, 2), np.nan)
        for t in np.unique(at):
            Z[t], R[t] = z[at == t].mean(0), np.median(m[at == t], 0)
        te["surgery"].append((np.arange(T) * 1., M["Y"][o[i]:o[i + 1]].astype(float), Z, R))
    print(f"  test people read: {len(te['ICU'])} ICU, {len(te['surgery'])} surgery, {time.time() - T0:.0f} s", flush=True)
    return tr, te


def center(v, g):
    n = np.bincount(g)
    return v - (np.stack([np.bincount(g, v[:, c]) for c in range(v.shape[1])], 1) / np.maximum(n, 1)[:, None])[g]


def last_layer(parts):
    """Ridge inside the person; strength chosen on held-out people. Places count the same."""
    F = np.concatenate([center(f, g) / np.sqrt(len(f)) for f, _, g in parts])
    Y = np.concatenate([center(y, g) / np.sqrt(len(y)) for _, y, g in parts])
    G = np.concatenate([g + 100000 * k for k, (_, _, g) in enumerate(parts)])
    s = np.sqrt((F ** 2).sum(0)) + 1e-12
    F = F / s
    ids = np.unique(G)
    hold = np.isin(G, np.random.default_rng(5).permutation(ids)[:len(ids) // 5])
    best, A, B = None, F[~hold].T @ F[~hold], F[~hold].T @ Y[~hold]
    for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1, 10):
        w = np.linalg.solve(A + lam * np.eye(len(A)), B)
        r = 1 - ((Y[hold] - F[hold] @ w) ** 2).sum(0) / (Y[hold] ** 2).sum(0)
        if best is None or r.sum() > best[0]:
            best = (r.sum(), lam, r)
    w = np.linalg.solve(F.T @ F + best[1] * np.eye(len(A)), F.T @ Y)
    return w / s[:, None], best


def trail(R):
    return np.stack([np.nanmean(R[max(0, t - 2):t + 1], 0) if np.isfinite(R[max(0, t - 2):t + 1, 0]).any() else [np.nan] * 2 for t in range(len(R))])


TR, TE = data()
W = {}
for name, parts in zip(NEW, (["surgery"], ["ICU"], ["surgery", "ICU"])):
    W[name], (_, lam, r) = last_layer([TR[p] for p in parts])
    print(f"{name}: strength {lam}, share of the change inside a held-out training person explained: SBP {r[0]:.1%}, DBP {r[1]:.1%}")
MF, MY = np.mean([TR[p][0].mean(0) for p in TR], 0), np.mean([TR[p][1].mean(0) for p in TR], 0)
P = {}
for place in TE:
    P[place] = []
    rng = np.random.default_rng(3)
    for t, Y, Z, R in TE[place]:
        S = {OLD: trail(R)} | {n: trail((Z - MF) @ W[n] + MY) for n in NEW}
        ok, y = np.isfinite(Y[:, 0]) & np.isfinite(S[OLD][:, 0]), np.isfinite(Y[:, 0])
        if not ok.any():
            continue
        q = np.flatnonzero(y)
        q = q[q >= np.flatnonzero(ok)[0]]
        if len(q) > (45 if place == "surgery" else 100):
            P[place].append({"t": t[q] - t[q[0]], "line": Y[q], "y": Y[q] + rng.normal(0, 8, (len(q), 2)), **{n: v[q] for n, v in S.items()}})
    for n in S:
        c = [[np.corrcoef(d[n][k, j], d["line"][k, j])[0, 1] for j in (0, 1)] for d in P[place] if (k := np.isfinite(d[n][:, 0])).sum() > 20 and d[n][k, 0].std() > 0]
        print(f"  {place}, {n}: correlation with blood pressure inside a person, median SBP {np.nanmedian([a for a, _ in c]):.2f}, DBP {np.nanmedian([b for _, b in c]):.2f} ({len(c)} people)", flush=True)
rows = []
for j in (0, 1):
    rng = np.random.default_rng(20261233 + j)
    fS, fI = rng.permutation(np.arange(len(P["surgery"])) % 4), rng.permutation(np.arange(len(P["ICU"])) % 4)
    pick = {place: [rng.permutation(np.flatnonzero(f != k)) for k in range(4)] for place, f in (("surgery", fS), ("ICU", fI))}
    for n in (OLD, *NEW):
        Q = {place: [{"t": d["t"], "y": d["y"], "line": d["line"], "m": d[n]} for d in P[place]] for place in P}
        seq = lambda d, g: (lambda r: (d["t"][r], d["y"][r, j], d["m"][r, j]))(X.spaced(d["t"], g)[:24])
        base = None
        for place, f in (("surgery", fS), ("ICU", fI)):
            for k in range(4):
                tr = pick[place][k]
                if place == "surgery" or base is None:
                    who = tr if place == "surgery" else np.arange(len(Q["surgery"]))
                    draws = []
                    for i in who:
                        d = Q["surgery"][i]
                        for _ in range(2):
                            r = [0]
                            while len(r) < 24:
                                nx = np.flatnonzero(d["t"] >= d["t"][r[-1]] + max(1, np.exp(rng.uniform(np.log(3), np.log(120)))))
                                if not len(nx):
                                    break
                                r.append(nx[0])
                            draws.append((d["t"][r], d["y"][r, j], d["m"][r, j]))
                    th = X.fit(draws, 8.)
                    if place == "ICU":
                        base = th
                for g in GAPS:
                    own = th if place == "surgery" else refit([seq(Q["ICU"][i], g) for i in tr[:50]], base)
                    mods = {n: Model(own, j, Q[place], tr[:50], g)} | ({"no signals": Model(own, j, Q[place], tr[:50], g, silent=True)} if n == OLD else {})
                    for i in np.flatnonzero(f == k):
                        for name, mod in mods.items():
                            c, e = mod(Q[place][i], g)
                            rows.append((place, name, g, j, i, np.abs(c - e["truth"]).mean()))
                        if n == OLD:
                            rows.append((place, "last reading held", g, j, i, np.abs(e["held"] - e["truth"]).mean()))
        print(f"  {'SBP' if j == 0 else 'DBP'}, {n} done, {time.time() - T0:.0f} s", flush=True)
A = pd.DataFrame(rows, columns=["place", "method", "gap", "bp", "person", "a"])
T, rng = A.set_index(["place", "method", "gap", "bp", "person"]).a.sort_index(), np.random.default_rng(1)
cols = [(p, g) for p in ("ICU", "surgery") for g in GAPS]
head = " | ".join(f"{p}, one reading every {g} min" for p, g in cols) + " |\n|" + "---|" * 5
print("\nReadings with a random error of SD 8 mmHg. SBP / DBP error (mmHg) against the arterial line; in brackets people more than 2 mmHg worse than with the last reading held\n| signal | " + head)
for m in ("last reading held", "no signals", OLD, *NEW):
    c = []
    for p, g in cols:
        a, h = (np.stack([T.loc[(p, n, g, j)].values for j in (0, 1)], 1) for n in (m, "last reading held"))
        c.append(f"{a[:, 0].mean():.1f} / {a[:, 1].mean():.1f}" + ("" if m == "last reading held" else f" ({((a - h) > 2).any(1).mean():.0%})"))
    print(f"| {m} | " + " | ".join(c) + " |")
print("\nSBP error of the first minus the second (95% interval)\n| pair | " + head)
for a, b in [(OLD, "no signals")] + [(n, OLD) for n in NEW] + [(NEW[2], "no signals")]:
    c = []
    for p, g in cols:
        d = T.loc[(p, a, g, 0)].values - T.loc[(p, b, g, 0)].values
        lo, hi = np.percentile(d[rng.integers(0, len(d), (4000, len(d)))].mean(1), [2.5, 97.5])
        c.append(f"{d.mean():+.2f} ({lo:+.2f} to {hi:+.2f})")
    print(f"| {a} minus {b} | " + " | ".join(c) + " |")
print(f"DONE {time.time() - T0:.0f} s")
