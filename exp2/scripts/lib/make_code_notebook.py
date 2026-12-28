"""Experiment 2: shared code, written to a file so that later notebooks can attach it instead of repeating it."""
from pathlib import Path

CODE = r'''"""Shared code of experiment 2: the frozen surgery networks of experiment 1, the signal steps, and the trust model of pilot step D."""
import glob
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal as ss

warnings.filterwarnings("ignore")
D64, FS = torch.float64, 125


# ------------------------------------------------------------------ networks of experiment 1 (read only)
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


def load(seed, root="/kaggle/input"):
    k = torch.load(glob.glob(f"{root}/**/ratta_work/models/vitaldb_reg_mixup_seed{seed}.pt", recursive=True)[0], map_location="cpu", weights_only=False)
    e, h, s = Encoder(k["model_cfg"]).eval(), nn.Linear(k["model_cfg"]["latent"], 2).eval(), k["state"]
    e.load_state_dict({a[8:]: v for a, v in s.items() if a.startswith("encoder.")})
    h.load_state_dict({a[5:]: v for a, v in s.items() if a.startswith("head.")})
    return e, h, s["y_mean"].numpy(), s["y_sd"].numpy()


def read(models, x):
    """SBP and DBP of every window and training run: (windows, runs, 2)."""
    out = []
    with torch.no_grad():
        for e, h, mu, sd in models:
            z = torch.cat([e(torch.from_numpy(x[i:i + 1024])) for i in range(0, len(x), 1024)])
            out.append(h(z).numpy() * sd + mu)
    return np.stack(out, 1)


# ------------------------------------------------------------------ signal steps of experiment 1 at 125 Hz
def band(x, lo, hi):
    return ss.sosfiltfilt(ss.butter(2, [lo / (FS / 2), hi / (FS / 2)], btype="band", output="sos"), x, axis=-1, padtype="even", padlen=min(x.shape[-1] - 1, FS))


def model_input(ecg, ppg):
    """(windows, 1250) each -> (windows, 2, 1250) float32 and an ok mask."""
    out, ok = [], True
    for x, b in ((ecg, (.5, 40.)), (ppg, (.5, 8.))):
        x = np.asarray(x, np.float64)
        fin = np.isfinite(x).all(-1)
        x0 = np.where(fin[..., None], x, 0.)
        y = band(x0, *b)
        y = y - y.mean(-1, keepdims=True)
        sd = y.std(-1, keepdims=True)
        good = fin & (sd[..., 0] > 1e-6 * (1 + np.abs(x0).max(-1)))
        out.append(np.where(good[..., None], np.clip(y / np.where(sd > 0, sd, 1), -8, 8), 0.))
        ok = ok & good
    return np.stack(out, -2).astype(np.float32), np.asarray(ok)


def ppg_quality(x):
    """Median correlation of each pulse with the average pulse of the window; NaN with fewer than five pulses (rule of experiment 1: read from 0.80)."""
    x = np.asarray(x, float)
    if not np.isfinite(x).all() or np.ptp(x) == 0:
        return np.nan
    y = band(x, .5, 8.)
    d = np.gradient(y) * FS
    up, _ = ss.find_peaks(d, distance=int(.3 * FS), height=.3 * np.percentile(d, 98))
    foot = []
    for i, u in enumerate(up):
        lo = up[i - 1] if i else 0
        m = lo + int(np.argmin(y[lo:u + 1]))
        if 0 < m < u:
            foot.append(u - (y[u] - y[m]) / d[u] * FS)
    f = np.round(foot).astype(int)
    if len(f) < 6:
        return np.nan
    ln = np.diff(f)
    ok = (np.abs(ln - np.median(ln)) <= .2 * np.median(ln)) & (f[:-1] >= 0)
    if ok.sum() < 5:
        return np.nan
    P = np.array([np.interp(np.linspace(0, 1, 100), np.linspace(0, 1, n), y[s:s + n]) for s, n in zip(f[:-1][ok], ln[ok])])
    P -= P.mean(1, keepdims=True)
    T, sd = P.mean(0), np.linalg.norm(P, axis=1)
    return np.nan if (sd == 0).any() or np.linalg.norm(T) == 0 else float(np.median(P @ T / (sd * np.linalg.norm(T))))


# ------------------------------------------------------------------ the trust model: 14 numbers for each of SBP and DBP
NAMES = ["mu_b", "mu_m", "sA", "s1", "t1", "s2", "t2", "gA", "gD", "sO", "sE", "tE", "sW", "sR"]
LOG = np.array([n not in ("mu_b", "mu_m", "gA", "gD") for n in NAMES])
AT = {n: i for i, n in enumerate(NAMES)}


def unpack(th):
    p = {n: (th[..., i].exp() if LOG[i] else th[..., i]) for i, n in enumerate(NAMES)}
    return {n: (v ** 2 if n[0] == "s" else v) for n, v in p.items()}


def cov(p, dt):
    """Covariances BP-BP, BP-network, network-network at time differences dt (minutes)."""
    D = p["s1"] * torch.exp(-dt / p["t1"]) + p["s2"] * torch.exp(-dt / p["t2"])
    return p["sA"] + D, p["gA"] * p["sA"] + p["gD"] * D, p["gA"] ** 2 * p["sA"] + p["gD"] ** 2 * D + p["sO"] + p["sE"] * torch.exp(-dt / p["tE"])


def joint(p, t, seen):
    n = t.shape[-1]
    bb, bm, mm = cov(p, (t[..., :, None] - t[..., None, :]).abs())
    C, eye = torch.zeros(bb.shape[:-2] + (2 * n, 2 * n), dtype=D64), torch.eye(n, dtype=D64)
    C[..., 1::2, 1::2], C[..., 0::2, 0::2], C[..., 1::2, 0::2], C[..., 0::2, 1::2] = bb + p["sR"] * eye, mm + p["sW"] * eye, bm, bm
    C = C * seen[..., :, None] * seen[..., None, :]
    return C + torch.diag_embed((1 - seen) + 1e-6)


def fit(seqs, noise, steps=350):
    """seqs: list of (minutes, readings, network), at most 24 readings each. Best forecast of every reading from the earlier readings and the network."""
    n = max(len(s[0]) for s in seqs)
    t, y, m, sy, sm = (np.zeros((len(seqs), n)) for _ in range(5))
    for a, (q, r, v) in enumerate(seqs):
        k = len(q)
        t[a, :k], y[a, :k], sy[a, :k], m[a, :k], sm[a, :k] = q, r, 1, np.nan_to_num(v), np.isfinite(v)
    tt, seen = torch.tensor(t, dtype=D64), torch.tensor(np.stack([sm, sy], 2).reshape(len(t), 2 * n), dtype=D64)
    z, is_y = torch.tensor(np.stack([m, y], 2).reshape(len(t), 2 * n), dtype=D64), torch.tensor(np.tile([0., 1.], n), dtype=D64)
    th0 = torch.tensor([(y * sy).sum() / sy.sum(), (m * sm).sum() / max(sm.sum(), 1), *np.log([12., 8., 10., 12., 90.]), .5, .5, *np.log([6., 5., 30., 2., max(noise, .7)])], dtype=D64)
    th = th0.clone().requires_grad_(True)
    opt, scale = torch.optim.Adam([th], lr=.04), torch.tensor([20., 20.] + [1.] * 12, dtype=D64)
    for s in range(steps):
        p = {k: v[..., None, None] for k, v in unpack(th).items()}
        L = torch.linalg.cholesky(joint(p, tt, seen))
        u = torch.linalg.solve_triangular(L, ((z - th[0] * is_y - th[1] * (1 - is_y)) * seen)[..., None], upper=False)[..., 0]
        nll = (.5 * torch.clamp(u ** 2, max=25.) + torch.log(torch.diagonal(L, dim1=-2, dim2=-1))) * seen
        loss = (nll * (is_y + .1 * (1 - is_y))).sum() / 3 + .5 * (((th - th0) / scale) ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
        if s == int(.7 * steps):
            opt.param_groups[0]["lr"] = .01
    return th.detach()


RESTLESS, SPEED, GAIN = [1 / 16, 1 / 8, 1 / 4, 1 / 2, 1., 2.], [1 / 3, 1., 3.], [0., .5, 1.]


def make_types(th, noise=(1.,)):
    """Variants of one person: BP more or less restless, faster or slower, signals useful or not, cuff noise smaller or not. Returns parameters and labels."""
    lab = [(a, b, c, d) for d in noise for c in GAIN for b in SPEED for a in RESTLESS]
    q = th.repeat(len(lab), 1)
    for k, (a, b, c, d) in enumerate(lab):
        for n in ("s1", "s2"):
            q[k, AT[n]] += .5 * np.log(a)
        for n in ("t1", "t2"):
            q[k, AT[n]] += np.log(b)
        q[k, AT["gA"]] *= c; q[k, AT["gD"]] *= c; q[k, AT["sR"]] += .5 * np.log(d)
    return q, np.array(lab)


def person(types, t, y, m, tq, mq):
    """One person, all types. Everything is linear in the hospital means mu_b and mu_m. t: reading times; tq, mq: moments of the estimate and the network then.
    G (type, reading, 3) scaled surprise of each reading, S its log spread, Q (type, moment, 3) the estimate, V (type, moment) its variance without cuff noise."""
    t, y, m, tq, mq = (np.asarray(v, float) for v in (t, y, m, tq, mq))
    n, K, p = len(t), len(types), {k: v[:, None, None] for k, v in unpack(types).items()}
    seen = np.ones(2 * n)
    seen[0::2] = np.isfinite(m)
    sn, tt = torch.tensor(seen, dtype=D64), torch.tensor(t, dtype=D64)
    L = torch.linalg.cholesky(joint(p, tt, sn))
    rhs = np.zeros((2 * n, 3))
    rhs[0::2, 0], rhs[1::2, 0], rhs[1::2, 1], rhs[0::2, 2] = np.nan_to_num(m), y, 1, seen[0::2]
    U = torch.linalg.solve_triangular(L, torch.tensor(rhs, dtype=D64).expand(K, -1, -1), upper=False)
    G, S = U[:, 1::2].numpy(), torch.log(torch.diagonal(L, dim1=-2, dim2=-1))[:, 1::2].numpy()
    bb, bm, mm = cov(p, (tt[:, None] - torch.tensor(tq, dtype=D64)[None]).abs())
    kb, km = torch.zeros(K, 2 * n, len(tq), dtype=D64), torch.zeros(K, 2 * n, len(tq), dtype=D64)
    kb[:, 1::2], kb[:, 0::2], km[:, 1::2], km[:, 0::2] = bb, bm, bm, mm
    V = torch.linalg.solve_triangular(L, torch.cat([kb, km], 2) * sn[:, None], upper=False)
    before = torch.tensor((np.repeat(t, 2)[:, None] < tq[None] - 1e-9).astype(float), dtype=D64)
    Vb, Vm = V[..., :len(tq)] * before, V[..., len(tq):] * before
    b0, c0, m0 = (v[..., 0] for v in cov(p, torch.zeros(1, 1, dtype=D64)))
    c, vm = c0 - (Vb * Vm).sum(1), m0 + p["sW"][..., 0] - (Vm ** 2).sum(1)
    there = torch.tensor(np.isfinite(mq).astype(float), dtype=D64)
    gain = c / vm * there
    Mb, Mm = torch.einsum("ket,kei->kti", Vb, U), torch.einsum("ket,kei->kti", Vm, U)
    Q = torch.stack([Mb[..., 0] + gain * (torch.tensor(np.nan_to_num(mq), dtype=D64) - Mm[..., 0]), 1 - Mb[..., 1] + gain * Mm[..., 1], -Mb[..., 2] - gain * (1 - Mm[..., 2])], 2)
    return G, S, Q.numpy(), (b0 - (Vb ** 2).sum(1) - gain * c).numpy()


def surprise(d, mu):
    u = d["G"][..., 0] - mu[0] * d["G"][..., 1] - mu[1] * d["G"][..., 2]
    return -.5 * np.minimum(u ** 2, 16) - d["S"]


def hospital(tab, people, mu0, pi0, strength=10., rounds=60, allowed=None):
    """Average BP, average network output and shares of the types, from the cuff readings of `people` only."""
    base = pi0 if allowed is None else np.where(allowed, pi0 + 1e-6, 0) / (pi0 + 1e-6)[allowed].sum()
    if not len(people):
        return mu0, base
    k = len(people) / (len(people) + strength)
    net = [np.nanmean(tab[i]["m"]) for i in people if np.isfinite(tab[i]["m"]).any()]
    mu = (1 - k) * mu0 + k * np.array([np.mean([tab[i]["y"].mean() for i in people]), np.mean(net) if net else mu0[1]])
    l, pi = np.stack([surprise(tab[i], mu).sum(1) for i in people]), base.copy()
    for _ in range(rounds):
        w = np.log(np.maximum(pi, 1e-300)) + l
        w = np.exp(w - w.max(1, keepdims=True))
        w /= w.sum(1, keepdims=True)
        pi = (w.sum(0) + strength * base) / (len(people) + strength)
    return mu, pi


def weights(d, mu, pi, learn=True):
    w = np.log(np.maximum(pi, 1e-300))[:, None] + (np.c_[np.zeros(len(pi)), np.cumsum(surprise(d, mu), 1)] if learn else np.zeros((len(pi), d["G"].shape[1] + 1)))
    w = np.exp(w - w.max(0))
    return (w / w.sum(0))[:, d["n"]]


def estimate(d, mu, pi, learn=True):
    return (weights(d, mu, pi, learn) * (d["Q"][..., 0] + mu[0] * d["Q"][..., 1] + mu[1] * d["Q"][..., 2])).sum(0)


def entry(types, t, y, m, tq, mq, truth):
    """Everything about one person that the methods below need. Readings t, y, m; moments tq with the network mq and the truth."""
    y = np.asarray(y, float)
    G, S, Q, V = person(types, t, y, m, tq, mq)
    n = np.searchsorted(np.asarray(t, float), np.asarray(tq, float) - 1e-9, side="left")
    return {"G": G, "S": S, "Q": Q, "V": V, "n": n, "truth": np.asarray(truth, float), "held": y[n - 1], "mean": (np.cumsum(y) / np.arange(1, len(y) + 1))[n - 1], "y": y, "m": np.r_[np.asarray(m, float), np.asarray(mq, float)]}


def spaced(t, gap):
    """Indices of readings at least `gap` minutes apart, starting with the first."""
    out = [0]
    for i in range(1, len(t)):
        if t[i] - t[out[-1]] >= gap - 1e-6:
            out.append(i)
    return np.array(out)
'''

out = Path("/kaggle/working/exp2_code")
out.mkdir(parents=True, exist_ok=True)
(out / "exp2lib.py").write_text(CODE)
import sys
sys.path.insert(0, str(out))
import exp2lib
print("written", len(CODE), "characters; torch", exp2lib.torch.__version__)
