"""Experiment 2, pilot step C (development only): how often is a reading needed, and how far should it be trusted?

Surgery: the 280 patients already used in experiment 1. ICU: the 192 MIMIC development patients of experiment 1 (another hospital, 300 ten-second
segments per person, about 100 seconds apart). Nobody new. The surgery models of experiment 1 only read signals; they are not trained.
Readings come at fixed times. Every method sees the same readings and is scored on the same minutes, before the next reading is known."""
import glob
import json
import os
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
T0, OUT = time.time(), Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_trust"))
OUT.mkdir(parents=True, exist_ok=True)
HIST = 9


def trail(a, w):
    v, s = np.isfinite(a), np.where(np.isfinite(a), a, 0).astype(np.float64)
    c, n = np.cumsum(s, 1), np.cumsum(v, 1)
    c[:, w:], n[:, w:] = c[:, w:] - c[:, :-w].copy(), n[:, w:] - n[:, :-w].copy()
    return np.where(n > 0, c / np.maximum(n, 1), np.nan).astype(np.float32)


class Pop:
    """People as arrays (person, time step). step: minutes between two time steps."""

    def __init__(self, D, step, least):
        L = D["length"]
        off, self.N, self.T, self.step = np.r_[0, np.cumsum(L)], len(L), int(L.max()), step

        def pad(a):
            b = np.full((self.N, self.T) + a.shape[1:], np.nan, np.float32)
            for i in range(self.N):
                b[i, :L[i]] = a[off[i]:off[i + 1]]
            return b
        self.Y, P = pad(D["Y"]), pad(D["P"])
        R1 = P.mean(2)
        self.SPREAD, self.R, self.SIG, self.Z0 = P[..., 0].std(2), trail(R1, 3), trail(pad(D["S"]), 3), trail(pad(D["Z"][:, 0].astype(np.float32)), 3)
        self.R5 = np.concatenate([np.full((self.N, 5, 2), np.nan, np.float32), self.R[:, :-5]], 1)
        a, b = trail(R1[..., :1], 10)[..., 0], trail(R1[..., :1] ** 2, 10)[..., 0]
        self.SD10 = np.sqrt(np.maximum(b - a ** 2, 0))
        good, y = np.isfinite(self.Y[..., 0]) & np.isfinite(self.R[..., 0]), np.isfinite(self.Y[..., 0])
        self.start = np.array([np.argmax(g) if g.any() else self.T for g in good])
        self.end = np.array([self.T - np.argmax(q[::-1]) if q.any() else 0 for q in y])
        self.scored = np.array([y[i, self.start[i] + 1:self.end[i]].sum() for i in range(self.N)])
        self.keep = np.flatnonzero(self.scored >= least)
        self.hours = (self.end - self.start) * step / 60

    def reduce(self, people):
        """Ten leading directions of the 128 features, from the training people only."""
        z = np.concatenate([self.Z0[i, self.start[i]:self.end[i]] for i in people])
        z = z[np.isfinite(z).all(1)]
        mu = z.mean(0)
        lam, V = np.linalg.eigh(np.cov((z - mu).T))
        return mu, V[:, ::-1][:, :10] / np.sqrt(lam[::-1][:10])


class State:
    def __init__(self, pop, p, noise):
        self.o, self.p, self.noise, self.k = pop, p, noise, pop.start[p].copy()
        self.r = pop.Y[p, self.k] + noise[0]
        self.n, self.s, self.s2 = np.ones(len(p)), self.r.astype(float).copy(), self.r[:, 0].astype(float) ** 2
        self.off = (self.r - pop.R[p, self.k]).astype(float)                          # sum over the readings of reading minus model
        self.rough, self.w, self.last = np.zeros(len(p)), np.zeros(len(p)), np.full(len(p), np.nan)

    def take(self, i, t):
        o = self.o
        new = o.Y[self.p[i], t] + self.noise[self.n[i].astype(int) % len(self.noise), i]
        ch, gap = new[:, 0] - self.r[i, 0], np.maximum((t - self.k[i]) * o.step, 1)
        self.rough[i], self.w[i], self.last[i] = .6 * self.rough[i] + np.abs(ch) / np.sqrt(gap), .6 * self.w[i] + 1, ch
        d = new - o.R[self.p[i], t]
        self.off[i] += np.where(np.isfinite(d), d, self.off[i] / self.n[i][:, None])   # no signal at the reading: keep the average offset
        self.r[i], self.k[i] = new, t
        self.n[i] += 1
        self.s[i] += new
        self.s2[i] += new[:, 0] ** 2

    def look(self, i, t, Z):
        """X: features for the learned estimates. C: last reading, mean of readings, model + mean offset, model + last offset, model."""
        o, p, k, r, n = self.o, self.p[i], self.k[i], self.r[i], self.n[i]
        M = self.s[i] / n[:, None]
        sd = np.where(n > 1, np.sqrt(np.maximum(self.s2[i] / n - M[:, 0] ** 2, 0)), np.nan)
        ro = np.where(self.w[i] > 0, self.rough[i] / np.maximum(self.w[i], 1e-9), np.nan)
        now = o.R[p, t]
        dR, dS, dz = now - o.R[p, k], o.SIG[p, t] - o.SIG[p, k], Z[p, t] - Z[p, k]
        a = np.stack([(t - k) * o.step, (t - o.start[p]) * o.step, r[:, 0], r[:, 1], n, M[:, 0] - r[:, 0], sd, ro, self.last[i]], 1)
        mean_off = self.off[i] / n[:, None]
        b = np.stack([dR[:, 0], dR[:, 1], now[:, 0] - r[:, 0], now[:, 1] - r[:, 1], o.R[p, k, 0] - r[:, 0], o.SPREAD[p, t], now[:, 0] - o.R5[p, t, 0], o.SD10[p, t], np.sqrt((dz ** 2).sum(1)),
                      now[:, 0] + mean_off[:, 0] - r[:, 0], now[:, 1] + mean_off[:, 1] - r[:, 1]], 1)
        see = np.isfinite(now)
        C = np.stack([r, M, np.where(see, now + mean_off, M), np.where(np.isfinite(dR), r + dR, r), np.where(see, now, np.nan)], 2)      # (rows, SBP/DBP, 5)
        return np.concatenate([a, b, dS[:, :8], o.SIG[p, t], dz], 1).astype(np.float32), C


def collect(pop, people, Z, rng, noise_sd, per_person=1500, copies=6):
    p = np.repeat(people, copies)
    draw = lambda n: np.exp(rng.uniform(np.log(3), np.log(120), n)) / pop.step
    st, due = State(pop, p, rng.normal(0, noise_sd, (64, len(p), 2)).astype(np.float32)), pop.start[p] + draw(len(p))
    X, C, Yt, who = [], [], [], []
    for t in range(pop.start[people].min() + 1, pop.end[people].max()):
        i = np.flatnonzero((t > pop.start[p]) & (t < pop.end[p]) & np.isfinite(pop.Y[p, t, 0]))
        if not len(i):
            continue
        j = i[rng.random(len(i)) < np.minimum(1, per_person / (copies * pop.scored[p[i]]))]
        if len(j):
            x, c = st.look(j, t, Z)
            X.append(x); C.append(c); Yt.append(pop.Y[p[j], t]); who.append(p[j])
        a = i[t >= due[i]]
        if len(a):
            st.take(a, t)
            due[a] = t + draw(len(a))
    return np.concatenate(X), np.concatenate(C), np.concatenate(Yt), np.concatenate(who)


AGES, NS = [0, 3, 7, 15, 30, 60, 1e9], [0, 1, 3, 1e9]


class Brain:
    """Learned on some people: a change to add to the last reading, from readings alone or with signals, and a small table of trust."""

    def __init__(self, pop, people, Z, rng, noise_sd):
        X, C, y, who = collect(pop, people, Z, rng, noise_sd)
        w = 1 / np.bincount(who, minlength=pop.N)[who]
        w = w / w.mean()
        fit = lambda A, b: lgb.LGBMRegressor(objective="regression_l1", n_estimators=250, learning_rate=.04, num_leaves=15, min_child_samples=400, subsample=.7, subsample_freq=1,
                                             colsample_bytree=.5, reg_lambda=10, n_jobs=-1, verbose=-1, random_state=0).fit(A, b, sample_weight=w)
        self.sig = [fit(X, y[:, j] - X[:, 2 + j]) for j in (0, 1)]
        self.none = [fit(X[:, :HIST], y[:, j] - X[:, 2 + j]) for j in (0, 1)]
        self.median = np.median(y, 0)
        self.table = {}
        for a in range(6):
            for b in range(3):
                q = (X[:, 0] > AGES[a]) & (X[:, 0] <= AGES[a + 1]) & (X[:, 4] > NS[b]) & (X[:, 4] <= NS[b + 1])
                for j in (0, 1):
                    A = np.c_[np.where(np.isfinite(C[q, j]), C[q, j], self.median[j]) - self.median[j], np.ones(q.sum())]
                    G = (A * w[q, None]).T @ A + np.diag([200.] * 5 + [0])                     # light ridge, because the five parts are alike
                    self.table[a, b, j] = np.linalg.solve(G, (A * w[q, None]).T @ (y[q, j] - self.median[j])) if q.sum() > 300 else None

    def __call__(self, X, C):
        r = X[:, 2:4]
        T, a, b = np.zeros_like(r), np.digitize(X[:, 0], AGES[1:-1], right=True), np.digitize(X[:, 4], NS[1:-1], right=True)
        for (i, k, j), v in self.table.items():
            q = (a == i) & (b == k)
            if q.any():
                T[q, j] = C[q, j, 0] if v is None else self.median[j] + np.c_[np.where(np.isfinite(C[q, j]), C[q, j], self.median[j]) - self.median[j], np.ones(q.sum())] @ v
        return {"model alone": np.where(np.isfinite(C[..., 4]), C[..., 4], self.median), "reading held": C[..., 0], "mean of all readings": C[..., 1], "reading + model change": C[..., 3],
                "learned from readings only": r + np.stack([m.predict(X[:, :HIST]) for m in self.none], 1), "trust table": T, "learned from readings and signals": r + np.stack([m.predict(X) for m in self.sig], 1)}


GAPS = [2, 3, 5, 10, 15, 20, 30, 45, 60, 120, 1e9]


def score(pop, people, brain, Z, rng, noise_sd, plan=None, G=len(GAPS)):
    """Every method on the same readings. plan(i, t) -> reading due now; default: fixed gaps."""
    p, g = np.repeat(people, G), np.tile(np.arange(G), len(people))
    st, gap = State(pop, p, rng.normal(0, noise_sd, (512, len(p), 2)).astype(np.float32)), np.array(GAPS)[g] / pop.step if plan is None else None
    acc, wait, reads, cnt = {}, np.zeros(len(p), bool), np.zeros(len(p)), np.zeros(len(p))
    for t in range(pop.start[people].min() + 1, pop.end[people].max()):
        i = np.flatnonzero((t > pop.start[p]) & (t < pop.end[p]) & np.isfinite(pop.Y[p, t, 0]))
        if plan is not None:
            wait |= plan(t) & (t > pop.start[p]) & (t < pop.end[p])
        if not len(i):
            continue
        X, C = st.look(i, t, Z)
        cnt[i] += 1
        for m, e in brain(X, C).items():
            e = np.abs(e - pop.Y[p[i], t])
            a = acc.setdefault(m, np.zeros((len(p), 3)))
            a[i, 0] += e[:, 0]; a[i, 1] += e[:, 1]; a[i, 2] += e[:, 0] > 15
        if plan is None:
            wait[i] = t - st.k[i] >= gap[i]
        j = i[wait[i]]
        if len(j):
            st.take(j, t)
            wait[j], reads[j] = False, reads[j] + 1
    return pd.concat([pd.DataFrame({"person": p, "g": g, "method": m, "sbp": a[:, 0] / cnt, "dbp": a[:, 1] / cnt, "over15": a[:, 2] / cnt, "per_h": reads / pop.hours[p]}) for m, a in acc.items()])


def folds(pop, rng, noise_sd, shapes=False):
    f, out, sh, tab = rng.permutation(np.arange(len(pop.keep)) % 5), [], [], []
    for q in range(5):
        tr, te = pop.keep[f != q], pop.keep[f == q]
        mu, W = pop.reduce(tr)
        Z = (pop.Z0 - mu) @ W
        b = Brain(pop, tr, Z, rng, noise_sd)
        out.append(score(pop, te, b, Z, rng, noise_sd))
        tab.append(b.table)
        if shapes:                                                                      # the same number of readings, but earlier or later in the recording
            for rate in (1, 2, 4):
                pw = np.array([.7, 1., 1.5, 2.])
                p, g = np.repeat(te, 4), np.tile(np.arange(4), len(te))
                n, ln = np.maximum(1, np.round(pop.hours[p] * rate)), (pop.end - pop.start)[p]
                num = lambda t: np.floor((n + 1) * np.clip((t - pop.start[p]) / ln, 0, 1) ** (1 / pw[g]))
                S = score(pop, te, b, Z, rng, noise_sd, plan=lambda t: num(t) > num(t - 1), G=4)
                sh.append(S[S.method.isin(["learned from readings and signals", "learned from readings only"])].assign(rate=rate, power=pw[S[S.method.isin(["learned from readings and signals", "learned from readings only"])].g.values]))
    return pd.concat(out), pd.concat(sh) if shapes else None, tab


ORDER = ["model alone", "reading held", "mean of all readings", "reading + model change", "learned from readings only", "trust table", "learned from readings and signals"]
BEST = ORDER[-1]


def show(A, label, rng):
    people = np.sort(A.person.unique())
    boot = rng.integers(0, len(people), (3000, len(people)))
    ci = lambda v: np.percentile(np.asarray(v)[boot].mean(1), [2.5, 97.5])
    W = {(m, g): q.set_index("person").loc[people] for (m, g), q in A.groupby(["method", "g"])}
    names = [f"{int(q)} min" if q < 1e9 else "only the first" for q in GAPS]
    print(f"\n===== {label}: {len(people)} people =====\nSBP / DBP error (mmHg) and share of time with an SBP error above 15 mmHg, by time between readings")
    print("| method | " + " | ".join(names) + " |\n|" + "---|" * (len(GAPS) + 1))
    for m in ORDER:
        print(f"| {m} | " + " | ".join(f"{W[m, g].sbp.mean():.1f} / {W[m, g].dbp.mean():.1f}, {W[m, g].over15.mean():.0%}" for g in range(len(GAPS))) + " |")
    print(f"\n'{BEST}' minus another method at the same readings: SBP error (95% interval); people more than 2 mmHg worse / better (SBP)")
    print("| compared with | " + " | ".join(names[g] for g in (4, 6, 8, 10)) + " |\n|---|---|---|---|---|")
    for m in ORDER[:-1]:
        c = []
        for g in (4, 6, 8, 10):
            d = (W[BEST, g].sbp - W[m, g].sbp).values
            lo, hi = ci(d)
            c.append(f"{d.mean():+.2f} ({lo:+.2f} to {hi:+.2f}); {(d > 2).mean():.0%} / {(d < -2).mean():.0%}")
        print(f"| {m} | " + " | ".join(c) + " |")
    x = np.log(np.array(GAPS[:-1]))
    curve = {m: np.stack([W[m, g].sbp.values for g in range(len(GAPS) - 1)]) for m in ORDER}
    print(f"\nHow often would another method need a reading to be as good as '{BEST}'?")
    for g in (6, 8, 9):
        for m in ("reading held", "learned from readings only"):
            v = []
            for b in np.r_[[np.arange(len(people))], boot[:1000]]:
                ref, y = curve[BEST][g][b].mean(), np.maximum.accumulate(curve[m][:, b].mean(1))
                v.append(np.exp(np.interp(ref, y, x)) if ref >= y[0] else GAPS[0])
            lo, hi = np.percentile(v[1:], [2.5, 97.5])
            print(f"  signals with a reading every {names[g]} = '{m}' with one every {v[0]:.1f} min ({lo:.1f} to {hi:.1f}){' or less' if v[0] <= GAPS[0] else ''}")


def trust(tab):
    """How much of a change in the last reading is passed on to the estimate (SBP)."""
    print("\nHow far the last reading is trusted: change of the estimate when the last reading is 1 mmHg higher")
    print("| readings so far | " + " | ".join(("up to 3 min", "3-7", "7-15", "15-30", "30-60", "over 60")) + " |\n|---|---|---|---|---|---|---|")
    for b, (n, name) in enumerate(((1, "1"), (2.5, "2 to 3"), (8, "4 or more"))):
        c = []
        for a in range(6):
            v = [q[a, b, 0] for q in tab if q[a, b, 0] is not None]
            c.append(f"{np.mean([u[0] + u[3] + (u[1] + u[2]) / n for u in v]):.2f}" if v else "-")
        print(f"| {name} | " + " | ".join(c) + " |")


def icu_steps():
    """The 192 MIMIC development patients, read by the surgery models with the code of pilot step A."""
    src = Path(os.environ["EXP2_CODE"]).read_text() if "EXP2_CODE" in os.environ else CODE
    ns = {}
    exec(src, ns)
    split = json.loads(Path(glob.glob("/kaggle/input/**/ratta_work/splits/split_27b33bc9.json", recursive=True)[0]).read_text())["patients"]
    models = [ns["load"](s) for s in (0, 1, 2)]
    with np.load(glob.glob("/kaggle/input/**/ratta_work/train/mimic.npz", recursive=True)[0]) as f:
        sub, seg, y, x = f["subject"].astype(str), f["segment"], f["pulsedb"], f["x"]
    who = [s for s in np.unique(sub) if split.get(f"mimic:{s}") == "dev"]
    out = {k: [] for k in ("Y", "P", "S", "Z", "length")}
    for s in who:
        i = np.flatnonzero(sub == s)
        i = i[np.argsort(seg[i], kind="stable")]
        w = x[i].astype(np.float32)
        P, Z = ns["read"](models, w)
        q, C = ns["simple_signals"](w)
        out["Y"].append(y[i].astype(np.float32)); out["P"].append(P); out["Z"].append(Z.astype(np.float16)); out["length"].append(len(i))
        out["S"].append(np.c_[q, np.full((len(i), 2), np.nan), np.full((len(i), 2), 6.)].astype(np.float32))      # no pulse delay: ECG and PPG are not aligned in MIMIC
    return {k: np.array(v) if k == "length" else np.concatenate(v) for k, v in out.items()}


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
def simple_signals(x):
    n, p = 2500, x[:, 1] - x[:, 1].mean(1, keepdims=True)
    S = np.fft.rfft(p, n, axis=1)
    ac = np.fft.irfft(np.abs(S) ** 2, n, axis=1)[:, :260]
    ac = ac / (ac[:, :1] + 1e-9) * (1250 / (1250 - np.arange(260)))
    k, r = 38 + ac[:, 38:250].argmax(1), np.arange(len(x))
    half = np.maximum(k // 2, 38)
    k = np.where((k // 2 >= 38) & (ac[r, half] > .9 * ac[r, k]), half, k)
    f0, A = n / k, np.abs(S)
    amp = lambda q: np.max([A[r, np.clip(np.round(q * f0).astype(int) + j, 0, A.shape[1] - 1)] for j in (-2, -1, 0, 1, 2)], 0)
    a1 = amp(1) + 1e-9
    return np.stack([60 * FS / k, ac[r, k], (p ** 3).mean(1), (p ** 4).mean(1), amp(2) / a1, amp(3) / a1], 1), None
'''


def earlier():
    """The part of pilot step B's report that was lost in its log: exact readings."""
    f = glob.glob("/kaggle/input/**/exp2_policies/policies_exact_reading.csv", recursive=True)
    if not f:
        return
    A, rng = pd.read_csv(f[0]), np.random.default_rng(1)
    people = np.sort(A.person.unique())
    boot = rng.integers(0, len(people), (4000, len(people)))
    M = A.groupby(["rule", "g"])[["per_h", "sbp", "dbp", "over15"]].mean().reset_index()
    gaps = [3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 75, 90, 120]
    B = {q: float(M[(M.rule == "fixed times") & (M.g == gaps.index(q))].per_h.iloc[0]) for q in (60, 30, 15, 10, 5)}
    print(f"\n===== Pilot step B, exact readings, {len(people)} people: same number of readings for every person, rule minus evenly spread, SBP error (95% interval); worse / better by more than 2 mmHg =====")
    print("| rule | " + " | ".join(f"like every {q} min" for q in B) + " |\n|" + "---|" * 6)
    for r in A[A.fixed_sbp.notna()].rule.unique():
        m, c = M[M.rule == r], []
        for b in B.values():
            q = A[(A.rule == r) & (A.g == int(m.iloc[(np.log(m.per_h) - np.log(b)).abs().argmin()].g))].set_index("person").loc[people]
            d = (q.sbp - q.fixed_sbp).values
            lo, hi = np.percentile(d[boot].mean(1), [2.5, 97.5])
            c.append(f"{d.mean():+.2f} ({lo:+.2f} to {hi:+.2f}); {(d > 2).mean():.0%} / {(d < -2).mean():.0%} [{q.per_h.mean():.1f}/h]")
        print(f"| {r} | " + " | ".join(c) + " |")
    ref = M[M.rule == "fixed times"].sort_values("per_h")
    print("\nSame average number of readings per hour, SBP error (difference to fixed times)\n| rule | " + " | ".join(f"like every {q} min" for q in B) + " |\n|" + "---|" * 6)
    for r in M.rule.unique():
        m = M[M.rule == r].sort_values("per_h")
        at = lambda d, b: float(np.interp(np.log(b), np.log(d.per_h), d.sbp)) if d.per_h.min() <= b <= d.per_h.max() else np.nan
        print(f"| {r} | " + " | ".join(f"{at(m, b):.2f} ({at(m, b) - at(ref, b):+.2f})" for b in B.values()) + " |")


if __name__ == "__main__":
    earlier()
    S = Pop(np.load(os.environ.get("EXP2_IN") or glob.glob("/kaggle/input/**/exp2_pilot/minutes.npz", recursive=True)[0]), 1., 45)
    I = Pop(dict(np.load(os.environ["EXP2_ICU"])) if "EXP2_ICU" in os.environ else icu_steps(), 100 / 60, 100)
    print(f"\nsurgery: {len(S.keep)} people, median {np.median(S.hours[S.keep]):.1f} h; ICU: {len(I.keep)} people, about {np.median(I.hours[I.keep]):.1f} h ({time.time() - T0:.0f} s)", flush=True)
    for sd, note in ((0., "exact readings"), (8., "readings with a random error, SD 8 mmHg")):
        rng = np.random.default_rng(20261229)
        A, sh, tab = folds(S, rng, sd, shapes=True)
        show(A, f"SURGERY, {note}", rng)
        trust(tab)
        A.to_csv(OUT / f"surgery_sd{sd:.0f}.csv", index=False)
        print("\nSame number of readings, placed earlier (power above 1) or later (below 1) instead of evenly (1): SBP error")
        print(sh.groupby(["method", "rate", "power"]).sbp.mean().unstack().round(2).to_string())
        B, _, tab = folds(I, rng, sd)
        show(B, f"ICU, trained on other ICU patients, {note}", rng)
        trust(tab)
        mu, W = S.reduce(S.keep)
        b = Brain(S, S.keep, (S.Z0 - mu) @ W, rng, sd)
        show(score(I, I.keep, b, (I.Z0 - mu) @ W, rng, sd), f"ICU, everything learned on surgery patients, {note}", rng)
        print(f"({time.time() - T0:.0f} s)", flush=True)
    print("DONE")
