"""Experiment 2, pilot step B (development only): can asking for a cuff reading at the right moment beat fixed times?

People: the 280 surgery patients already used in experiment 1. Nobody new. The "cuff reading" is the arterial line's value of that minute.
Every minute the device shows an estimate, made only from readings taken in EARLIER minutes; every minute with a reference BP is scored.
Then a rule decides whether to ask now. All rules are compared at the same number of readings. Five-fold cross-fitting by person.
Worth confirming if (fixed before any result was seen): a usable rule beats evenly spread readings at the same number per person by at least
0.5 mmHg SBP, 95% interval below 0, at about one reading every 15 or 30 minutes."""
import glob
import os
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

T0 = time.time()
OUT = Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_policies"))
OUT.mkdir(parents=True, exist_ok=True)
D = np.load(os.environ.get("EXP2_IN") or glob.glob("/kaggle/input/**/exp2_pilot/minutes.npz", recursive=True)[0])
L, names = D["length"], list(D["names"])
off, N, T = np.r_[0, np.cumsum(L)], len(L), int(L.max())


def pad(a):
    b = np.full((N, T) + a.shape[1:], np.nan, np.float32)
    for i in range(N):
        b[i, :L[i]] = a[off[i]:off[i + 1]]
    return b


def trail(a, w):
    """Mean of the last w minutes that have a value (the present one included)."""
    v, s = np.isfinite(a), np.where(np.isfinite(a), a, 0).astype(np.float64)
    c, n = np.cumsum(s, 1), np.cumsum(v, 1)
    c[:, w:], n[:, w:] = c[:, w:] - c[:, :-w].copy(), n[:, w:] - n[:, :-w].copy()
    return np.where(n > 0, c / np.maximum(n, 1), np.nan).astype(np.float32)


Y, P3 = pad(D["Y"]), pad(D["P"])
R1, SPREAD = P3.mean(2), P3[..., 0].std(2)
R, SIG = trail(R1, 3), trail(pad(D["S"]), 3)
Z0 = trail(pad(D["Z"][:, 0].astype(np.float32)), 3)
R5 = np.concatenate([np.full((N, 5, 2), np.nan, np.float32), R[:, :-5]], 1)
m1, m2 = trail(R1[..., :1], 10)[..., 0], trail(R1[..., :1] ** 2, 10)[..., 0]
SD10 = np.sqrt(np.maximum(m2 - m1 ** 2, 0))
good = np.isfinite(Y[..., 0]) & np.isfinite(R[..., 0])
start = np.array([np.argmax(g) if g.any() else T for g in good])
end = np.array([L[i] - np.argmax(np.isfinite(Y[i, :L[i], 0])[::-1]) if np.isfinite(Y[i, :, 0]).any() else 0 for i in range(N)])
scored = np.array([np.isfinite(Y[i, start[i] + 1:end[i], 0]).sum() if start[i] < T else 0 for i in range(N)])
keep = np.flatnonzero(scored >= 45)
hours = (end - start) / 60
print(f"{len(keep)} of {N} people with at least 45 scored minutes after the first reading; median {np.median(hours[keep]):.1f} h; "
      f"within-person SD of SBP {np.median([np.nanstd(Y[i, start[i]:end[i], 0]) for i in keep]):.1f} mmHg (median)", flush=True)

HIST = ["age", "since_start", "read_s", "read_d", "n", "mean_minus_last", "sd_read", "rough", "last_change"]
SIGN = ["dR_s", "dR_d", "R_minus_read_s", "R_minus_read_d", "offset_s", "spread", "trend5", "sd10", "dist"] + [f"d_{k}" for k in names[:8]] + [f"now_{k}" for k in names] + [f"dz{j}" for j in range(10)]
C_AGE, C_DR, C_DIST, C_HR, C_DELAY = 0, len(HIST), len(HIST) + 8, len(HIST) + 9 + names.index("pulse_rate"), len(HIST) + 9 + names.index("delay_ms")


class State:
    """What the device knows: the last reading, when it was taken, and the history of readings."""

    def __init__(self, p, noise):
        self.p, self.noise = p, noise
        self.k = start[p].copy()
        self.r = Y[p, self.k] + noise[0]
        self.n, self.s, self.s2 = np.ones(len(p)), self.r[:, 0].astype(float).copy(), self.r[:, 0].astype(float) ** 2
        self.rough, self.w, self.last = np.zeros(len(p)), np.zeros(len(p)), np.full(len(p), np.nan)

    def sub(self, j):
        """A separate copy of some rows, to try out a reading without giving it to the device."""
        o = object.__new__(State)
        for q in ("p", "k", "r", "n", "s", "s2", "rough", "w", "last"):
            setattr(o, q, getattr(self, q)[j].copy())
        o.noise = self.noise[:, j]
        return o

    def take(self, i, t):
        new = Y[self.p[i], t] + self.noise[self.n[i].astype(int) % len(self.noise), i]
        ch, gap = new[:, 0] - self.r[i, 0], np.maximum(t - self.k[i], 1)
        self.rough[i], self.w[i], self.last[i] = .6 * self.rough[i] + np.abs(ch) / np.sqrt(gap), .6 * self.w[i] + 1, ch
        self.r[i], self.k[i] = new, t
        self.n[i] += 1
        self.s[i] += new[:, 0]
        self.s2[i] += new[:, 0] ** 2

    def features(self, i, t, Z):
        p, k, r, n = self.p[i], self.k[i], self.r[i], self.n[i]
        m = self.s[i] / n
        with np.errstate(invalid="ignore", divide="ignore"):
            sd = np.where(n > 1, np.sqrt(np.maximum(self.s2[i] / n - m ** 2, 0)), np.nan)
            ro = np.where(self.w[i] > 0, self.rough[i] / self.w[i], np.nan)
        dR, dS, dz = R[p, t] - R[p, k], SIG[p, t] - SIG[p, k], Z[p, t] - Z[p, k]
        a = np.stack([t - k, t - start[p], r[:, 0], r[:, 1], n, m - r[:, 0], sd, ro, self.last[i]], 1)
        b = np.stack([dR[:, 0], dR[:, 1], R[p, t, 0] - r[:, 0], R[p, t, 1] - r[:, 1], R[p, k, 0] - r[:, 0], SPREAD[p, t], R[p, t, 0] - R5[p, t, 0], SD10[p, t], np.sqrt((dz ** 2).sum(1))], 1)
        return np.concatenate([a, b, dS[:, :8], SIG[p, t], dz], 1).astype(np.float32)


def collect(people, Z, rng, noise_sd, per_person=1500, copies=6):
    """Training rows from random schedules: gaps between readings from 3 to 120 minutes."""
    p = np.repeat(people, copies)
    st, due = State(p, rng.normal(0, noise_sd, (64, len(p), 2)).astype(np.float32)), start[np.repeat(people, copies)] + np.exp(rng.uniform(np.log(3), np.log(120), len(p)))
    X, dy, who, snap, when = [], [], [], [], []
    for t in range(start[people].min() + 1, end[people].max()):
        i = np.flatnonzero((t > start[p]) & (t < end[p]) & np.isfinite(Y[p, t, 0]))
        if not len(i):
            continue
        j = i[rng.random(len(i)) < np.minimum(1, per_person / (copies * scored[p[i]]))]
        if len(j):
            X.append(st.features(j, t, Z)); dy.append(Y[p[j], t] - st.r[j]); who.append(p[j]); snap.append(st.sub(j)); when.append(np.full(len(j), t))
        a = i[t >= due[i]]
        if len(a):
            st.take(a, t)
            due[a] = t + np.exp(rng.uniform(np.log(3), np.log(120), len(a)))
    S = snap[0]
    for q in ("p", "k", "r", "n", "s", "s2", "rough", "w", "last"):
        setattr(S, q, np.concatenate([getattr(o, q) for o in snap]))
    S.noise = np.concatenate([o.noise for o in snap], 1)
    return np.concatenate(X), np.concatenate(dy), np.concatenate(who), S, np.concatenate(when)


def benefit(st, t, est, c, Z, H=30, step=3):
    """What a reading at minute t would really bring: mean SBP error over the next H minutes without it minus with it."""
    a, b, every = st, st.sub(slice(None)), np.arange(len(st.p))
    b.take(every, t)
    tot, cnt = np.zeros(len(every)), np.zeros(len(every))
    for h in range(step, H + 1, step):
        s = np.minimum(t + h, T - 1)
        y = Y[st.p, s, 0]
        ok = np.isfinite(y) & (t + h < end[st.p])
        if not ok.any():
            continue
        j = every[ok]
        e = [np.abs(o.r[j, 0] + est.predict(o.features(j, s[j], Z)[:, c]) - y[j]) for o in (a, b)]
        tot[j] += e[0] - e[1]
        cnt[j] += 1
    return np.where(cnt >= 4, tot / np.maximum(cnt, 1), np.nan)


def fit(X, y, who, objective):
    w = 1 / np.bincount(who, minlength=N)[who]
    return lgb.LGBMRegressor(objective=objective, n_estimators=250, learning_rate=.04, num_leaves=15, min_child_samples=400, subsample=.7, subsample_freq=1, colsample_bytree=.5,
                             reg_lambda=10, n_jobs=-1, verbose=-1, random_state=0).fit(X, y, sample_weight=w / w.mean())


class Brain:
    """Trained on one part of the people, for a device with signals (sig) and one without (none):
    change since the last reading (SBP, DBP), expected size of the remaining error, expected benefit of a reading now."""

    def __init__(self, people, Z, rng, noise_sd):
        X, dy, who, S, when = collect(people, Z, rng, noise_sd)
        self.rows, half, h = len(X), rng.permutation(people)[: len(people) // 2], len(HIST)
        self.m, A = {}, np.isin(who, half)
        for tag, c in (("sig", slice(None)), ("none", slice(0, h))):
            res, ben = np.zeros(len(X)), np.zeros(len(X))
            for a, b in ((A, ~A), (~A, A)):                                          # errors and benefits come from people the estimate was not trained on
                q = fit(X[a][:, c], dy[a, 0], who[a], "regression_l1")
                res[b] = np.abs(q.predict(X[b][:, c]) - dy[b, 0])
                ben[b] = benefit(S.sub(b), when[b], q, c, Z)
            v = np.isfinite(ben)
            self.m[tag] = {"s": fit(X[:, c], dy[:, 0], who, "regression_l1"), "d": fit(X[:, c], dy[:, 1], who, "regression_l1"), "err": fit(X[:, c], res, who, "regression"), "ben": fit(X[v][:, c], ben[v], who[v], "regression")}
            self.m[tag + "_cols"] = c

    def __call__(self, X, tag, need=()):
        if tag == "hold":
            return np.zeros((len(X), 2)), {}
        c, m = self.m[tag + "_cols"], self.m[tag]
        return np.stack([m["s"].predict(X[:, c]), m["d"].predict(X[:, c])], 1), {k: m[k].predict(X[:, c]) for k in need}


def simulate(people, G, rule, tag, brain, Z, rng, noise_sd=0., plan=None, max_gap=120, min_gap=2, need=(), keep_rows=False):
    """rule(X, q, e, g, age) -> ask now? q: predictions and running sums. One row per person and setting g."""
    p, g = np.repeat(people, G), np.tile(np.arange(G), len(people))
    st = State(p, rng.normal(0, noise_sd, (512, len(p), 2)).astype(np.float32))
    acc, wait, rows, cum, cume = np.zeros((len(p), 7)), np.zeros(len(p), bool), [], np.zeros(len(p)), np.zeros(len(p))
    for t in range(start[people].min() + 1, end[people].max()):
        i = np.flatnonzero((t > start[p]) & (t < end[p]))
        if not len(i):
            continue
        X = st.features(i, t, Z)
        d, q = brain(X, tag, [k for k in need if k != "true"])
        e, ok = st.r[i] + d - Y[p[i], t], np.isfinite(Y[p[i], t, 0])
        a, b, low = np.abs(e[ok]), i[ok], Y[p[i[ok]], t, 0] < 90
        acc[b, 0] += 1; acc[b, 1] += a[:, 0]; acc[b, 2] += a[:, 1]; acc[b, 3] += a[:, 0] > 15; acc[b, 5] += low; acc[b, 6] += low & (e[ok][:, 0] > 10)
        if keep_rows:
            rows.append(np.stack([p[b], t - st.k[b], a[:, 0], *(q[k][ok] for k in ("err", "ben")), np.abs(X[ok, C_DR]), X[ok, C_DIST], benefit(st.sub(b), np.full(len(b), t), brain.m[tag]["s"], brain.m[tag + "_cols"], Z)], 1))
        age = t - st.k[i]
        if plan is None:
            true = np.nan_to_num(np.abs(e[:, 0]))
            cum[i] += q.get("err", 0)
            cume[i] += true
            q["err_balanced"], q["true_balanced"] = q.get("err", 0) * age - cum[i], true * age - cume[i]
            if "true" in need:
                q["true"] = np.full(len(i), -np.inf)
                q["true"][ok] = np.nan_to_num(benefit(st.sub(b), np.full(len(b), t), brain.m[tag]["s"], brain.m[tag + "_cols"], Z), nan=-np.inf)
            wait[i] |= ((rule(X, q, true, g[i], age) & (age >= min_gap)) | (age >= max_gap))
        else:
            wait[i] |= plan(i, t)
        j = i[wait[i] & ok]
        if len(j):
            st.take(j, t)
            wait[j], cum[j], cume[j], acc[j, 4] = False, 0, 0, acc[j, 4] + 1
    F = pd.DataFrame({"person": p, "g": g, "readings": acc[:, 4], "per_h": acc[:, 4] / hours[p], "sbp": acc[:, 1] / acc[:, 0], "dbp": acc[:, 2] / acc[:, 0], "over15": acc[:, 3] / acc[:, 0], "low_min": acc[:, 5], "low_missed": acc[:, 6]})
    return (F, np.concatenate(rows)) if keep_rows else F


GAPS = np.array([3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 75, 90, 120])
TAU = {"model change": np.array([1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30]), "pulse rate change": np.array([1, 1.5, 2, 3, 4, 5, 7, 9, 12, 16, 22, 32]),
       "delay change": np.array([2, 3, 4, 6, 8, 11, 15, 20, 28, 40, 60, 90]), "knows the true error": np.array([4, 5, 6, 8, 10, 12, 15, 18, 22, 27, 35, 50]),
       "expected error, balanced": np.geomspace(1.5, 400, 12), "expected error, balanced, no signals": np.geomspace(1.5, 400, 12), "knows the true error, balanced": np.geomspace(4, 900, 12),
       "knows the true benefit": np.array([.5, 1, 1.5, 2, 3, 4, 5, 6.5, 8, 10, 13, 17])}


def rules(Q, rng):
    """name -> (device, predictions needed, rule). Q: thresholds taken from training-free quantiles of the held-out fold's predictions, no BP used."""
    lim = {**TAU, **Q}
    c = lambda col, k: (lambda X, q, e, g, age: np.nan_to_num(np.abs(X[:, col])) > lim[k][g])
    v = lambda key, k: (lambda X, q, e, g, age: q[key] > lim[k][g])
    return {"model change": ("sig", (), c(C_DR, "model change")), "pulse rate change": ("sig", (), c(C_HR, "pulse rate change")), "delay change": ("sig", (), c(C_DELAY, "delay change")),
            "feature distance": ("sig", (), c(C_DIST, "feature distance")), "random times": ("sig", (), lambda X, q, e, g, age: rng.random(len(X)) < 1 / GAPS[g]),
            "expected error": ("sig", ("err",), v("err", "expected error")), "expected error, balanced": ("sig", ("err",), v("err_balanced", "expected error, balanced")),
            "benefit of a reading": ("sig", ("ben",), v("ben", "benefit of a reading")),
            "expected error, balanced, no signals": ("none", ("err",), v("err_balanced", "expected error, balanced, no signals")), "benefit of a reading, no signals": ("none", ("ben",), v("ben", "benefit of a reading, no signals")),
            "knows the true error": ("sig", (), lambda X, q, e, g, age: e > lim["knows the true error"][g]), "knows the true error, balanced": ("sig", (), v("true_balanced", "knows the true error, balanced")),
            "knows the true benefit": ("sig", ("true",), v("true", "knows the true benefit"))}


def main(noise_sd, label):
    rng = np.random.default_rng(20261228)
    fold = rng.permutation(np.arange(len(keep)) % 5)
    out, rows, gain = [], [], []
    for f in range(5):
        tr, te = keep[fold != f], keep[fold == f]
        z = np.concatenate([Z0[i, start[i]:end[i]] for i in tr])
        z = z[np.isfinite(z).all(1)]
        mu = z.mean(0)
        lam, V = np.linalg.eigh(np.cov((z - mu).T))
        W = V[:, ::-1][:, :10] / np.sqrt(lam[::-1][:10])
        Z = (Z0 - mu) @ W
        b = Brain(tr, Z, rng, noise_sd)
        for tag, name in (("hold", "fixed times, reading held"), ("none", "fixed times, estimate without signals"), ("sig", "fixed times")):
            F = simulate(te, len(GAPS), lambda X, q, e, g, age: age >= GAPS[g], tag, b, Z, rng, noise_sd)
            out.append(F.assign(rule=name))
        every30 = lambda X, q, e, g, age: age >= 30
        _, q = simulate(te, 1, every30, "sig", b, Z, rng, noise_sd, need=("err", "ben"), keep_rows=True)
        _, q0 = simulate(te, 1, every30, "none", b, Z, rng, noise_sd, need=("err", "ben"), keep_rows=True)
        rows.append(np.c_[q, q0[:, 2:5], q0[:, 7]])
        gain.append([b.m["sig"][k].booster_.feature_importance("gain") / b.m["sig"][k].booster_.feature_importance("gain").sum() for k in ("s", "err", "ben")])
        qs = np.sort(1 - np.geomspace(.004, .45, 12))                                 # thresholds spread over the rates of interest
        Q = {"feature distance": np.nanquantile(q[:, 6], qs), "expected error": np.quantile(q[:, 3], qs), "benefit of a reading": np.quantile(q[:, 4], qs), "benefit of a reading, no signals": np.quantile(q0[:, 4], qs)}
        for name, (tag, need, rule) in rules(Q, rng).items():
            if noise_sd and name in ("pulse rate change", "delay change", "expected error", "knows the true error"):
                continue
            G = len(GAPS) if name == "random times" else 12
            F = simulate(te, G, rule, tag, b, Z, rng, noise_sd, need=need)
            pl, st_, ln = F.readings.values, start[F.person.values], (end - start)[F.person.values]
            due = lambda i, t: np.floor((t - st_[i]) * (pl[i] + 1) / ln[i]) > np.floor((t - 1 - st_[i]) * (pl[i] + 1) / ln[i])
            E = simulate(te, G, None, tag, b, Z, rng, noise_sd, plan=lambda i, t: due(i, t) & (t > st_[i]))
            out.append(F.assign(rule=name, fixed_sbp=E.sbp, fixed_dbp=E.dbp, fixed_over15=E.over15, fixed_readings=E.readings))
        print(f"{label}: fold {f + 1} of 5, {b.rows} training rows ({time.time() - T0:.0f} s)", flush=True)
    return pd.concat(out, ignore_index=True), np.concatenate(rows), np.mean(gain, 0)


def auc(s, y):
    r = pd.Series(s).rank().values
    n1 = y.sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (~y).sum())


def report(A, rows, gain, label):
    rng = np.random.default_rng(1)
    people = np.sort(A.person.unique())
    boot = rng.integers(0, len(people), (4000, len(people)))
    ci = lambda v: np.percentile(np.asarray(v)[boot].mean(1), [2.5, 97.5])
    M = A.groupby(["rule", "g"])[["per_h", "sbp", "dbp", "over15"]].mean().reset_index()
    print(f"\n===== {label}: {len(people)} people =====\nFixed times: SBP / DBP error and share of minutes with an SBP error above 15 mmHg")
    print("| a reading every | reading held | estimate without signals | estimate with signals |\n|---|---|---|---|")
    for gi, q in enumerate(GAPS):
        if q in (5, 10, 15, 20, 30, 60, 120):
            c = [M[(M.rule == r) & (M.g == gi)].iloc[0] for r in ("fixed times, reading held", "fixed times, estimate without signals", "fixed times")]
            print(f"| {q} min | " + " | ".join(f"{v.sbp:.2f} / {v.dbp:.2f}, {v.over15:.1%}" for v in c) + " |")
    ref = M[M.rule == "fixed times"].sort_values("per_h")
    budgets = {q: float(M[(M.rule == "fixed times") & (M.g == list(GAPS).index(q))].per_h.iloc[0]) for q in (60, 30, 15, 10, 5)}
    print("\nSame AVERAGE number of readings per hour (rules may give more to some people): SBP error, difference to fixed times")
    print("| rule | " + " | ".join(f"like every {q} min ({b:.1f}/h)" for q, b in budgets.items()) + " |\n|" + "---|" * (len(budgets) + 1))
    at = lambda m, b, c: float(np.interp(np.log(b), np.log(m.per_h), m[c])) if m.per_h.min() <= b <= m.per_h.max() else np.nan
    for r in M.rule.unique():
        m = M[M.rule == r].sort_values("per_h")
        print(f"| {r} | " + " | ".join(f"{at(m, b, 'sbp'):.2f} ({at(m, b, 'sbp') - at(ref, b, 'sbp'):+.2f}); >15: {at(m, b, 'over15'):.1%}" for b in budgets.values()) + " |")
    print("\nSame number of readings FOR EVERY PERSON, evenly spread instead (timing alone): SBP error of the rule minus fixed times, 95% interval, worse / better by more than 2 mmHg")
    print("| rule | " + " | ".join(f"about {b:.1f}/h" for b in budgets.values()) + " |\n|" + "---|" * (len(budgets) + 1))
    for r in A[A.fixed_sbp.notna()].rule.unique():
        m, c = M[M.rule == r], []
        for b in budgets.values():
            gi = int(m.iloc[(np.log(m.per_h) - np.log(b)).abs().argmin()].g)
            q = A[(A.rule == r) & (A.g == gi)].set_index("person").loc[people]
            d = (q.sbp - q.fixed_sbp).values
            lo, hi = ci(d)
            o = (q.over15 - q.fixed_over15).values
            c.append(f"{d.mean():+.2f} ({lo:+.2f} to {hi:+.2f}); {(d > 2).mean():.0%} / {(d < -2).mean():.0%}; >15: {o.mean():+.1%} [{q.per_h.mean():.1f}/h]")
        print(f"| {r} | " + " | ".join(c) + " |")
    y, y0 = rows[:, 2] > 15, rows[:, 8] > 15
    rk = lambda a, b: float(pd.Series(a).corr(pd.Series(b), method="spearman"))
    print(f"\nCan the device tell when it is wrong? Readings every 30 min, held-out people, {len(rows)} minutes, {y.mean():.1%} with an SBP error above 15 mmHg. AUROC: "
          f"expected error {auc(rows[:, 3], y):.3f}; time since the reading {auc(rows[:, 1], y):.3f}; size of the model's change {auc(np.nan_to_num(rows[:, 5]), y):.3f}; feature distance {auc(np.nan_to_num(rows[:, 6]), y):.3f}; "
          f"without signals ({y0.mean():.1%} above 15): expected error {auc(rows[:, 9], y0):.3f}")
    w, w0 = np.isfinite(rows[:, 7]), np.isfinite(rows[:, 11])
    print(f"Can it tell when a reading would help over the next 30 minutes? True benefit now: mean {np.nanmean(rows[:, 7]):.2f} mmHg, negative (a reading would hurt) in {np.mean(rows[w, 7] < 0):.0%} of minutes. Rank correlation with the true benefit: "
          f"predicted benefit {rk(rows[w, 4], rows[w, 7]):.3f}; expected error {rk(rows[w, 3], rows[w, 7]):.3f}; time since the reading {rk(rows[w, 1], rows[w, 7]):.3f}; size of the model's change {rk(rows[w, 5], rows[w, 7]):.3f}; "
          f"the true error itself {rk(rows[w, 2], rows[w, 7]):.3f}; without signals, predicted benefit {rk(rows[w0, 10], rows[w0, 11]):.3f}")
    for k, v in zip(("change since the reading", "expected error", "benefit"), gain):
        print(f"  {k} uses most:", {a: round(float(b), 3) for a, b in sorted(zip(HIST + SIGN, v), key=lambda q: -q[1])[:10]})
    A.to_csv(OUT / f"policies_{label.split(',')[0].replace(' ', '_')}.csv", index=False)


if __name__ == "__main__":
    for sd, label in ((0., "exact reading"), (8., "reading with a random error, SD 8 mmHg")):
        report(*main(sd, label), label)
    print("\nDONE", f"{time.time() - T0:.0f} s")
