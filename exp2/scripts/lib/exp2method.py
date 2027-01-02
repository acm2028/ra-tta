"""Experiment 2: the method of the plan (version 3) in one file, for every script from number 30 on. Built on exp2lib.py, which stays as it is.

1 schedule (plan, section 6) | 2 start level | 3 new last layer (section 8) | 4 experts (section 4) | 5 range (section 7) | 6 simple rules (section 9) | 7 statistics (section 11)
8 the development people who wore the sensor

A person is a dict of arrays in time order: t (minutes), clock (hour of the day), home (True in daily life, False at the study visit), y (readings, 2: SBP and DBP) and
answers (one row, NaN where a question was not answered). Signals are arrays of the same length, NaN where the pulse could not be read."""
import hashlib

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import eye as speye
from scipy.sparse import hstack

import exp2lib as X

torch, D64 = X.torch, X.D64

# ------------------------------------------------------------------ 1. which readings teach and which judge
FIRST = ["Sitting arm lap", "Sitting arm up", "Sitting arm down"]    # the first own reading in Aurora-BP; the second and third name only if the one before is missing
PLACES = {"Boston": (60, None), "Seoul": (15, None), "Aurora-BP": (240, (8., 22.)), "CRHE": (240, (8., 22.))}      # minutes between teaching readings, hours of the day


def valid(y):
    s, d = np.asarray(y, float)[:, 0], np.asarray(y, float)[:, 1]
    return (s >= 60) & (s <= 220) & (d >= 30) & (d <= 130) & (s - d >= 10)


def schedule(place, t, clock=None, home=None, first=None):
    """Two masks: the readings that teach and the readings that judge. The only place in the code where this is decided, for the model and for every rival.

    Regular (first=None): the first valid reading teaches, then always the next one at least the gap after the last TEACHING one. first=k: only the first k teach, and the sixth
    and later ones judge. A teaching reading judges first. A reading that does not teach is withheld for good. Aurora-BP: only daily life judges."""
    t = np.asarray(t, float)
    n, (gap, day) = len(t), PLACES[place]
    use, life = np.ones(n, bool), np.ones(n, bool) if home is None else np.asarray(home, bool)
    if place == "Boston":
        use = (t - t[0] <= 16 * 60) & (np.arange(n) < 40)
    judge = use & life & (np.arange(n) >= (1 if first is None else 5))
    if first is not None:
        return (np.arange(n) < first) & use, judge
    teach, last = np.arange(n) == 0, t[0]
    for i in range(1, n):
        if use[i] and life[i] and t[i] - last >= gap - 1e-6 and (day is None or day[0] <= clock[i] <= day[1]):
            teach[i], last = True, t[i]
    return teach, judge


def fingerprint(masks):
    """One number for the whole list of teaching and judging readings; saved before any error is calculated."""
    return hashlib.sha256("\n".join("".join(map(str, a.astype(int))) + " " + "".join(map(str, b.astype(int))) for a, b in masks).encode()).hexdigest()


# ------------------------------------------------------------------ 2. the start level: the best guess before any own reading
ASKED = ["age", "woman", "body mass index", "known high blood pressure", "medicine"]


def clock_terms(clock, home):
    a = 2 * np.pi * np.asarray(clock, float) / 24
    return np.c_[np.cos(a), np.sin(a), np.cos(2 * a), np.sin(2 * a), 1. - np.asarray(home, float)]


class Start:
    """The average of the place, moved by the answers (learned between people, everybody counts the same) and by the time of day and the study visit (learned inside people).
    `values`: one array (moments, columns) per person, NaN where nothing is known. The same formula is taken away from the signals, so that they say only what the questions
    and the clock do not say already."""

    def __init__(self, people, values, strengths=(.3, 1., 3., 10., 30., 100.)):
        A, B, ok = .1 * np.eye(5), 0., [np.isfinite(v).all(1) for v in values]
        for d, v, k in zip(people, values, ok):
            if k.sum() > 1:
                Z, u = clock_terms(d["clock"], d["home"])[k], v[k]
                Z, u = Z - Z.mean(0), u - u.mean(0)
                A, B = A + Z.T @ Z / k.sum(), B + Z.T @ u / k.sum()
        self.beta = np.linalg.solve(A, B) if np.ndim(B) else np.zeros((5, values[0].shape[1]))
        Q = np.array([d["answers"] for d in people], float)
        self.at, self.sd = np.nanmean(Q, 0), np.nanstd(Q, 0) + 1e-9
        who = [i for i, k in enumerate(ok) if k.any()]
        if not who:
            self.gamma, self.mean, self.strength = np.zeros((Q.shape[1], len(self.beta[0]))), np.zeros(len(self.beta[0])), np.nan
            return
        L = np.array([(values[i][ok[i]] - self.time(people[i])[ok[i]]).mean(0) for i in who])
        Z, m, best = self.asked(Q[who]), len(who), None
        z0, self.mean = Z.mean(0), L.mean(0)
        for s in strengths:                                          # strength chosen by leaving out one person at a time
            H = (Z - z0) @ np.linalg.solve((Z - z0).T @ (Z - z0) + s * np.eye(Z.shape[1]), (Z - z0).T)
            r = (((L - self.mean) - H @ (L - self.mean)) / (1 - 1 / m - np.diag(H))[:, None]) ** 2
            r = (r.mean(0) / (L.var(0) + 1e-12)).mean()
            if best is None or r < best[0]:
                best = (r, s)
        self.strength, self.left = best[1], best[0]
        self.gamma = np.linalg.solve((Z - z0).T @ (Z - z0) + self.strength * np.eye(Z.shape[1]), (Z - z0).T @ (L - self.mean))
        self.mean = self.mean - z0 @ self.gamma

    def asked(self, Q):
        return np.nan_to_num((np.atleast_2d(Q) - self.at) / self.sd)

    def time(self, d):
        return clock_terms(d["clock"], d["home"]) @ self.beta

    def __call__(self, d):
        return self.mean + self.asked(d["answers"]) @ self.gamma + self.time(d)


# ------------------------------------------------------------------ 3. a new last layer for the frozen network
class LastLayer:
    """One closed formula (ridge) from the frozen features to blood pressure. The own level of every person counts as unknown and random, so the formula learns mostly from the
    changes inside people. Y and F: one array per person, both already freed from answers and time of day. The strength is chosen on people who were left out."""

    def __init__(self, Y, F, rng, folds=5, strengths=10. ** np.arange(-4, 3)):
        n = np.array([len(y) for y in Y])
        within = np.mean(np.concatenate([(y - y.mean(0)) ** 2 for y in Y])) * n.sum() / max(n.sum() - len(n), 1)
        between = max(np.mean(np.var([y.mean(0) for y in Y], axis=0)) - within * np.mean(1 / n), .05 * within)
        part = 1 - np.sqrt(within / (within + n * between))
        F1, Y1 = [f - q * f.mean(0) for f, q in zip(F, part)], [y - q * y.mean(0) for y, q in zip(Y, part)]
        s = np.sqrt(np.mean(np.concatenate(F1) ** 2, 0)) + 1e-9
        fold = rng.permutation(np.arange(len(Y)) % folds)
        A = [sum((F1[i] / s).T @ (F1[i] / s) for i in np.flatnonzero(fold == k)) for k in range(folds)]
        B = [sum((F1[i] / s).T @ Y1[i] for i in np.flatnonzero(fold == k)) for k in range(folds)]
        N, best = n.sum(), [None, None]
        for lam in strengths:
            W = [np.linalg.solve(sum(A) - A[k] + lam * N * np.eye(len(s)), sum(B) - B[k]) for k in range(folds)]
            miss = sum(((Y1[i] - F1[i] / s @ W[fold[i]]) ** 2).sum(0) for i in range(len(Y)))
            for j in range(Y[0].shape[1]):
                if best[j] is None or miss[j] < best[j][0]:
                    best[j] = (miss[j], lam, [w[:, j] / s for w in W])
        self.strength = [b[1] for b in best]
        self.told = [1 - b[0] / t for b, t in zip(best, sum((y ** 2).sum(0) for y in Y1))]                           # share explained in people who were left out
        self.w = np.stack([np.linalg.solve(sum(A) + self.strength[j] * N * np.eye(len(s)), sum(B)[:, j]) / s for j in range(len(best))], 1)
        self.fold, self.without = fold, [np.stack([b[2][k] for b in best], 1) for k in range(folds)]

    def __call__(self, F):
        return F @ self.w

    def crossed(self, i, F):
        """The value of training person i from a layer that has not seen this person: what the device would say of a stranger."""
        return F @ self.without[self.fold[i]]


# ------------------------------------------------------------------ 4. the experts
# the numbers learned on 266 surgery patients (31_surgery_numbers.py; order of exp2lib.NAMES): where every new place or device starts
SURGERY = [[118.6499061, 117.8577038, 2.296770834, 2.740518055, 1.697475641, 2.372976838, 4.07598468, .1372870713, .3785084826, 1.635529594, 2.154513731, 4.078525743, 1.486563597, 2.418187313],
           [63.40529741, 64.24012424, 1.936457164, 2.076099126, 1.490967144, 1.899599642, 4.089333857, .05526705683, .3667459921, 1.216057573, 1.634049668, 3.754188231, .683748621, 2.200898326]]
KEEP = [(a, d) for d in (.25, 1.) for a in X.RESTLESS]
LONGEST = 40                                                         # readings of one volunteer used for the 14 numbers


def refit(seqs, start, steps=300, zero=False):
    """The 14 numbers of a place or device: best forecast of every cuff reading from the earlier ones and the network, held near `start` where the readings say little (as in step I).
    zero: the two averages stay as they are."""
    n = max(len(s[0]) for s in seqs)
    t, y, m, sy, sm = (np.zeros((len(seqs), n)) for _ in range(5))
    for a, (q, r, v) in enumerate(seqs):
        k = len(q)
        t[a, :k], y[a, :k], sy[a, :k], m[a, :k], sm[a, :k] = q, r, 1, np.nan_to_num(v), np.isfinite(v)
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
        opt.zero_grad(); loss.backward()
        if zero:
            th.grad[:2] = 0.
        opt.step()
        if s == int(.7 * steps):
            opt.param_groups[0]["lr"] = .015
    return th.detach()


def moments(ty, th, t, y, m, teach):
    """Every moment of one person, for all experts. Known at a moment: the network's values up to and including it, and the cuff readings marked in `teach` that came before it.
    The values of all other readings are never touched. G, S: how much each teaching reading surprised each expert; Q, V: estimate and variance; n: own readings seen so far."""
    t, m, teach = np.asarray(t, float), np.asarray(m, float), np.asarray(teach, bool)
    y = np.where(teach, np.asarray(y, float), 0.)
    n, K, p, sy = len(t), len(ty), {a: v[:, None, None] for a, v in X.unpack(ty).items()}, teach.astype(float)
    seen = np.ones(2 * n)
    seen[0::2], seen[1::2] = np.isfinite(m), sy
    sn, tt = torch.tensor(seen, dtype=D64), torch.tensor(t, dtype=D64)
    L = torch.linalg.cholesky(X.joint(p, tt, sn))
    rhs = np.zeros((2 * n, 3))
    rhs[0::2, 0], rhs[1::2, 0], rhs[1::2, 1], rhs[0::2, 2] = np.nan_to_num(m), y, sy, seen[0::2]
    U = torch.linalg.solve_triangular(L, torch.tensor(rhs, dtype=D64).expand(K, -1, -1), upper=False)
    G, S = U[:, 1::2].numpy()[:, teach], torch.log(torch.diagonal(L, dim1=-2, dim2=-1))[:, 1::2].numpy()[:, teach]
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
    Q = torch.stack([Mb[..., 0] + gain * (torch.tensor(np.nan_to_num(m), dtype=D64) - Mm[..., 0]), 1 - Mb[..., 1] + gain * Mm[..., 1], -Mb[..., 2] - gain * (1 - Mm[..., 2])], 2).numpy()
    V = (b0 - (Vb ** 2).sum(1) - gain * c).numpy()
    own, seen_so_far = np.flatnonzero(teach), np.searchsorted(t[teach], t - 1e-9, side="left")
    q = {k: float(v) for k, v in X.unpack(th).items()}               # the keep experts: the last own reading, with doubt that grows with time
    grow = lambda dt, a: 2 * a * (q["s1"] * (1 - np.exp(-dt / q["t1"])) + q["s2"] * (1 - np.exp(-dt / q["t2"])))
    first, E, yo, to = q["sA"] + q["s1"] + q["s2"] + q["sR"], len(KEEP), y[own], t[own]
    Gk, Sk, Qk, Vk = np.zeros((E, len(own), 3)), np.zeros((E, len(own))), np.zeros((E, n, 3)), np.zeros((E, n))
    has, last = seen_so_far > 0, np.maximum(seen_so_far - 1, 0)
    for e, (a, r) in enumerate(KEEP):
        if len(own):
            sd = np.sqrt(np.r_[first, grow(np.diff(to), a) + 2 * r * q["sR"]])
            Gk[e, :, 0], Sk[e] = np.r_[yo[0], np.diff(yo)] / sd, np.log(sd)
            Gk[e, 0, 1] = 1 / sd[0]
            Qk[e, has, 0], Vk[e, has] = yo[last[has]], grow(t[has] - to[last[has]], a) + r * q["sR"]
        Qk[e, ~has, 1], Vk[e, ~has] = 1., first - q["sR"]            # nothing to keep yet; these moments get no weight
    return {"G": np.concatenate([G, Gk]), "S": np.concatenate([S, Sk]), "Q": np.concatenate([Q, Qk]), "V": np.concatenate([V, Vk]), "n": seen_so_far, "y": yo, "m": m}


def floor(pi, keep, f=.1):
    s = pi[keep].sum()
    if s >= f:
        return pi
    q = pi.copy()
    q[keep] = f * (pi[keep] / s if s > 0 else 1 / keep.sum())
    q[~keep] *= (1 - f) / q[~keep].sum()
    return q


def shares(tab, mu, pi0, strength=10., rounds=60):
    """Start weights of the experts from the cuff readings of the volunteers: exp2lib.hospital with the two averages given."""
    l, pi = np.stack([X.surprise(d, mu).sum(1) for d in tab]), pi0.copy()
    for _ in range(rounds):
        w = np.log(np.maximum(pi, 1e-300)) + l
        w = np.exp(w - w.max(1, keepdims=True))
        w /= w.sum(1, keepdims=True)
        pi = (w.sum(0) + strength * pi0) / (len(tab) + strength)
    return pi


class Model:
    """The 120 experts of a place or device. `seqs`: its volunteers, each (t, y, m) for one pressure, freed from the start level. `start`: the surgery numbers.
    zero=True: the start level was learned on more people than these volunteers, so what is left is 0 on average, and the average of the few volunteers is not used. Without any own
    reading and without a signal the method then says exactly what the simple guess says. zero=False: a new place whose average the volunteers must teach.
    experts: 'all' | 'moving' (without the 12 that keep the last reading) | 'one' (the 14 numbers as they are, one trust for everybody)."""

    def __init__(self, seqs, start, th=None, steps=300, zero=False, experts="all"):
        if th is None:
            s, net = start.clone(), [np.nanmean(m) for _, _, m in seqs if np.isfinite(m).any()]
            s[0], s[1] = (0., 0.) if zero else (float(np.mean([y.mean() for _, y, _ in seqs])), float(np.mean(net)) if net else 0.)
            th = refit([(t[:LONGEST] - t[0], y[:LONGEST], m[:LONGEST]) for t, y, m in seqs], s, steps, zero)
        self.th, self.ty = th, th.repeat(1, 1) if experts == "one" else X.make_types(th, (.25, 1.))[0]
        K = len(self.ty)
        self.keep = np.r_[np.zeros(K, bool), np.ones(len(KEEP), bool)]
        self.noise2 = np.r_[np.exp(2 * self.ty[:, X.AT["sR"]].numpy()), [c * float(X.unpack(th)["sR"]) for _, c in KEEP]]
        pi0 = np.r_[np.full(K, .9 / K), np.full(len(KEEP), .1 / len(KEEP))]
        if not len(seqs):                                            # nobody teaches: the surgery numbers, all experts equal
            self.mu, self.pi = np.zeros(2), pi0
            return
        tab = {i: moments(self.ty, th, t, y, m, np.ones(len(t), bool)) for i, (t, y, m) in enumerate(seqs)}
        self.mu, pi = (np.zeros(2), shares(list(tab.values()), np.zeros(2), pi0)) if zero else X.hospital(tab, list(tab), th[:2].numpy(), pi0)
        self.pi = floor(pi, self.keep) if experts == "all" else np.where(self.keep, 0, pi) / pi[~self.keep].sum()

    def run(self, t, y, m, teach, learn=True):
        """Estimate, half width of the raw 90% range for the next cuff reading, and own readings seen so far, at every moment. learn=False: the weights stay as at the start."""
        d = moments(self.ty, self.th, t, y, m, teach)
        w = X.weights(d, self.mu, self.pi, learn)
        w[:, d["n"] == 0] = (np.where(self.keep, 0, self.pi) / self.pi[~self.keep].sum())[:, None]
        e = d["Q"][..., 0] + self.mu[0] * d["Q"][..., 1] + self.mu[1] * d["Q"][..., 2]
        c = (w * e).sum(0)
        return c, 1.645 * np.sqrt((w * (d["V"] + self.noise2[:, None] + e ** 2)).sum(0) - c ** 2), d["n"]


# ------------------------------------------------------------------ 5. the repair of the range ("smooth" of step O)
own_class = lambda n: np.digitize(n, [1, 2, 3, 5])                   # 0 | 1 | 2 | 3-4 | 5 or more own readings


def line(n, age):
    a = own_class(np.asarray(n))
    return np.c_[np.eye(5)[a], np.where(a > 0, np.log1p(np.nan_to_num(np.asarray(age, float)) / 60), 0)]


def learn_range(who, n, age, ratio):
    """ratio = size of the error / raw half width, in volunteers who were predicted by a model that the others taught. Returns the factor by which the half width grows."""
    who, z = np.asarray(who), np.log(np.maximum(np.asarray(ratio, float), 1e-3))
    A, group = line(n, age), np.unique(np.c_[who, own_class(np.asarray(n))], axis=0, return_inverse=True)[1].ravel()
    w = 1 / np.bincount(group)[group]
    tau, N, k = min(.9 * (1 + 1 / len(np.unique(who))), .99), len(z), A.shape[1]
    s = linprog(np.r_[np.zeros(k), tau * w, (1 - tau) * w], A_eq=hstack([A, speye(N), -speye(N)]).tocsr(), b_eq=z, bounds=[(-3, 3)] * k + [(0, None)] * (2 * N), method="highs")
    b = s.x[:k] if s.status == 0 else np.zeros(k)
    factor = lambda n, age: np.maximum(1., np.exp(line(n, age) @ b))
    factor.numbers = b
    return factor


# ------------------------------------------------------------------ 6. what a person could do without us
RULES = ["last reading kept", "mean of the last three", "own average", "own average and time of day"]


def simple(y, teach, time):
    """The four simple rules at every moment that has an own reading before it. `time`: what the clock (and the study visit) adds, from the same formula as in the model."""
    out, own = np.full((len(RULES), len(y)), np.nan), []
    for i in range(len(y)):
        if own:
            v = y[own]
            out[:, i] = v[-1], v[-3:].mean(), v.mean(), (v - time[own]).mean() + time[i]
        if teach[i]:
            own.append(i)
    return out


# ------------------------------------------------------------------ 7. statistics: the person is the unit
def redraws(rng, people, n=10000):
    return rng.integers(0, people, (n, people))


def interval(d, boot, level=95):
    d = np.asarray(d, float)
    m = np.concatenate([d[b].mean(1) for b in np.array_split(boot, max(1, len(boot) // 1000))])
    return d.mean(), *np.percentile(m, [(100 - level) / 2, 100 - (100 - level) / 2])


def say(d, boot, unit=""):
    return "{:+.2f}{u} ({:+.2f} to {:+.2f})".format(*interval(d, boot), u=unit)


def harm(diff, who, rng, limit=2., rounds=200):
    """diff: size of the method's error minus that of the last reading kept, one row per reading (one column per pressure). A person is harmed if the mean is above the limit
    (in any column). Second number: the share that chance alone would show, with the two errors of every reading swapped at random."""
    diff = np.asarray(diff, float).reshape(len(who), -1)
    n = np.bincount(who)
    some = n > 0
    worse = lambda x: np.mean(np.any(np.stack([np.bincount(who, x[:, c])[some] / n[some] for c in range(x.shape[1])]) > limit, 0))
    return worse(diff), np.mean([worse(diff * rng.choice([-1., 1.], (len(diff), 1))) for _ in range(rounds)])


# ------------------------------------------------------------------ 8. the development people who wore the sensor (file of 30_split_and_dev_data.py), as in 32_first_worn_test.py
SIGNALS = ["no signal", "network as it is", "new last layer", "pulse rate alone", "new last layer and pulse rate"]


def worn(path):
    """One dict per person with a stream: the first own reading of the study visit and every valid reading of daily life. row: their places in the file."""
    D, P = np.load(path), []
    for i in range(len(D["pid"])):
        k = np.flatnonzero(D["person"] == i)
        visit, life = k[D["phase"][k] == "initial"], k[D["phase"][k] == "ambulatory"]
        first = next((visit[D["name"][visit] == c][:1] for c in FIRST if (D["name"][visit] == c).any()), visit[:0])
        s = np.r_[first, life]
        s = s[np.argsort(D["t"][s], kind="stable")]
        if len(s) > 1:
            P.append({"id": i, "row": s, "t": D["t"][s] - D["t"][s[0]], "clock": D["clock"][s], "home": D["phase"][s] == "ambulatory", "y": D["y"][s].astype(float), "answers": D["answers"][i, :5],
                      "net": D["net"][s].mean(1).astype(float), "F": D["feature"][s].astype(float), "rate": D["rate"][s].astype(float)[:, None]})
    return P


def signal(version, T, E, start, rng):
    """The value of one version of the signal for the training people T (from a layer that never saw them) and for the others E, both freed from answers and time of day."""
    nan = lambda d: np.full((len(d["t"]), 2), np.nan)
    if version == SIGNALS[0]:
        return [nan(d) for d in T], [nan(d) for d in E]
    if version in (SIGNALS[1], SIGNALS[3]):
        get = (lambda d: d["net"]) if version == SIGNALS[1] else (lambda d: np.repeat(d["rate"], 2, 1))
        a, b = [get(d) for d in T], [get(d) for d in E]
    else:
        get = (lambda d: d["F"]) if version == SIGNALS[2] else (lambda d: np.c_[d["F"], d["rate"]])
        g = Start(T, [get(d) for d in T])
        free = [get(d) - g(d) for d in T]
        ok = [np.isfinite(v).all(1) for v in free]
        use = [i for i, k in enumerate(ok) if k.sum() > 1]
        layer = LastLayer([(T[i]["y"] - start(T[i]))[ok[i]] for i in use], [free[i][ok[i]] for i in use], rng)
        at = {i: k for k, i in enumerate(use)}
        a, b = [layer.crossed(at[i], v) if i in at else nan(T[i]) for i, v in enumerate(free)], [layer(get(d) - g(d)) for d in E]
    own = Start(T, a)
    return [v - own(d) for d, v in zip(T, a)], [v - own(d) for d, v in zip(E, b)]


# ------------------------------------------------------------------ 9. the usual level of a person from the pulse (change 6): no cuff reading of this person is needed
def so_far(v):
    """Average of a signal over all moments up to and including now, and how many moments that were. v: (moments, columns), NaN rows where the pulse could not be read."""
    ok = np.isfinite(v).all(1)
    n = np.cumsum(ok)
    return np.cumsum(np.where(ok[:, None], v, 0.), 0) / np.maximum(n, 1)[:, None], n


class Level:
    """What the average of some signals says about the usual level of a stranger, beyond the questions and the clock (`start`).

    Learned between people (ridge, one row per person, strength chosen by leaving out one person at a time), so 160 people are 160 examples. With few moments the average is less
    reliable; each signal is therefore pulled to the average of the group as far as its spread inside people asks for."""

    def __init__(self, people, y, signals, start, strengths=10. ** np.arange(-1, 5.5, .5)):
        rest = np.array([(v - start(d)).mean(0) for d, v in zip(people, y)])
        ok = [np.isfinite(v).all(1) for v in signals]
        use = [i for i, k in enumerate(ok) if k.sum() > 1]
        X_, n = np.array([signals[i][ok[i]].mean(0) for i in use]), np.array([ok[i].sum() for i in use])
        within = sum(((signals[i][ok[i]] - x) ** 2).sum(0) for i, x in zip(use, X_)) / (n.sum() - len(n))
        self.mean = X_.mean(0)
        self.noise = within / np.maximum(X_.var(0, ddof=1) - within * np.mean(1 / n), .02 * within)                 # spread inside a person / spread between people
        self.full = 1 / (1 + self.noise * np.mean(1 / n))
        Q = np.c_[np.ones(len(use)), start.asked(np.array([people[i]["answers"] for i in use]))]
        take = np.eye(len(use)) - Q @ np.linalg.pinv(Q)              # the questions are taken away from both sides
        self.back = np.linalg.pinv(Q) @ X_
        Z, r = take @ X_, take @ rest[use]
        self.sd = Z.std(0) + 1e-9
        Z = Z / self.sd
        K, best = Z @ Z.T / Z.shape[1], None
        for s in strengths:
            H = K @ np.linalg.inv(K + s * np.eye(len(K)))
            e = ((r - H @ r) / (1 - np.diag(H))[:, None]) ** 2
            for j in range(r.shape[1]):
                if best is None:
                    best = [None] * r.shape[1]
                if best[j] is None or e[:, j].mean() < best[j][0]:
                    best[j] = (e[:, j].mean(), s)
        self.strength, self.told = [b[1] for b in best], [1 - b[0] / r[:, j].var() for j, b in enumerate(best)]
        self.w = np.stack([Z.T @ np.linalg.solve(K + s * np.eye(len(K)), r[:, j]) / Z.shape[1] / self.sd for j, s in enumerate(self.strength)], 1)
        self.w[:, np.array(self.told) <= 0] = 0.                     # nothing to learn in people who were left out: the signal is not used
        self.asked = start.asked

    def __call__(self, d, signal):
        """One value per moment, to be added to the start level: only the pulse up to that moment is used."""
        m, n = so_far(signal)
        trust = 1 / (1 + self.noise[None] / np.maximum(n, 1)[:, None]) / self.full
        usual = np.r_[1., self.asked(d["answers"])[0]] @ self.back
        return np.where(n[:, None] > 0, ((m - usual) * np.minimum(trust, 1.)) @ self.w, 0.)


# ------------------------------------------------------------------ 10. several sources of a signal, one layer after the other (change 5)
def stacked(parts, T, E, start, rng):
    """`parts`: functions that give the features of a person (NaN rows where the source is missing). The first layer learns blood pressure from the first source, the next one what is
    left of it, and so on; the value is the sum. Where one source is missing the others still speak; NaN only where all are missing. Returns the values for the training people (each
    from layers that never saw this person) and for the others, freed from answers and time of day. With one part this is signal() of section 8."""
    a, b = [np.zeros((len(d["t"]), 2)) for d in T], [np.zeros((len(d["t"]), 2)) for d in E]
    seen = [np.zeros((len(d["t"]), 1), bool) for d in T], [np.zeros((len(d["t"]), 1), bool) for d in E]
    for get in parts:
        FT, FE = [get(d) for d in T], [get(d) for d in E]
        g = Start(T, FT)
        FT, FE = [v - g(d) for d, v in zip(T, FT)], [v - g(d) for d, v in zip(E, FE)]
        ok = [np.isfinite(v).all(1) for v in FT]
        use = [i for i, k in enumerate(ok) if k.sum() > 1]
        layer = LastLayer([(T[i]["y"] - start(T[i]) - a[i])[ok[i]] for i in use], [FT[i][ok[i]] for i in use], rng)
        for k, i in enumerate(use):
            a[i][ok[i]] += layer.crossed(k, FT[i][ok[i]])
            seen[0][i][ok[i]] = True
        for i, v in enumerate(FE):
            k = np.isfinite(v).all(1)
            b[i][k] += layer(v[k])
            seen[1][i][k] = True
    a, b = [np.where(s, v, np.nan) for v, s in zip(a, seen[0])], [np.where(s, v, np.nan) for v, s in zip(b, seen[1])]
    own = Start(T, a)
    return [v - own(d) for d, v in zip(T, a)], [v - own(d) for d, v in zip(E, b)]
