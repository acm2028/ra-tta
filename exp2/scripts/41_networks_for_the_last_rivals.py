"""Experiment 2, development on the 200 of Aurora-BP, on a graphics card: the networks for the last two comparison methods (plan, section 9). Only values are saved here. They are judged
by 42_last_rivals_test.py; the rules of both were written down before the first run."""
import copy
import glob
import os
import sys
import time
import warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2lib as X  # noqa: E402
import exp2method as M  # noqa: E402

warnings.filterwarnings("ignore")
torch, nn, F = X.torch, X.nn, X.F
WHAT = """WHAT IS TRAINED, written down before the run. First repeat of the five folds of the first test: same people, same stream. The cuff readings of the people who are tested teach nothing,
except their own ones at the moments of the schedule (B).
A WHOLE NETWORK. The three surgery networks are trained on with the cuff readings of the training people, all weights and not only the last layer. Start: the closed formula. Loss: that of
the closed formula (mostly the changes inside a person). Six tries: learning rate 0.00003, 0.0001, 0.0003, each with fixed signal statistics and without dropout, or in the usual training
mode; 0 to 40 epochs. Try and number of epochs are chosen in four parts of the training people. Every training person gets the value of a network that has not seen this person.
B PERSONAL TRAINING, on top of A. At every new own reading all weights of A are trained again on the own readings so far (from two readable ones on), the average rest taken out. Six tries:
learning rate 0.0001, 0.0003, 0.001, each after 5 and 20 steps.
C UPDATE WITHOUT TRUE READINGS, as in experiment 1: the weights of the normalization layers follow the pulse of the person (16 clean windows, again after 8 new ones) until the features are
spread like those of the training people. Six tries: learning rate 0.0003 and 0.001, each with 1, 3 and 10 steps. Last layer: that of the method."""
FOLDS, PARTS, SEEDS = 5, 4, 3
EPOCHS, PATIENCE, PEOPLE, CHUNK = [int(v) for v in os.environ.get("EXP2_SMALL", "40,8,8,48").split(",")]
TRIES_A = [(lr, usual) for usual in (False, True) for lr in (3e-5, 1e-4, 3e-4)]
TRIES_B, MARKS = (1e-4, 3e-4, 1e-3), (5, 20)
TRIES_C, BATCH, EVERY, SHARE = [(lr, n) for lr in (3e-4, 1e-3) for n in (1, 3, 10)], 16, 8, .95
PLANS = {"schedule": None, "3 at the start": 3}
T0, OUT = time.time(), Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_networks"))
say = lambda *a: print(f"[{time.time() - T0:5.0f} s]", *a, flush=True)


# ------------------------------------------------------------------ many copies of one network at once: every person has own weights (first dimension)
def network(q, s, x, own=False):
    """Features (people, windows, latent) of PPG windows x (people, windows, samples). q: weights, s: stored statistics of the normalization layers, both with the person first.
    own=True is the training mode of these layers: statistics of the person's batch are used, and stored with weight 0.1, as torch does it."""
    P, N, L = x.shape
    h = torch.stack([torch.zeros_like(x), x], 2).transpose(0, 1).reshape(N, 2 * P, L)                               # the ECG channel is 0
    conv = lambda h, k, stride, pad: F.conv1d(h, q[k].flatten(0, 1), None, stride, pad, 1, P)

    def norm(h, k):
        if own:
            m, v, n = h.mean((0, 2)), h.var((0, 2), unbiased=False), h.shape[0] * h.shape[2]
            with torch.no_grad():
                s[k + ".running_mean"].mul_(.9).add_(.1 * m.view(P, -1))
                s[k + ".running_var"].mul_(.9).add_(.1 * v.view(P, -1) * n / (n - 1))
        else:
            m, v = s[k + ".running_mean"].reshape(-1), s[k + ".running_var"].reshape(-1)
        return (h - m[None, :, None]) / (v[None, :, None] + 1e-5).sqrt() * q[k + ".weight"].reshape(1, -1, 1) + q[k + ".bias"].reshape(1, -1, 1)

    h, b = conv(h, "stem.weight", 2, 7), 0
    while f"blocks.{b}.c1.weight" in q:
        u, half = F.relu(norm(h, f"blocks.{b}.b1")), q[f"blocks.{b}.c1.weight"].shape[-1] // 2
        g = F.relu(norm(conv(u, f"blocks.{b}.c1.weight", 2, half), f"blocks.{b}.b2"))
        h, b = conv(u, f"blocks.{b}.skip.weight", 2, 0) + conv(g, f"blocks.{b}.c2.weight", 1, half), b + 1
    h = F.relu(norm(h, "norm"))
    h = h.view(N, P, -1, h.shape[-1])
    return torch.einsum("npc,poc->pno", torch.cat([h.mean(-1), h.amax(-1)], 2), q["proj.weight"]) + q["proj.bias"][:, None]


def split(state):
    """Weights and stored statistics of a network."""
    return {k: v for k, v in state.items() if "running" not in k and "num_batches" not in k}, {k: v for k, v in state.items() if "running" in k}


stack = lambda many: {k: torch.stack([v[k] for v in many]) for k in many[0]}


def spread(z, share=SHARE):
    """Source side of the loss of experiment 1 (SSA): average, main directions of the features and their variance."""
    z = z.double()
    m = z.mean(0)
    lam, V = torch.linalg.eigh((z - m).T @ (z - m) / len(z))
    lam, V = lam.flip(0).clamp(min=0), V.flip(1)
    k = min(int(torch.searchsorted(torch.cumsum(lam, 0) / lam.sum(), torch.tensor(share, dtype=lam.dtype, device=z.device))) + 1, len(lam))
    return m.float(), V[:, :k].float(), lam[:k].clamp(min=1e-4 * float(lam[0])).float()


def distance(f, S, w):
    """Loss of experiment 1 for each person: how differently the features of the person's batch are spread. f: (people, windows, latent)."""
    m, V, lam = S
    p = (f - m) @ V
    m2, v = p.mean(1) ** 2, p.var(1) + 1e-8
    return (w * (.5 * ((v + m2) / lam + (lam + m2) / v) - 1)).sum(1)


def updates(clean, rec):
    """As in experiment 1: the first update at the end of the recording that completes 16 clean windows, the next ones after 8 more. In force from the next recording on."""
    out, need = [], BATCH
    for t in np.flatnonzero(np.diff(rec)) + 1:
        c = np.flatnonzero(clean[:t])
        if len(c) >= need:
            out.append((int(t), c[-BATCH:]))
            need = len(c) + EVERY
    return out


# ------------------------------------------------------------------ the data of the 200
class Data:
    def __init__(self, dev, more, dev_name, models=None):
        self.P, D, W = M.worn(dev), np.load(dev), np.load(more)
        n = np.array([len(d["t"]) for d in self.P])
        self.base, self.at = np.r_[0, np.cumsum(n)], np.full(len(D["t"]), -1)
        for i, d in enumerate(self.P):
            self.at[d["row"]] = self.base[i] + np.arange(n[i])
        o = np.argsort(self.at[W["reading"]], kind="stable")
        o = o[self.at[W["reading"]][o] >= 0]                           # windows of the stream, in the order of people and time
        self.x, self.reading, self.level = torch.tensor(W["x"][o].astype(np.float32), device=dev_name), self.at[W["reading"]][o], W["level"][o]
        self.first = np.searchsorted(self.reading, np.arange(self.base[-1] + 1))                                     # windows of reading r: first[r] to first[r + 1]
        self.nets = [(X.load(s, models) if models else X.load(s))[::3] for s in range(SEEDS)]                        # network and the spread of pressure it was trained with
        self.nets = [(e.to(dev_name), sd) for e, sd in self.nets]
        with torch.no_grad():
            self.z = torch.stack([self.look(e, self.x) for e, _ in self.nets], 1)                                    # windows, seeds, latent: the frozen features
        self.f = self.by_reading(self.z.flatten(1), np.arange(len(self.reading))).cpu().numpy().astype(float)
        self.rate = np.concatenate([d["rate"] for d in self.P])
        self.ok = np.isfinite(self.f[:, 0]) & np.isfinite(self.rate[:, 0])
        old = np.concatenate([d["F"] for d in self.P])
        assert (np.isfinite(old[:, 0]) == np.isfinite(self.f[:, 0])).all()
        self.same = np.nanmax(np.abs(old - self.f)) / np.nanstd(old)
        self.readings = [np.arange(self.base[i], self.base[i + 1]) for i in range(len(self.P))]

    @staticmethod
    def look(e, x, size=2048):
        return torch.cat([e(torch.stack([torch.zeros_like(v), v], 1)) for v in x.split(size)])

    def by_reading(self, z, windows, n=None, who=None):
        """Average of the rows of z over the windows of each reading, NaN where a reading has none."""
        who = torch.as_tensor(self.reading[windows] if who is None else who, device=z.device)
        n = n or self.base[-1]
        k = torch.bincount(who, minlength=n)[:, None]
        return torch.zeros(n, z.shape[1], device=z.device).index_add_(0, who, z) / torch.where(k > 0, k, torch.nan)

    def windows(self, readings):
        """Numbers of all windows of some readings, and to which of them each belongs."""
        w = [np.arange(self.first[r], self.first[r + 1]) for r in readings]
        return np.concatenate(w).astype(int), np.repeat(np.arange(len(readings)), [len(v) for v in w])


# ------------------------------------------------------------------ A: the whole network learns from the training people
def counted(Y):
    """The share of a person's average that is taken out, as in LastLayer of exp2method.py: the own level is unknown, so mostly the changes inside a person teach."""
    n = np.array([len(y) for y in Y])
    within = np.mean(np.concatenate([(y - y.mean(0)) ** 2 for y in Y])) * n.sum() / max(n.sum() - len(n), 1)
    between = max(np.mean(np.var([y.mean(0) for y in Y], axis=0)) - within * np.mean(1 / n), .05 * within)
    return 1 - np.sqrt(within / (within + n * between))


class Group:
    """One network that learns from `who`: starts at the closed formula for its own features and the pulse rate. y: what is left of blood pressure after the start level, per person."""

    def __init__(self, D, seed, who, y, rng, device):
        col = slice(seed * D.z.shape[2], (seed + 1) * D.z.shape[2])
        get = lambda i: np.c_[D.f[D.readings[i]][:, col], D.rate[D.readings[i]] / 10]                                # pulse rate in tens of beats
        T = [D.P[i] for i in who]
        self.D, self.dev, self.guess = D, device, M.Start(T, [get(i) for i in who])
        ok = {i: D.ok[D.readings[i]] for i in who}
        self.who = np.array([i for i in who if ok[i].sum() > 1])
        Y = [y[i][ok[i]] for i in self.who]
        layer = M.LastLayer(Y, [(get(i) - self.guess(D.P[i]))[ok[i]] for i in self.who], rng)
        self.told, q = layer.told, counted(Y)
        rest = [v - a * v.mean(0) for v, a in zip(Y, q)]
        self.size = np.sqrt(np.mean(np.concatenate(rest) ** 2, 0))                                                   # one unit of the loss: spread of what is to be learned
        tensor = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32, device=device)
        self.e, self.w = copy.deepcopy(D.nets[seed][0]), nn.Parameter(tensor(layer.w / self.size))
        self.unit, self.off, self.y, self.part = tensor(self.size), {}, {i: tensor(v / self.size) for i, v in zip(self.who, Y)}, {i: float(a) for i, a in zip(self.who, q)}
        self.rate, self.tensor, self.lists = tensor(np.nan_to_num(D.rate) / 10), tensor, {}

    def shift(self, i):
        """What the questions and the clock say of the features of person i already."""
        if i not in self.off:
            self.off[i] = self.tensor(self.guess(self.D.P[i]))
        return self.off[i]

    def place(self, i):
        """Readable readings of a person, their windows, and to which reading each window belongs."""
        if i not in self.lists:
            r = self.D.readings[i][self.D.ok[self.D.readings[i]]]
            self.lists[i] = (r, *self.D.windows(r)) if len(r) else (r, r, r)
        return self.lists[i]

    def value(self, z, people):
        """From the features of the windows of these people to one value per readable reading, in units of the loss."""
        r = np.concatenate([self.place(i)[0] for i in people])
        n = np.cumsum([0] + [len(self.place(i)[0]) for i in people])
        k = np.concatenate([self.place(i)[2] + a for i, a in zip(people, n)])
        g = torch.cat([self.shift(i)[self.D.ok[self.D.readings[i]]] for i in people])
        m = self.D.by_reading(z, None, len(r), k)
        return (torch.cat([m, self.rate[r]], 1) - g) @ self.w, r, np.repeat(np.arange(len(people)), np.diff(n))

    def epoch(self, opt, rng, usual):
        self.e.train(usual)
        for b in np.array_split(rng.permutation(self.who), max(1, round(len(self.who) / PEOPLE))):
            w = np.concatenate([self.place(i)[1] for i in b])
            v, _, p = self.value(self.look(w), b)
            rest = self.inside(torch.cat([self.y[i] for i in b]) - v, p, torch.tensor([self.part[i] for i in b], device=self.dev))
            opt.zero_grad(set_to_none=True)
            (rest ** 2).mean().backward()
            opt.step()
        self.e.eval()

    def look(self, w):
        x = self.D.x[torch.as_tensor(w, device=self.dev)]
        return self.e(torch.stack([torch.zeros_like(x), x], 1))

    def inside(self, r, p, part):
        """Takes the counted share of each person's average out."""
        p = torch.as_tensor(p, device=self.dev)
        n = torch.bincount(p, minlength=len(part))[:, None]
        return r - (part[:, None] * torch.zeros(len(part), r.shape[1], device=self.dev).index_add_(0, p, r) / n)[p]

    @torch.no_grad()
    def tell(self, people):
        """Values in mmHg for every readable reading of these people: (reading numbers, values)."""
        people = [i for i in people if len(self.place(i)[0])]
        w = np.concatenate([self.place(i)[1] for i in people])
        v, r, _ = self.value(torch.cat([self.look(k) for k in np.array_split(w, max(1, len(w) // 2048))]), people)
        return r, (v * self.unit).cpu().numpy()

    def state(self):
        return {**{k: v.detach().clone() for k, v in self.e.state_dict().items() if "num_batches" not in k}, "w": self.w.detach().clone()}

    def back(self, s):
        self.e.load_state_dict({k: v for k, v in s.items() if k != "w"}, strict=False)
        self.w.data.copy_(s["w"])


def whole(D, f, tr, te, y, device):
    """The value of A for everybody in this fold (reading, seed, 2), and the networks: per seed one for each part of the training people and one for the others."""
    part = np.random.default_rng([20261230, 0, f, 41]).permutation(np.arange(len(tr)) % PARTS)
    inside = lambda k: (tr[part != k], tr[part == k])
    miss_of = lambda Y, V, q: sum((((a - b) - c * (a - b).mean(0)) ** 2).sum(0) for a, b, c in zip(Y, V, q))
    seen = [i for i in tr if D.ok[D.readings[i]].sum() > 1]
    left = {i: y[i][D.ok[D.readings[i]]] for i in seen}
    q = dict(zip(seen, counted([left[i] for i in seen])))
    zero = sum(((left[i] - q[i] * left[i].mean(0)) ** 2).sum(0) for i in seen)

    def group(seed, who, k):
        return Group(D, seed, who, y, np.random.default_rng([20261230, 0, f, seed, k]), device)

    def run(seed, lr, usual, epochs, stop):
        """Four networks side by side, each without one part; after every epoch they are judged together on the parts they have not seen."""
        torch.manual_seed(1000 * f + seed)
        G, rng, curve, best = [group(seed, inside(k)[0], k) for k in range(PARTS)], np.random.default_rng([20261230, 0, f, seed, 7]), [], None
        opt = [torch.optim.Adam([*g.e.parameters(), g.w], lr=lr) for g in G]
        for ep in range(epochs + 1):
            if ep:
                for g, o in zip(G, opt):
                    g.epoch(o, rng, usual)
            if stop or ep == epochs:
                miss = 0.
                for k, g in enumerate(G):
                    r, v = g.tell(inside(k)[1])
                    who = np.searchsorted(D.base, r, side="right") - 1
                    judged = [i for i in inside(k)[1] if i in q]
                    miss = miss + miss_of([left[i] for i in judged], [v[who == i] for i in judged], [q[i] for i in judged])
                curve.append((miss / zero).mean())
                if best is None or curve[-1] < best[0]:
                    best = (curve[-1], ep, [g.state() for g in G], 1 - miss / zero)
                if stop and ep - best[1] >= PATIENCE:
                    break
        for g, s in zip(G, best[2]):
            g.back(s)
        return best, G, curve

    choice, first = None, None
    for lr, usual in TRIES_A:
        best, G, curve = run(0, lr, usual, EPOCHS, True)
        say(f"fold {f}, A: learning rate {lr:g}, {'usual training mode' if usual else 'fixed statistics'}: best after {best[1]} epochs, error left {best[0]:.4f} (closed formula {curve[0]:.4f}, after {len(curve) - 1} epochs {curve[-1]:.4f})")
        if choice is None or best[0] < choice[0]:
            choice, first = (best[0], lr, usual, best[1]), G
    _, lr, usual, epochs = choice
    inner = [first] + [run(seed, lr, usual, epochs, False)[1] for seed in range(1, SEEDS)]
    final = []
    for seed in range(SEEDS):
        torch.manual_seed(1000 * f + 10 + seed)
        g, rng = group(seed, tr, 9), np.random.default_rng([20261230, 0, f, seed, 8])
        opt = torch.optim.Adam([*g.e.parameters(), g.w], lr=lr)
        for _ in range(epochs):
            g.epoch(opt, rng, usual)
        final.append(g)
    V = np.full((D.base[-1], SEEDS, 2), np.nan)
    for seed in range(SEEDS):
        for k in range(PARTS):
            r, v = inner[seed][k].tell(inside(k)[1])
            V[r, seed] = v
        r, v = final[seed].tell(te)
        V[r, seed] = v
    m = V.mean(1)
    told = 1 - miss_of([left[i] for i in seen], [m[D.readings[i]][D.ok[D.readings[i]]] for i in seen], [q[i] for i in seen]) / zero
    say(f"fold {f}, A: chosen {lr:g}, {'usual training mode' if usual else 'fixed statistics'}, {epochs} epochs; share explained in training people who were left out, three networks together: SBP {told[0]:.3f}, DBP {told[1]:.3f}")
    return V, inner, final, dict(zip(tr, part)), (lr, usual, epochs, *told), (seen, left, q, zero, miss_of)


# ------------------------------------------------------------------ B: personal training on the own readings
def stages(D, i, y, plan):
    """For one person: after every own reading, which own readings are known and which later moments use them."""
    d = D.P[i]
    teach, judge = M.schedule("Aurora-BP", d["t"], d["clock"], d["home"], PLANS[plan])
    own = np.flatnonzero(teach)
    many = np.array([(own < k).sum() for k in range(len(teach))])
    return [(own[:n], np.flatnonzero((many == n) & judge)) for n in range(1, len(own) + 1) if ((many == n) & judge).any()]


def personal(D, f, who, home, inner, final, y, V, device):
    """now: the value of the personal network at a moment; told: the sum of its values at the own readings before; n: how many own readings that were. With fewer than two readable own
    readings there is nothing to train, and the values are those of A."""
    tries = [(lr, m) for lr in TRIES_B for m in MARKS]
    now, told, n = np.full((len(PLANS), len(tries), D.base[-1], 2), np.nan, np.float32), np.zeros((len(PLANS), len(tries), D.base[-1], 2), np.float32), np.zeros((len(PLANS), D.base[-1]), np.int16)
    A, tasks = V.mean(1), []
    for a, plan in enumerate(PLANS):
        for i in who:
            for own, moments in stages(D, i, y, plan):
                r, q = D.readings[i][own], D.readings[i][moments]
                n[a, q] = len(own)
                now[a][:, q], told[a][:, q] = A[q], np.nansum(A[r], 0)
                if D.ok[r].sum() > 1:
                    tasks.append((a, i, r[D.ok[r]], q[D.ok[q]], y[i][own][D.ok[r]], q))
    tasks.sort(key=lambda t: len(t[2]) + len(t[3]))
    sums = [np.zeros((len(tries), len(t[2]) + len(t[3]), 2)) for t in tasks]
    for seed in range(SEEDS):
        for c in range(0, len(tasks), CHUNK):
            C = tasks[c:c + CHUNK]
            G = [inner[seed][home[t[1]]] if t[1] in home else final[seed] for t in C]
            state = [g.state() for g in G]
            q0, s0 = split(stack(state))
            see = [np.r_[t[2], t[3]] for t in C]

            def table(lists):
                """Windows of the readings of each person, filled up with zeros, and the matrix that averages them by reading."""
                w = [D.windows(v) for v in lists]
                N, R = max(len(v[0]) for v in w), max(len(v) for v in lists)
                x, B = torch.zeros(len(C), N, D.x.shape[1], device=device), torch.zeros(len(C), R, N, device=device)
                for k, (v, b) in enumerate(w):
                    x[k, :len(v)] = D.x[torch.as_tensor(v, device=device)]
                    B[k, b, np.arange(len(v))] = torch.tensor(1 / np.bincount(b)[b], dtype=torch.float32, device=device)
                g = torch.zeros(len(C), R, q0["w"].shape[1], device=device)
                rate = torch.zeros(len(C), R, 1, device=device)
                for k, v in enumerate(lists):
                    g[k, :len(v)] = G[k].shift(C[k][1])[torch.as_tensor(v - D.base[C[k][1]], device=device)]
                    rate[k, :len(v)] = G[k].rate[torch.as_tensor(v, device=device)]
                return x, B, g, rate

            def value(q, t):
                return (torch.cat([t[1] @ network(q, s0, t[0]), t[3]], 2) - t[2]) @ q["w"]

            small, large = table([t[2] for t in C]), table(see)
            mask, want = torch.zeros(len(C), small[1].shape[1], 1, device=device), torch.zeros(len(C), small[1].shape[1], 2, device=device)
            for k, (t, g) in enumerate(zip(C, G)):
                mask[k, :len(t[2])] = 1
                want[k, :len(t[2])] = torch.tensor(t[4] / g.size, dtype=torch.float32, device=device)
            count = mask.sum(1, keepdim=True)
            for a, lr in enumerate(TRIES_B):
                q = {k: v.clone().requires_grad_(k != "proj.bias") for k, v in q0.items()}                          # proj.bias only shifts all values alike, which the average rest takes out
                opt = torch.optim.Adam([v for v in q.values() if v.requires_grad], lr=lr)
                for step in range(1, max(MARKS) + 1):
                    rest = (want - value(q, small)) * mask
                    rest = (rest - rest.sum(1, keepdim=True) / count) * mask
                    opt.zero_grad(set_to_none=True)
                    ((rest ** 2).sum(1) / count[:, 0]).sum().backward()
                    opt.step()
                    if step in MARKS:
                        with torch.no_grad():
                            v = value(q, large).cpu().numpy()
                        for k, (t, g) in enumerate(zip(C, G)):
                            sums[c + k][a * len(MARKS) + MARKS.index(step)] += v[k, :len(see[k])] * g.size / SEEDS
    for t, v in zip(tasks, sums):
        a, _, r, q, _, every = t
        now[a][:, q] = v[:, len(r):]
        told[a][:, every] = v[:, :len(r)].sum(1)[:, None]
    return now, told, n, len(tasks)


# ------------------------------------------------------------------ C: update without true readings
def followed(D, layer, guess, tr, te, device):
    """Features (reading, 3 x latent) of the updated networks for each try, and how many updates each person got. The cuff readings are not an input of this function."""
    who = np.r_[tr, te]
    Z, count, jobs = np.full((len(TRIES_C), *D.f.shape), np.nan, np.float32), np.zeros(len(D.P), int), []
    for i in who:
        a, b = D.first[D.base[i]], D.first[D.base[i + 1]]
        u = updates(D.level[a:b] == 2, D.reading[a:b])
        count[i] = len(u)
        jobs.append((i, a, b, u))
    jobs.sort(key=lambda j: len(j[3]))
    train = np.concatenate([np.arange(D.first[D.base[i]], D.first[D.base[i + 1]]) for i in tr])
    d = D.z.shape[2]
    for seed in range(SEEDS):
        e, sd = D.nets[seed]
        S = spread(D.z[torch.as_tensor(train, device=device), seed])
        W = torch.tensor(SEEDS * layer.w[seed * d:(seed + 1) * d] / sd, dtype=torch.float32, device=device)          # the last layer in the units of experiment 1
        weight = 1 + (W.T @ S[1]).abs().sum(0)
        q0, s0 = split({k: v for k, v in e.state_dict().items()})
        moving = [k for k in q0 if k.endswith((".weight", ".bias")) and k.rsplit(".", 1)[0] + ".running_mean" in s0]
        for c, (lr, steps) in enumerate(TRIES_C):
            z = D.z[:, seed].clone()
            for k in range(0, len(jobs), 2 * CHUNK):
                J = [j for j in jobs[k:k + 2 * CHUNK] if j[3]]
                if not J:
                    continue
                q, s = {a: v.expand(len(J), *v.shape).clone() for a, v in q0.items()}, {a: v.expand(len(J), *v.shape).clone() for a, v in s0.items()}
                for u in range(max(len(j[3]) for j in J)):
                    on = [m for m, j in enumerate(J) if len(j[3]) > u]
                    at = torch.tensor(on, device=device)
                    qu, su = {a: v[at].clone() for a, v in q.items()}, {a: v[at].clone() for a, v in s.items()}
                    for a in moving:
                        qu[a].requires_grad_(True)
                    opt = torch.optim.Adam([qu[a] for a in moving], lr=lr)
                    x = torch.stack([D.x[torch.as_tensor(J[m][1] + J[m][3][u][1], device=device)] for m in on])
                    for _ in range(steps):
                        loss = distance(network(qu, su, x, own=True), S, weight).sum()
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                    with torch.no_grad():
                        for a in q:
                            q[a][at] = qu[a].detach()
                        for a in s:
                            s[a][at] = su[a]
                        span = [np.arange(J[m][1] + J[m][3][u][0], J[m][1] + J[m][3][u + 1][0] if u + 1 < len(J[m][3]) else J[m][2]) for m in on]
                        N = max(len(v) for v in span)
                        x = torch.zeros(len(on), N, D.x.shape[1], device=device)
                        for a, v in enumerate(span):
                            x[a, :len(v)] = D.x[torch.as_tensor(v, device=device)]
                        out = network(qu, su, x)
                        for a, v in enumerate(span):
                            z[torch.as_tensor(v, device=device)] = out[a, :len(v)]
            Z[c][:, seed * d:(seed + 1) * d] = D.by_reading(z, np.arange(len(D.reading))).cpu().numpy()
    return Z, count


# ------------------------------------------------------------------ one fold
def fold_people(D, f):
    fold = np.random.default_rng([20261230, 0]).permutation(np.arange(len(D.P)) % FOLDS)
    r = np.random.default_rng([20261230, 0, f])
    return r.permutation(np.flatnonzero(fold != f)), np.array([i for i in np.flatnonzero(fold == f) if D.P[i]["home"].sum() >= 8]), r


def one_fold(D, f, device):
    tr, te, r = fold_people(D, f)
    T, E = [D.P[i] for i in tr], [D.P[i] for i in te]
    start = M.Start(T, [d["y"] for d in T])
    y = {i: D.P[i]["y"] - start(D.P[i]) for i in np.r_[tr, te]}
    # the signal of the method, as in signal() of exp2method.py: closed last layer on the frozen features and the pulse rate
    get = lambda i, F: np.c_[F[D.readings[i]], D.rate[D.readings[i]]]
    guess = M.Start(T, [get(i, D.f) for i in tr])
    free = {i: get(i, D.f) - guess(D.P[i]) for i in np.r_[tr, te]}
    ok = {i: np.isfinite(v).all(1) for i, v in free.items()}
    use = [i for i in tr if ok[i].sum() > 1]
    layer = M.LastLayer([y[i][ok[i]] for i in use], [free[i][ok[i]] for i in use], r)
    place = {i: k for k, i in enumerate(use)}

    def closed(F):
        out = np.full((D.base[-1], 2), np.nan)
        for i in free:
            v = get(i, F) - guess(D.P[i])
            if i in place:
                out[D.readings[i]] = layer.crossed(place[i], v)
            elif i in te:
                out[D.readings[i]] = layer(v)
        return out

    frozen = closed(D.f)
    V, inner, final, home, choice, (seen, left, q, zero, miss_of) = whole(D, f, tr, te, y, device)
    told = 1 - miss_of([left[i] for i in seen], [frozen[D.readings[i]][D.ok[D.readings[i]]] for i in seen], [q[i] for i in seen]) / zero
    say(f"fold {f}: the same share for the closed last layer of the method: SBP {told[0]:.3f}, DBP {told[1]:.3f}")
    now, before, n, tasks = personal(D, f, np.r_[tr, te], home, inner, final, y, V, device)
    say(f"fold {f}, B: {tasks} personal trainings for each network and learning rate done")
    del inner, final
    Z, count = followed(D, layer, guess, tr, te, device)
    say(f"fold {f}, C: done; updates per person: median {np.median(count[np.r_[tr, te]]):.0f}, none for {np.mean(count[np.r_[tr, te]] == 0):.0%}")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"fold_{f}.npz", train=tr, test=te, frozen=frozen, A=V.mean(1), now=now, before=before, n=n, C=np.stack([closed(z) for z in Z]), updates=count, choice=np.array(choice, float), told=told)


def work(folds, card):
    device = f"cuda:{card}" if card >= 0 else "cpu"
    if card < 0:
        torch.set_num_threads(int(os.environ.get("EXP2_CORES", os.cpu_count())))
    D = Data(os.environ.get("EXP2_DEV") or glob.glob("/kaggle/input/**/exp2_worn/dev.npz", recursive=True)[0], os.environ.get("EXP2_MORE") or glob.glob("/kaggle/input/**/exp2_worn_more/more.npz", recursive=True)[0],
             device, os.environ.get("EXP2_MODELS"))
    say(f"{device} {torch.cuda.get_device_name(card) if card >= 0 else ''}: {len(D.P)} people, {D.base[-1]} readings, {D.ok.sum()} readable, {len(D.x)} windows; largest difference from the saved features {D.same:.1e} of their spread")
    for f in folds:
        one_fold(D, f, device)


if __name__ == "__main__":
    print(WHAT + "\n", flush=True)
    folds = [int(v) for v in os.environ.get("EXP2_FOLDS", "0,1,2,3,4").split(",")]
    cards = len([p for p in glob.glob("/dev/nvidia[0-9]*")]) if "EXP2_CPU" not in os.environ else 0                  # counted without touching the card, so that the processes can start
    if cards < 2:
        work(folds, cards - 1)
    else:
        many = [get_context("fork").Process(target=work, args=(folds[c::cards], c)) for c in range(cards)]
        for p in many:
            p.start()
        for p in many:
            p.join()
        if any(p.exitcode for p in many):
            raise SystemExit("one of the two processes failed")
    say("DONE")
