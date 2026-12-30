"""Experiment 2: training of the whole network on a worn sensor, personal training, and the update without true readings, for the scripts from number 44 on. Built on exp2lib.py and exp2method.py.
The functions are those of 41_networks_for_the_last_rivals.py, with two additions: any list of readings can be looked at (also those at rest), and the update without true readings starts from the
trained networks."""
import copy

import numpy as np

import exp2lib as X
import exp2method as M

torch, nn, F = X.torch, X.nn, X.F
PARTS, SEEDS, EPOCHS, PATIENCE, PEOPLE, CHUNK = 4, 3, 40, 8, 8, 48
TRIES_A = [(1e-4, False), (3e-4, False)]                             # learning rate; usual training mode or fixed statistics
TRIES_B, MARKS = (1e-5, 3e-5, 1e-4), (5, 20)
TRIES_C, BATCH, EVERY, SHARE = [(3e-4, n) for n in (1, 3, 10)], 16, 8, .95
PLANS = {"schedule": None, "3 at the start": 3}


# ------------------------------------------------------------------ many copies of one network at once: every person has own weights (first dimension)
def network(q, s, x, own=False):
    """Features (people, windows, latent) of PPG windows x (people, windows, samples). q: weights, s: stored statistics of the normalization layers, both with the person first.
    own=True is the training mode of these layers: statistics of the person's batch are used, and stored with weight 0.1, as torch does it."""
    P, N, L = x.shape
    h = torch.stack([torch.zeros_like(x), x], 1)                     # people, channels, windows, samples; the ECG channel is 0

    def conv(h, k, stride, pad):
        u = F.pad(h, (pad, pad)).unfold(-1, q[k].shape[-1], stride)  # people, channels, windows, places, kernel
        n = u.shape[3]
        return torch.bmm(q[k].flatten(2), u.permute(0, 1, 4, 2, 3).reshape(P, -1, N * n)).view(P, -1, N, n)

    def norm(h, k):
        if own:
            m, v, n = h.mean((2, 3)), h.var((2, 3), unbiased=False), h.shape[2] * h.shape[3]
            with torch.no_grad():
                s[k + ".running_mean"].mul_(.9).add_(.1 * m)
                s[k + ".running_var"].mul_(.9).add_(.1 * v * n / (n - 1))
        else:
            m, v = s[k + ".running_mean"], s[k + ".running_var"]
        a = q[k + ".weight"] / (v + 1e-5).sqrt()
        return h * a[..., None, None] + (q[k + ".bias"] - m * a)[..., None, None]

    h, b = conv(h, "stem.weight", 2, 7), 0
    while f"blocks.{b}.c1.weight" in q:
        u, half = F.relu(norm(h, f"blocks.{b}.b1")), q[f"blocks.{b}.c1.weight"].shape[-1] // 2
        g = F.relu(norm(conv(u, f"blocks.{b}.c1.weight", 2, half), f"blocks.{b}.b2"))
        h, b = conv(u, f"blocks.{b}.skip.weight", 2, 0) + conv(g, f"blocks.{b}.c2.weight", 1, half), b + 1
    h = F.relu(norm(h, "norm"))
    return torch.bmm(q["proj.weight"], torch.cat([h.mean(-1), h.amax(-1)], 1)).transpose(1, 2) + q["proj.bias"][:, None]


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
def nets(device, models=None):
    """The three surgery networks of experiment 1."""
    many = [X.load(s, models) if models else X.load(s) for s in range(SEEDS)]
    return [e.to(device) for e, *_ in many]


def at_rest(path, P, names=("Sitting arm down", "Sitting arm lap", "Sitting arm up", "Supine 1", "Supine 2")):
    """The sitting and lying readings of both study visits (names=None: every reading of the visits), for the same people in the same order as P."""
    D, out = np.load(path), []
    for d in P:
        k = np.flatnonzero((D["person"] == d["id"]) & (True if names is None else np.isin(D["name"], names)) & (D["phase"] != "ambulatory"))
        k = k[np.argsort(D["t"][k], kind="stable")]
        out.append({"id": d["id"], "row": k, "t": D["t"][k], "clock": D["clock"][k], "home": np.zeros(len(k), bool), "y": D["y"][k].astype(float), "answers": d["answers"], "F": D["feature"][k].astype(float),
                    "rate": D["rate"][k].astype(float)[:, None]})
    return out


class Data:
    """Pulse windows and frozen features for a list of people, each with the rows of the readings in the development file."""

    def __init__(self, P, dev, more, device, nets):
        self.P, W = P, np.load(more)
        n = np.array([len(d["t"]) for d in P])
        self.base, self.at = np.r_[0, np.cumsum(n)], np.full(len(np.load(dev)["t"]), -1)
        for i, d in enumerate(P):
            self.at[d["row"]] = self.base[i] + np.arange(n[i])
        o = np.argsort(self.at[W["reading"]], kind="stable")
        o = o[self.at[W["reading"]][o] >= 0]                           # windows of these readings, in the order of people and time
        self.x, self.reading, self.level = torch.tensor(W["x"][o].astype(np.float32), device=device), self.at[W["reading"]][o], W["level"][o]
        self.first = np.searchsorted(self.reading, np.arange(self.base[-1] + 1))                                     # windows of reading r: first[r] to first[r + 1]
        self.nets = nets
        with torch.no_grad():
            self.z = torch.stack([self.look(e, self.x) for e in nets], 1)                                            # windows, seeds, latent: the frozen features
        self.f = self.by_reading(self.z.flatten(1), np.arange(len(self.reading))).cpu().numpy().astype(float)
        self.rate = np.concatenate([d["rate"] for d in P])
        self.ok = np.isfinite(self.f[:, 0]) & np.isfinite(self.rate[:, 0])
        old = np.concatenate([d["F"] for d in P])
        assert (np.isfinite(old[:, 0]) == np.isfinite(self.f[:, 0])).all()
        self.same = np.nanmax(np.abs(old - self.f)) / np.nanstd(old)
        self.readings = [np.arange(self.base[i], self.base[i + 1]) for i in range(len(P))]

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
        self.e, self.w = copy.deepcopy(D.nets[seed]), nn.Parameter(tensor(layer.w / self.size))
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

    def on(self, D):
        """The same network, looking at other readings of the same people."""
        g = copy.copy(self)
        g.D, g.off, g.lists, g.rate = D, {}, {}, self.tensor(np.nan_to_num(D.rate) / 10)
        return g

    @torch.no_grad()
    def features(self, people):
        """For every readable reading: features and pulse rate, freed from questions and clock. With layer() they give the values of tell()."""
        people = [i for i in people if len(self.place(i)[0])]
        r = np.concatenate([self.place(i)[0] for i in people])
        n = np.cumsum([0] + [len(self.place(i)[0]) for i in people])
        w, k = np.concatenate([self.place(i)[1] for i in people]), np.concatenate([self.place(i)[2] + a for i, a in zip(people, n)])
        m = self.D.by_reading(torch.cat([self.look(v) for v in np.array_split(w, max(1, len(w) // 2048))]), None, len(r), k)
        g = torch.cat([self.shift(i)[self.D.ok[self.D.readings[i]]] for i in people])
        return r, (torch.cat([m, self.rate[r]], 1) - g).cpu().numpy()

    def layer(self):
        return (self.w.detach() * self.unit).cpu().numpy()

    def state(self):
        return {**{k: v.detach().clone() for k, v in self.e.state_dict().items() if "num_batches" not in k}, "w": self.w.detach().clone()}

    def back(self, s):
        self.e.load_state_dict({k: v for k, v in s.items() if k != "w"}, strict=False)
        self.w.data.copy_(s["w"])


def whole(D, rep, f, tr, te, y, device, say=print):
    """The value of A for everybody in this fold (reading, seed, 2), and the networks: per seed one for each part of the training people and one for the others."""
    part = np.random.default_rng([20261230, rep, f, 41]).permutation(np.arange(len(tr)) % PARTS)
    inside = lambda k: (tr[part != k], tr[part == k])
    miss_of = lambda Y, V, q: sum((((a - b) - c * (a - b).mean(0)) ** 2).sum(0) for a, b, c in zip(Y, V, q))
    seen = [i for i in tr if D.ok[D.readings[i]].sum() > 1]
    left = {i: y[i][D.ok[D.readings[i]]] for i in seen}
    q = dict(zip(seen, counted([left[i] for i in seen])))
    zero = sum(((left[i] - q[i] * left[i].mean(0)) ** 2).sum(0) for i in seen)

    def group(seed, who, k):
        return Group(D, seed, who, y, np.random.default_rng([20261230, rep, f, seed, k]), device)

    def run(seed, lr, usual, epochs, stop):
        """Four networks side by side, each without one part; after every epoch they are judged together on the parts they have not seen."""
        torch.manual_seed(100000 * rep + 1000 * f + seed)
        G, rng, curve, best = [group(seed, inside(k)[0], k) for k in range(PARTS)], np.random.default_rng([20261230, rep, f, seed, 7]), [], None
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
        say(f"repeat {rep}, fold {f}, A: learning rate {lr:g}, {'usual training mode' if usual else 'fixed statistics'}: best after {best[1]} epochs, error left {best[0]:.4f} (closed formula {curve[0]:.4f}, after {len(curve) - 1} epochs {curve[-1]:.4f})")
        if choice is None or best[0] < choice[0]:
            choice, first = (best[0], lr, usual, best[1]), G
    _, lr, usual, epochs = choice
    inner = [first] + [run(seed, lr, usual, epochs, False)[1] for seed in range(1, SEEDS)]
    final = []
    for seed in range(SEEDS):
        torch.manual_seed(100000 * rep + 1000 * f + 10 + seed)
        g, rng = group(seed, tr, 9), np.random.default_rng([20261230, rep, f, seed, 8])
        opt = torch.optim.Adam([*g.e.parameters(), g.w], lr=lr)
        for _ in range(epochs):
            g.epoch(opt, rng, usual)
        final.append(g)
    V = np.full((D.base[-1], SEEDS, 2), np.nan)
    for seed in range(SEEDS):
        for k in range(PARTS):
            r, v = inner[seed][k].tell(inside(k)[1])
            V[r, seed] = v
        if len(te):                                                  # nobody is tested when the final networks learn from all development people
            r, v = final[seed].tell(te)
            V[r, seed] = v
    m = V.mean(1)
    told = 1 - miss_of([left[i] for i in seen], [m[D.readings[i]][D.ok[D.readings[i]]] for i in seen], [q[i] for i in seen]) / zero
    say(f"repeat {rep}, fold {f}, A: chosen {lr:g}, {'usual training mode' if usual else 'fixed statistics'}, {epochs} epochs; share explained in training people who were left out, three networks together: SBP {told[0]:.3f}, DBP {told[1]:.3f}")
    return V, inner, final, dict(zip(tr, part)), (lr, usual, epochs, *told), (seen, left, q, zero, miss_of)


def pack(g):
    """Everything that a trained network needs to speak for new people: weights, what questions and clock say of its features, and the unit of its values."""
    return {"state": {k: v.cpu() for k, v in g.state().items()}, "guess": {k: np.asarray(getattr(g.guess, k)) for k in ("beta", "at", "sd", "gamma", "mean")}, "size": np.asarray(g.size)}


def unpack(p, D, seed, device):
    """The network of pack(), looking at the readings of D."""
    g = object.__new__(Group)
    g.tensor = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32, device=device)
    g.D, g.dev, g.size, g.unit, g.off, g.lists, g.guess = D, device, p["size"], g.tensor(p["size"]), {}, {}, object.__new__(M.Start)
    for k, v in p["guess"].items():
        setattr(g.guess, k, v)
    g.rate, g.e, g.w = g.tensor(np.nan_to_num(D.rate) / 10), copy.deepcopy(D.nets[seed]), nn.Parameter(p["state"]["w"].to(device))
    g.back({k: v.to(device) for k, v in p["state"].items()})
    g.e.eval()
    return g


# ------------------------------------------------------------------ B: personal training on the own readings
def stages(D, i, y, plan):
    """For one person: after every own reading, which own readings are known and which later moments use them."""
    d = D.P[i]
    teach, judge = M.schedule("Aurora-BP", d["t"], d["clock"], d["home"], PLANS[plan])
    own = np.flatnonzero(teach)
    many = np.array([(own < k).sum() for k in range(len(teach))])
    return [(own[:n], np.flatnonzero((many == n) & judge)) for n in range(1, len(own) + 1) if ((many == n) & judge).any()]


def personal(D, who, home, inner, final, y, V, device):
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


# ------------------------------------------------------------------ C: update without true readings, starting from the trained networks
def followed(D, tr, te, home, inner, final, device):
    """Values (try, reading, 2) of networks that follow the pulse of each person, mean over the three networks, and how many updates each person got. As in experiment 1: the weights of the
    normalization layers move until the features of the person are spread like those of the people who taught this network. The cuff readings are not an input of this function."""
    span = lambda i: (D.first[D.base[i]], D.first[D.base[i + 1]])
    V, plan = np.zeros((len(TRIES_C), D.base[-1], 2)), {i: updates(D.level[slice(*span(i))] == 2, D.reading[slice(*span(i))]) for i in np.r_[tr, te]}
    look = lambda g, w: torch.cat([g.look(v) for v in np.array_split(w, max(1, len(w) // 2048))])
    for seed in range(SEEDS):
        for part in range(PARTS + 1):
            g = final[seed] if part == PARTS else inner[seed][part]
            taught = tr if part == PARTS else [i for i in tr if home[i] != part]
            people = [i for i in (te if part == PARTS else tr) if (part == PARTS or home[i] == part) and len(g.place(i)[0])]
            state = g.state()
            w = state.pop("w")
            q0, s0 = split(state)
            moving = [k for k in q0 if k.endswith((".weight", ".bias")) and k.rsplit(".", 1)[0] + ".running_mean" in s0]
            with torch.no_grad():
                S = spread(look(g, np.concatenate([np.arange(*span(i)) for i in taught])))
                weight = 1 + (w[:-1].T @ S[1]).abs().sum(0)
                mine = np.concatenate([np.arange(*span(i)) for i in people])
                still = torch.zeros(len(D.x), w.shape[0] - 1, device=device)
                still[torch.as_tensor(mine, device=device)] = look(g, mine)
            jobs = sorted([(*span(i), plan[i]) for i in people if plan[i]], key=lambda j: len(j[2]))
            for c, (lr, steps) in enumerate(TRIES_C):
                z = still.clone()
                for k in range(0, len(jobs), 2 * CHUNK):
                    J = jobs[k:k + 2 * CHUNK]
                    q, s = {a: v.expand(len(J), *v.shape).clone() for a, v in q0.items()}, {a: v.expand(len(J), *v.shape).clone() for a, v in s0.items()}
                    for u in range(max(len(j[2]) for j in J)):
                        on = [m for m, j in enumerate(J) if len(j[2]) > u]
                        at = torch.tensor(on, device=device)
                        qu, su = {a: v[at].clone() for a, v in q.items()}, {a: v[at].clone() for a, v in s.items()}
                        for a in moving:
                            qu[a].requires_grad_(True)
                        opt = torch.optim.Adam([qu[a] for a in moving], lr=lr)
                        x = torch.stack([D.x[torch.as_tensor(J[m][0] + J[m][2][u][1], device=device)] for m in on])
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
                            later = [np.arange(J[m][0] + J[m][2][u][0], J[m][0] + J[m][2][u + 1][0] if u + 1 < len(J[m][2]) else J[m][1]) for m in on]        # in force until the next update
                            x = torch.zeros(len(on), max(len(v) for v in later), D.x.shape[1], device=device)
                            for a, v in enumerate(later):
                                x[a, :len(v)] = D.x[torch.as_tensor(v, device=device)]
                            out = network(qu, su, x)
                            for a, v in enumerate(later):
                                z[torch.as_tensor(v, device=device)] = out[a, :len(v)]
                with torch.no_grad():
                    v, r, _ = g.value(z[torch.as_tensor(np.concatenate([g.place(i)[1] for i in people]), device=device)], people)
                    V[c][r] += (v * g.unit).cpu().numpy() / SEEDS
    V[:, ~D.ok] = np.nan
    return V, np.array([len(plan[i]) for i in np.r_[tr, te]])


# ------------------------------------------------------------------ who teaches and who is tested, as in every script on the worn sensor
def fold_people(P, rep, f, folds=5):
    """Training people in drawn order (the first 50 are the volunteers), the tested people, and the random numbers that follow."""
    fold = np.random.default_rng([20261230, rep]).permutation(np.arange(len(P)) % folds)
    r = np.random.default_rng([20261230, rep, f])
    return r.permutation(np.flatnonzero(fold != f)), np.array([i for i in np.flatnonzero(fold == f) if P[i]["home"].sum() >= 8]), r
