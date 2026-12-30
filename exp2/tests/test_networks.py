"""Checks of 41_networks_for_the_last_rivals.py on artificial people: python test_networks.py FOLDER"""
import copy
import importlib.util
import os
import sys
from pathlib import Path

HERE, OUT = Path(__file__).resolve(), Path(sys.argv[1])
os.environ.update(EXP2_LIB=str(HERE.parents[1] / "scripts" / "lib"), EXP2_SMALL="3,2,4,16", EXP2_OUT=str(OUT / "networks"))
sys.path[:0] = [os.environ["EXP2_LIB"], str(HERE.parent), str(HERE.parents[2])]
import numpy as np  # noqa: E402

import fake_pulse  # noqa: E402
from ratta import tta  # noqa: E402  the update of experiment 1

spec = importlib.util.spec_from_file_location("s41", HERE.parents[1] / "scripts" / "41_networks_for_the_last_rivals.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
torch, nn, M = S.torch, S.nn, S.M
fake_pulse.write(OUT, 30)
load = lambda: S.Data(OUT / "dev.npz", OUT / "more.npz", "cpu", str(OUT))
D = load()
near = lambda a, b, tol: float(np.nanmax(np.abs(np.asarray(a) - np.asarray(b)))) < tol and (np.isnan(a) == np.isnan(b)).all()
assert D.same < 1e-4
print("   data: the same features as in the development file")

# 1. many networks at once give the same as torch's own modules, also in training mode
E = [copy.deepcopy(D.nets[s][0]) for s in range(3)]
q, s = S.split(S.stack([e.state_dict() for e in E]))
x = D.x[:3 * 16].view(3, 16, -1)
both = lambda x: torch.stack([torch.zeros_like(x), x], 1)
with torch.no_grad():
    assert near(S.network(q, s, x), torch.stack([e(both(v)) for e, v in zip(E, x)]), 1e-4)
    for e in E:
        for m in e.modules():
            if isinstance(m, nn.BatchNorm1d):
                m.train()
    assert near(S.network(q, s, x, own=True), torch.stack([e(both(v)) for e, v in zip(E, x)]), 1e-4)
assert all(near(v[k], e.state_dict()[a], 1e-5) for a, v in s.items() for k, e in enumerate(E))
print("   many networks at once: same features and same stored statistics as torch's modules")

# 2. the update without true readings is that of experiment 1
f = 0
tr, te, r = S.fold_people(D, f)
T = [D.P[i] for i in tr]
start = M.Start(T, [d["y"] for d in T])
y = {i: D.P[i]["y"] - start(D.P[i]) for i in np.r_[tr, te]}
get = lambda i: np.c_[D.f[D.readings[i]], D.rate[D.readings[i]]]
guess = M.Start(T, [get(i) for i in tr])
free = {i: get(i) - guess(D.P[i]) for i in tr}
ok = {i: np.isfinite(v).all(1) for i, v in free.items()}
layer = M.LastLayer([y[i][ok[i]] for i in tr], [free[i][ok[i]] for i in tr], r)
Z, count = S.followed(D, layer, guess, tr, te, "cpu")
windows = np.concatenate([np.arange(D.first[D.base[i]], D.first[D.base[i + 1]]) for i in tr])


class Old(nn.Module):
    """The model as experiment 1 expects it: network, adapter (here the identity) and last layer."""

    def __init__(self, seed):
        super().__init__()
        e, sd = D.nets[seed]
        self.encoder, self.adapter, self.head = copy.deepcopy(e), nn.Identity(), nn.Linear(16, 2)
        self.head.weight.data = torch.tensor(3 * layer.w[seed * 16:(seed + 1) * 16] / sd, dtype=torch.float32).T
        self.y_mean, self.y_sd = torch.zeros(2), torch.ones(2)

    def features(self, x):
        return self.adapter(self.encoder(x))


checked = 0
for i in list(te[:3]) + list(tr[:2]):
    a, b = D.first[D.base[i]], D.first[D.base[i + 1]]
    sch = tta.recording_schedule(D.level[a:b] == 2, D.reading[a:b], 16, 8)
    assert [(u["t"], list(u["buffer"])) for u in sch] == [(t, list(v)) for t, v in S.updates(D.level[a:b] == 2, D.reading[a:b])]
    for seed in range(2):
        m, z0 = Old(seed), D.z[torch.as_tensor(windows), seed].double()
        c = (z0 - z0.mean(0)).T @ (z0 - z0.mean(0)) / len(z0)
        lam, V = torch.linalg.eigh(c)
        ssa = {"mean": z0.mean(0).float(), "eigvals": lam.flip(0).clamp(min=0).float(), "eigvecs": V.flip(1).float()}
        for c, (lr, steps) in enumerate(S.TRIES_C):
            A, out = tta.Adapter(m, ssa, "ssa_a", lr, steps), []
            xs, ends = both(D.x[a:b]), [u["t"] for u in sch] + [b - a]
            with torch.no_grad():
                out.append(A.m.features(xs[:ends[0]]))
            for u, e in zip(sch, ends[1:]):
                A.update(xs[torch.as_tensor(u["buffer"])])
                with torch.no_grad():
                    out.append(A.m.features(xs[u["t"]:e]))
            new = D.by_reading(torch.cat(out), np.arange(a, b)).numpy()[D.readings[i]]
            assert near(Z[c][D.readings[i], seed * 16:(seed + 1) * 16], new, 3e-3 * np.nanstd(new)), (i, seed, c)
            checked += 1
moved = np.nanmean(np.abs(Z[5] - D.f)[np.concatenate([D.readings[i][-3:] for i in te])]) / np.nanstd(D.f)
print(f"   update without true readings: same features as the code of experiment 1 in {checked} cases (strongest try moves the features by {moved:.2f} of their spread)")

# 3. the whole network starts at the closed formula and learns more
V, inner, final, home, choice, (seen, left, share, zero, miss_of) = S.whole(D, f, tr, te, y, "cpu")
g = S.Group(D, 1, tr, y, np.random.default_rng(0), "cpu")
col = np.r_[16:32]
G2 = M.Start(T, [np.c_[D.f[D.readings[i]][:, col], D.rate[D.readings[i]] / 10] for i in tr])
fr = [(np.c_[D.f[D.readings[i]][:, col], D.rate[D.readings[i]] / 10] - G2(D.P[i]))[D.ok[D.readings[i]]] for i in tr]
L2 = M.LastLayer([y[i][D.ok[D.readings[i]]] for i in tr], fr, np.random.default_rng(0))
rr, v = g.tell(tr)
assert near(v, np.concatenate([a @ L2.w for a in fr]), .05)
print(f"   whole network: starts at the closed formula; choice (rate, usual mode, epochs, share SBP, DBP) {np.round(np.array(choice, float), 4)}")

# 4. personal training is the same as a plain loop for one person. In double precision: rounding alone moves the strongest try by 2% in single precision
single = torch.float32
torch.set_default_dtype(torch.float64)
torch.float32, D.x = torch.float64, D.x.double()
for g in [*final, *[v for k in inner for v in k]]:
    g.e.double()
    g.w.data, g.rate, g.off = g.w.data.double(), g.rate.double(), {}
    g.tensor = lambda v: torch.tensor(np.asarray(v), dtype=torch.float64)
now, told, n, many = S.personal(D, f, np.r_[tr, te], home, inner, final, y, V, "cpu")
i, plan = next((i, p) for p in S.PLANS for i in te if len([1 for o, _ in S.stages(D, i, y, p) if D.ok[D.readings[i][o]].sum() > 2]))
own, moments = [v for v in S.stages(D, i, y, plan) if D.ok[D.readings[i][v[0]]].sum() > 2][-1]
rd = D.readings[i]
o2 = own[D.ok[rd[own]]]
total, base = np.zeros((len(moments), 2)), np.zeros(2)
for seed in range(3):
    g = final[seed]
    e, w = copy.deepcopy(g.e), nn.Parameter(g.w.detach().clone())
    opt = torch.optim.Adam([*[v for k, v in e.named_parameters() if k != "proj.bias"], w], lr=S.TRIES_B[2])

    def value(k):
        a, b = D.windows(rd[[k]])
        z = e(both(D.x[torch.as_tensor(a)])).mean(0)
        return (torch.cat([z, torch.tensor([D.rate[rd[k], 0] / 10], dtype=torch.float64)]) - g.shift(i)[k]) @ w

    for _ in range(20):
        rest = torch.stack([torch.tensor(y[i][k] / g.size, dtype=torch.float64) - value(k) for k in o2])
        loss = ((rest - rest.mean(0)) ** 2).sum() / len(o2)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        total += np.array([value(k).numpy() * g.size if D.ok[rd[k]] else [np.nan] * 2 for k in moments]) / 3
        base += np.sum([value(k).numpy() * g.size for k in o2], 0) / 3
a = list(S.PLANS).index(plan)
t = len(S.TRIES_B) * len(S.MARKS) - 1
A = V.mean(1)
far = np.nanmean(np.abs(total - A[rd[moments]]))
assert near(now[a, t][rd[moments]], total, 1e-3) and near(told[a, t][rd[moments[0]]], base, 1e-3) and (n[a][rd[moments]] == len(own)).all(), (far, np.nanmax(np.abs(now[a, t][rd[moments]] - total)))
print(f"   personal training: same as a plain loop for one person ({len(o2)} own readings; the strongest try moves the values by {far:.1f} mmHg); {many} trainings")
torch.float32 = single
torch.set_default_dtype(torch.float32)
D = load()

# 5. nothing but the own readings of a tested person is used, and nothing from later
S.one_fold(D, f, "cpu")
first = dict(np.load(OUT / "networks/fold_0.npz"))
raw, more = dict(np.load(OUT / "dev.npz")), dict(np.load(OUT / "more.npz"))
late = {}
for i in te:
    d = D.P[i]
    teach = M.schedule("Aurora-BP", d["t"], d["clock"], d["home"])[0]
    raw["y"][d["row"][~teach & (np.arange(len(teach)) >= 3)]] += 40    # readings that the device never sees (the first three teach in the other plan)
    late[i] = len(teach) - 6
    raw["y"][d["row"][late[i]:]] += 25                                 # and everything of the last six readings, the pulse too
    more["x"][np.isin(more["reading"], d["row"][late[i]:])] *= -1
E = [torch.stack([torch.zeros(len(more["x"]), 1250), torch.tensor(more["x"].astype(np.float32))], 1)]
with torch.no_grad():
    z = torch.cat([e(E[0]) for e, _ in D.nets], 1).numpy()
c = np.bincount(more["reading"], minlength=len(raw["t"]))[:, None]
raw["feature"] = np.where(c > 0, np.stack([np.bincount(more["reading"], z[:, k], len(raw["t"])) for k in range(z.shape[1])], 1) / np.maximum(c, 1), np.nan).astype("f4")
np.savez(OUT / "dev2.npz", **raw); np.savez(OUT / "more2.npz", **more)
D2 = S.Data(OUT / "dev2.npz", OUT / "more2.npz", "cpu", str(OUT))
S.one_fold(D2, f, "cpu")
second = np.load(OUT / "networks/fold_0.npz")
early = np.concatenate([D.readings[i][:late[i]] for i in te])
for k in ("frozen", "A", "now", "before", "C"):
    a, b = (np.moveaxis(v[k], -2, 0)[early] for v in (first, second))
    assert near(a, b, 1e-3), k
train = np.concatenate([D.readings[i] for i in tr])
assert near(first["A"][train], second["A"][train], 1e-6)
print("   look ahead: other and later readings and later pulses of tested people change nothing before")
print("ALL PASSED")
