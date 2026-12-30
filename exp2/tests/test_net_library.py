"""Checks of lib/exp2net.py and 44_networks_all_repeats.py on artificial people: python test_net_library.py FOLDER. The library must give what the tested script 41 gives."""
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


def script(name):
    spec = importlib.util.spec_from_file_location(name, HERE.parents[1] / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S, B = script("41_networks_for_the_last_rivals"), script("44_networks_all_repeats")
N, M, torch, nn = B.N, S.M, S.torch, S.nn
N.EPOCHS, N.PATIENCE, N.PEOPLE, N.CHUNK = 3, 2, 4, 16
OUT.mkdir(parents=True, exist_ok=True)
fake_pulse.write(OUT, 30)
dev, more = str(OUT / "dev.npz"), str(OUT / "more.npz")
near = lambda a, b, tol: float(np.nanmax(np.abs(np.asarray(a) - np.asarray(b)))) < tol and (np.isnan(a) == np.isnan(b)).all()


def load(dev, more):
    P, nets = M.worn(dev), N.nets("cpu", str(OUT))
    return N.Data(P, dev, more, "cpu", nets), N.Data(N.at_rest(dev, P), dev, more, "cpu", nets)


D, R = load(dev, more)
old = S.Data(dev, more, "cpu", str(OUT))
assert max(D.same, R.same) < 1e-4 and near(D.f, old.f, 1e-5)

# 1. many networks at once
E = [copy.deepcopy(e) for e in D.nets]
q, s = N.split(N.stack([e.state_dict() for e in E]))
x, both = D.x[:48].view(3, 16, -1), lambda x: torch.stack([torch.zeros_like(x), x], 1)
with torch.no_grad():
    assert near(N.network(q, s, x), torch.stack([e(both(v)) for e, v in zip(E, x)]), 1e-4)
    for m in [m for e in E for m in e.modules() if isinstance(m, nn.BatchNorm1d)]:
        m.train()
    assert near(N.network(q, s, x, own=True), torch.stack([e(both(v)) for e, v in zip(E, x)]), 1e-4)
assert all(near(v[k], e.state_dict()[a], 1e-5) for a, v in s.items() for k, e in enumerate(E))
print("   many networks at once: same features and same stored statistics as torch's modules")

# 2. with the settings of script 41 the library trains the same networks (first repeat) and does the same personal training
f = 1
tr, te, _ = N.fold_people(D.P, 0, f)
a, b, _ = S.fold_people(old, f)
assert (tr == a).all() and (te == b).all()
start = M.Start([D.P[i] for i in tr], [D.P[i]["y"] for i in tr])
y = {i: D.P[i]["y"] - start(D.P[i]) for i in np.r_[tr, te]}
keep = N.TRIES_A
N.TRIES_A, S.TRIES_A, S.TRIES_B = S.TRIES_A[1:3], S.TRIES_A[1:3], N.TRIES_B
V, inner, final, home, choice, _ = N.whole(D, 0, f, tr, te, y, "cpu")
V2, inner2, final2, home2, choice2, _ = S.whole(old, f, tr, te, y, "cpu")
assert near(V, V2, 1e-3) and home == home2 and choice[:3] == choice2[:3]
one, two = N.personal(D, np.r_[tr, te], home, inner, final, y, V, "cpu"), S.personal(old, f, np.r_[tr, te], home2, inner2, final2, y, V2, "cpu")
gap = np.abs(one[0] - two[0])                                         # two ways to calculate the same: rounding grows a little with every step of the training
assert (np.isnan(one[0]) == np.isnan(two[0])).all() and np.nanmedian(gap) < 1e-3 and np.nanpercentile(gap, 99) < .05 and np.percentile(np.abs(one[1] - two[1]), 99) < .1 and (one[2] == two[2]).all()
print(f"   whole network and personal training: the same as script 41 (values up to {np.nanmax(np.abs(V - V2)):.1e} mmHg)")

# 3. the update without true readings, from the trained networks, against the code of experiment 1
C, count = N.followed(D, tr, te, home, inner, final, "cpu")


class Old(nn.Module):
    def __init__(self, g):
        super().__init__()
        self.encoder, self.adapter, self.head = copy.deepcopy(g.e), nn.Identity(), nn.Linear(16, 2)
        self.head.weight.data, self.y_mean, self.y_sd = g.w.detach()[:-1].T.clone(), torch.zeros(2), torch.ones(2)

    def features(self, x):
        return self.adapter(self.encoder(x))


checked = 0
for i in [te[0], te[1], tr[0], tr[-1]]:
    lo, hi = D.first[D.base[i]], D.first[D.base[i + 1]]
    sch, total = tta.recording_schedule(D.level[lo:hi] == 2, D.reading[lo:hi], 16, 8), np.zeros((len(N.TRIES_C), len(D.readings[i]), 2))
    for seed in range(3):
        g = final[seed] if i in te else inner[seed][home[i]]
        taught = tr if i in te else [k for k in tr if home[k] != home[i]]
        w = np.concatenate([np.arange(D.first[D.base[k]], D.first[D.base[k + 1]]) for k in taught])
        with torch.no_grad():
            z = g.look(w).double()
        lam, U = torch.linalg.eigh((z - z.mean(0)).T @ (z - z.mean(0)) / len(z))
        ssa = {"mean": z.mean(0).float(), "eigvals": lam.flip(0).clamp(min=0).float(), "eigvecs": U.flip(1).float()}
        for c, (lr, steps) in enumerate(N.TRIES_C):
            A, out, xs, ends = tta.Adapter(Old(g), ssa, "ssa_a", lr, steps), [], both(D.x[lo:hi]), [u["t"] for u in sch] + [hi - lo]
            with torch.no_grad():
                out.append(A.m.features(xs[:ends[0]]))
            for u, e in zip(sch, ends[1:]):
                A.update(xs[torch.as_tensor(u["buffer"])])
                with torch.no_grad():
                    out.append(A.m.features(xs[u["t"]:e]))
            z = D.by_reading(torch.cat(out), np.arange(lo, hi)).numpy()[D.readings[i]]
            v = (np.c_[z, D.rate[D.readings[i]] / 10] - g.guess(D.P[i])) @ g.w.detach().numpy() * g.size
            total[c] += np.where(D.ok[D.readings[i]][:, None], v, np.nan) / 3
    assert near(C[:, D.readings[i]], total, .05), (i, np.nanmax(np.abs(C[:, D.readings[i]] - total)))
    checked += 3 * len(N.TRIES_C)
print(f"   update without true readings from the trained networks: the same as the code of experiment 1 in {checked} cases; ten steps move the values by {np.nanmean(np.abs(C[2] - V.mean(1))):.2f} mmHg")

# 4. one whole fold: values at rest, features and last layers belong together; look ahead
N.TRIES_A = keep
B.OUT = OUT / "all"
B.one_fold(D, R, 2, f, "cpu")
Q = dict(np.load(OUT / "all/r2_f1.npz"))
tr, te = Q["train"], Q["test"]
for i, k in zip(np.r_[tr, te], Q["net"]):
    assert near((Q["Z"][D.readings[i]] @ Q["W"][k])[D.ok[D.readings[i]]], Q["A"][D.readings[i]][D.ok[D.readings[i]]], 1e-3)
same = [(D.at[r], R.at[r]) for r in np.flatnonzero((D.at >= 0) & (R.at >= 0)) if D.ok[D.at[r]] and (np.searchsorted(D.base, D.at[r], side="right") - 1) in np.r_[tr, te]]
assert len(same) > 15 and near(Q["A"][[v[0] for v in same]], Q["rest"][[v[1] for v in same]], 1e-3)
print(f"   features times last layer give the values; the first own reading has the same value in the stream and among the readings at rest ({len(same)} people)")
raw, m2, late = dict(np.load(dev)), dict(np.load(more)), {}
for i in te:
    d = D.P[i]
    teach = M.schedule("Aurora-BP", d["t"], d["clock"], d["home"])[0]
    raw["y"][d["row"][~teach & (np.arange(len(teach)) >= 3)]] += 40
    late[i] = len(teach) - 6
    raw["y"][d["row"][late[i]:]] += 25
    raw["y"][(raw["person"] == d["id"]) & (raw["phase"] == "return")] -= 30
    m2["x"][np.isin(m2["reading"], d["row"][late[i]:])] *= -1
with torch.no_grad():
    z = torch.cat([e(both(torch.tensor(m2["x"].astype(np.float32)))) for e in D.nets], 1).numpy()
c = np.bincount(m2["reading"], minlength=len(raw["t"]))[:, None]
raw["feature"] = np.where(c > 0, np.stack([np.bincount(m2["reading"], z[:, k], len(raw["t"])) for k in range(z.shape[1])], 1) / np.maximum(c, 1), np.nan).astype("f4")
np.savez(OUT / "dev2.npz", **raw); np.savez(OUT / "more2.npz", **m2)
B.one_fold(*load(str(OUT / "dev2.npz"), str(OUT / "more2.npz")), 2, f, "cpu")
P2 = np.load(OUT / "all/r2_f1.npz")
early = np.concatenate([D.readings[i][:late[i]] for i in te])
for k in ("A", "Z", "now", "before", "C"):
    a, b = (np.moveaxis(v[k], -2, 0)[early] for v in (Q, P2))
    assert near(a, b, 1e-3), k
assert near(Q["rest"], P2["rest"], 1e-3) and near(Q["A"][np.concatenate([D.readings[i] for i in tr])], P2["A"][np.concatenate([D.readings[i] for i in tr])], 1e-6)
print("   look ahead: other and later readings and later pulses of tested people change nothing before")
print("ALL PASSED")
