"""Checks of scripts/lib/exp2method.py on artificial people: python exp2/tests/test_method.py

1 the schedule does what the table in section 6 of the plan says | 2 the new code gives the same estimates as the code of steps I to O | 3 nothing later than a moment can change
its estimate, and a withheld reading never changes anything | 4 start level and last layer find what was put in | 5 on people who follow the model it beats the simple rules."""
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(CODE / "lib"))
import exp2lib as X  # noqa: E402
import exp2method as M  # noqa: E402
from fake_day import people  # noqa: E402

torch, rng = X.torch, np.random.default_rng(1)

# ------------------------------------------------------------------ 1. the schedule
h = lambda a: np.array(a, float) * 60                                # hours -> minutes
clock = np.array([10, 13, 13.5, 14, 14.5, 17.9, 18, 21.9, 22.1, 23, 3, 6, 7.9, 8.1, 8.6, 12.2])
t = h([10, 13, 13.5, 14, 14.5, 17.9, 18, 21.9, 22.1, 23, 27, 30, 31.9, 32.1, 32.6, 36.2])
teach, judge = M.schedule("Aurora-BP", t, clock, np.arange(16) > 0)
assert list(np.flatnonzero(teach)) == [0, 3, 6, 13, 15], np.flatnonzero(teach)      # 10:00 visit, 14:00, 18:00, (21:54 is only 3.9 h later, 22:06 is night), 8:06, 12:12
assert not judge[0] and judge[1:].all()
for k in (0, 1, 2, 3, 5):
    a, b = M.schedule("Aurora-BP", t, clock, np.arange(16) > 0, first=k)
    assert list(np.flatnonzero(a)) == list(range(k)) and list(np.flatnonzero(b)) == list(range(5, 16)) and not (a & b).any()
a, b = M.schedule("Boston", np.arange(0, 1200, 25.))
assert list(np.flatnonzero(a)) == list(range(0, 39, 3)) and b.sum() == 38 and not b[0]                                    # 75 minutes is the first time at least 60; 960 minutes are the end
a, b = M.schedule("Seoul", np.arange(0, 60, 2.5))
assert list(np.flatnonzero(a)) == [0, 6, 12, 18] and b[1:].all()
for _ in range(300):
    n = int(rng.integers(9, 45))
    t = np.cumsum(np.r_[rng.uniform(0, 60), rng.choice([30, 30, 30, 60, 90, 200], n - 1) + rng.normal(0, 2, n - 1)])
    c, home = (9 + t / 60) % 24, np.arange(n) > 0
    teach, judge = M.schedule("Aurora-BP", t, c, home)
    last = 0
    for i in range(1, n):
        due = t[i] - t[last] >= 240 - 1e-6 and 8 <= c[i] <= 22
        assert teach[i] == due
        last = i if due else last
    assert teach[0] and (judge == home).all()
y = np.array([[120, 80], [59, 40], [221, 90], [120, 29], [120, 131], [100, 91], [60, 30], [220, 130.]])
assert list(M.valid(y)) == [True, False, False, False, False, False, True, True]
print("1. schedule: as in the plan")

# ------------------------------------------------------------------ 2. the same estimates as before
src = (CODE / "19_range_and_low.py").read_text()
old = {"X": X, "np": np, "torch": torch, "__name__": "old"}
exec("KEEP = " + src.split("\nKEEP = ")[1].split("\nclass Model")[0], old)                                       # add_keep, answer, floor
exec("def few(" + src.split("\ndef few(")[1].split("\n# ---")[0], old)
th = torch.tensor([1., -2., *np.log([9., 9, 8.5, 25, 300]), .67, .53, *np.log([8.5, 5, 21, 3, 6])], dtype=X.D64)
ty, _ = X.make_types(th, (.25, 1.))
worst = 0.
for _ in range(20):
    n = int(rng.integers(8, 30))
    t, y, m = np.cumsum(rng.uniform(5, 90, n)), rng.normal(0, 15, n), rng.normal(0, 15, n)
    t -= t[0]
    m[rng.random(n) < .2] = np.nan
    for k in (0, 1, 2, 5):
        a, b = old["few"](ty, th, t, y, m, k), M.moments(ty, th, t, y, m, np.arange(n) < k)
        assert (np.minimum(np.arange(n), k) == b["n"]).all()
        lo = max(k, 1)
        for f in ("Q", "V"):
            u, v = a[f][:, lo:], b[f][:, lo:]
            if k == 0 and f == "V":
                u, v = u[:108], v[:108]                              # without any own reading the keep experts have no weight; their doubt was a dummy
            worst = max(worst, np.abs(u - v).max())
        worst = max(worst, np.abs(a["G"] - b["G"]).max(initial=0), np.abs(a["S"] - b["S"]).max(initial=0))
    r = X.spaced(t, 100)
    teach = np.isin(np.arange(n), r)
    for i in range(1, n):                                            # step I to O with a schedule: only the network's values at own readings and now
        v = np.where(teach & (t < t[i]), m, np.nan)
        v[i] = m[i]
        s = r[r < i]
        a = old["add_keep"](X.entry(ty, t[s], y[s], m[s], t[[i]], m[[i]], y[[i]]), th, t[s], y[s], t[[i]])
        b = M.moments(ty, th, t[:i + 1], y[:i + 1], v[:i + 1], teach[:i + 1] & (np.arange(i + 1) < i))
        worst = max(worst, np.abs(a["Q"][:, 0] - b["Q"][:, i]).max(), np.abs(a["V"][:, 0] - b["V"][:, i]).max(), np.abs(a["G"] - b["G"]).max(), np.abs(a["S"] - b["S"]).max())
assert worst < 1e-8, worst
print(f"2. same estimates as steps I to O: largest difference {worst:.0e}")

# ------------------------------------------------------------------ artificial people with a day
P = people(120, np.random.default_rng(7))
train, test = P[:80], P[80:]
start = M.Start(train, [d["y"] for d in train])
g = [M.Start(train, [d["F"] for d in train])]
free = lambda d: (d["y"] - start(d), d["F"] - g[0](d))

# ------------------------------------------------------------------ 3. no look ahead, and withheld readings stay withheld
seqs = [(d["t"], (d["y"] - start(d))[:, 0], d["F"][:, 0] - g[0](d)[:, 0]) for d in train[:20]]
model = M.Model(seqs, th, steps=60)
for d in test[:12]:
    y, m, n = (d["y"] - start(d))[:, 0], d["F"][:, 0] - g[0](d)[:, 0], len(d["t"])
    for first in (None, 0, 1, 3):
        teach, _ = M.schedule("Aurora-BP", d["t"], d["clock"], d["home"], first)
        c, w, k = model.run(d["t"], y, m, teach)
        for i in rng.integers(1, n, 4):
            a, b, q = model.run(d["t"][:i + 1], y[:i + 1], m[:i + 1], teach[:i + 1])
            assert np.abs(a - c[:i + 1]).max() < 1e-9 and np.abs(b - w[:i + 1]).max() < 1e-9 and (q == k[:i + 1]).all()
        z = np.where(teach, y, rng.normal(0, 1e3, n))
        a, b, _ = model.run(d["t"], z, m, teach)
        assert (a == c).all() and (b == w).all()
        r = M.simple(np.where(teach, y, 1e9), teach, start.time(d)[:, 0])
        assert np.abs(np.nan_to_num(r)).max() < 1e6 and (np.isfinite(r) == (k > 0)).all()
print("3. no look ahead; a withheld reading changes nothing")

# ------------------------------------------------------------------ 4. what was put in is found again
slope = start.gamma[:, 0] / start.sd
top = np.argmax(M.clock_terms(np.arange(0, 24, .1), np.ones(240)) @ start.beta[:, 0]) / 10
print(f"4. put in / found: age .30 / {slope[0]:.2f}, woman -4 / {slope[1]:.1f}, body mass .50 / {slope[2]:.2f}, known high pressure 8 / {slope[3]:.1f}; highest at 15 h / {top:.0f} h; visit 0 / {start.beta[4, 0]:+.1f}")
assert abs(slope[0] - .3) < .15 and abs(top - 15) < 2 and abs(start.beta[4, 0]) < 2.5
Y, F = zip(*[(a[k], b[k]) for a, b, k in ((*free(d), np.isfinite(d["F"]).all(1)) for d in train)])
layer = M.LastLayer(Y, F, np.random.default_rng(3))
r = [np.corrcoef(layer(d["F"][k] - g[0](d)[k])[:, 0], d["true"][k, 0])[0, 1] for d in test for k in [np.isfinite(d["F"]).all(1)]]
print(f"   new last layer: explains {layer.told[0]:.0%} of the change in people left out; correlation inside a new person {np.mean(r):.2f}")
assert np.mean(r) > .5
i = 5
assert np.abs(layer.crossed(i, F[i]) - layer(F[i])).max() > 0

# ------------------------------------------------------------------ 5. whole method against the simple rules
val = [layer.crossed(k, d["F"] - g[0](d)) for k, d in enumerate(train)]
s2 = M.Start(train, val)
out = {}
for name, on in (("with signal", True), ("without signal", False)):
    vol = [(d["t"], (d["y"] - start(d))[:, 0], (v - s2(d))[:, 0] if on else np.full(len(d["t"]), np.nan)) for d, v in zip(train[:50], val)]
    model = M.Model(vol, th, zero=True)
    if not on:
        d = test[0]
        c, _, _ = model.run(d["t"], d["y"][:, 0], np.full(len(d["t"]), np.nan), np.zeros(len(d["t"]), bool))
        assert np.abs(c).max() < 1e-9                                # no own reading and no signal: the simple guess, nothing else
    e = []
    for d in test:
        teach, judge = M.schedule("Aurora-BP", d["t"], d["clock"], d["home"])
        v = (layer(d["F"] - g[0](d)) - s2(d))[:, 0] if on else np.full(len(d["t"]), np.nan)
        c, w, _ = model.run(d["t"], (d["y"] - start(d))[:, 0], v, teach)
        est = c + start(d)[:, 0]
        R = M.simple(d["y"][:, 0], teach, start.time(d)[:, 0])
        e.append([np.abs(x - d["y"][:, 0])[judge].mean() for x in (est, *R)] + [np.mean((np.abs(est - d["y"][:, 0]) <= w)[judge])])
    out[name] = np.mean(e, 0)
    print(f"5. {name}: model {out[name][0]:.2f}; " + ", ".join(f"{a} {b:.2f}" for a, b in zip(M.RULES, out[name][1:5])) + f"; 90% range holds {out[name][5]:.0%}")
assert out["with signal"][0] < out["without signal"][0] < out["without signal"][1:5].min()
who = np.repeat(np.arange(50), 20)
a, b = M.harm(np.random.default_rng(0).normal(0, 10, 1000), who, np.random.default_rng(1))
print(f"   harm by chance: seen {a:.0%}, expected from swapping {b:.0%}")
tab = [M.moments(ty, th, d["t"], d["y"][:, 0] - 120, np.full(len(d["t"]), np.nan), np.ones(len(d["t"]), bool)) for d in train[:20]]
pi0 = np.full(120, 1 / 120)
mu, pi = X.hospital(dict(enumerate(tab)), list(range(20)), np.zeros(2), pi0)
assert np.abs(M.shares(tab, mu, pi0) - pi).max() < 1e-12             # the same shares as the code of steps D to O
F = M.learn_range(who, np.tile([0, 1, 2, 3, 5], 200), np.tile(np.arange(20) * 30., 50), np.abs(rng.normal(0, 1, 1000)) / 1.645 * 1.3)
print("   range 1.3 times too narrow, factor found:", np.round(F(np.array([0, 1, 2, 3, 5]), np.array([0, 60, 60, 60, 60.])), 2))
level = M.Level(train, [d["y"] for d in train], [d["F"] for d in train], start)
for d in test[:12]:
    v = level(d, d["F"])
    for i in rng.integers(1, len(v), 4):                             # the pulse up to now, nothing later, and no cuff reading of this person
        e = {k: (x if k == "answers" else x[:i + 1]) for k, x in d.items()}
        assert np.abs(level({**e, "y": np.full((i + 1, 2), np.nan)}, e["F"]) - v[:i + 1]).max() < 1e-9
print("   level from the pulse: only the pulse up to now, no cuff reading of the person")
for d in P:
    d["rate"] = 70 + 3 * d["F"][:, 1:2]
a = M.signal(M.SIGNALS[4], train, test, start, np.random.default_rng(8))
b = M.stacked([lambda d: np.c_[d["F"], d["rate"]]], train, test, start, np.random.default_rng(8))
assert max(np.nanmax(np.abs(u - v)) for x, y in zip(a, b) for u, v in zip(x, y)) < 1e-9 and all((np.isnan(u) == np.isnan(v)).all() for x, y in zip(a, b) for u, v in zip(x, y))
print("   several sources: with one source the same signal as before")
print("ALL PASSED")
