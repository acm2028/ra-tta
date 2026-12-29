"""Checks of 16_no_cuff.py on artificial people: with every reading allowed, `few` gives the same estimate as the method itself; later readings never change an estimate."""
import os
import re
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
os.environ.setdefault("EXP2_LIB", str(here.parent / "scripts" / "lib"))
src = (here.parent / "scripts" / "16_no_cuff.py").read_text()
env = {"__name__": "test"}
exec(compile(src[:src.index("ALONE = people(")], "16", "exec"), env)      # the functions only, no data and no run
X, torch, rng = env["X"], env["torch"], np.random.default_rng(5)
th = torch.tensor([120., 118., *np.log([12., 8., 10., 12., 90.]), .5, .5, *np.log([6., 5., 30., 2., 8.])], dtype=X.D64)


def person(n):
    t = np.r_[0, np.cumsum(rng.uniform(20, 90, n - 1))]
    y = 120 + rng.normal(0, 12) + np.cumsum(rng.normal(0, 5, n))
    m = np.where(rng.random(n) < .1, np.nan, 118 + .5 * (y - 120) + rng.normal(0, 6, n))
    return {"t": t, "y": np.stack([y, y * .6], 1), "m": np.stack([m, m * .6], 1)}


env["P"] = P = [person(rng.integers(8, 25)) for _ in range(12)]
mod = env["Model"](th, 0, np.arange(8), 0)
worst = 0
for d in P:
    t, y, m = d["t"], d["y"][:, 0], d["m"][:, 0]
    e = mod.table(d, 0)
    c0, h0 = env["answer"](e, env["weights"](e, mod.mu, mod.pi, mod.back), mod.mu, mod.noise2)
    f = env["few"](mod.ty, mod.th, t, y, m, len(t))
    c, h = env["answer"](f, env["weights"](f, mod.mu, mod.pi, mod.back), mod.mu, mod.noise2)
    worst = max(worst, np.abs(c[1:] - c0).max(), np.abs(h[1:] - h0).max())
    for k in (0, 1, 3):
        pi = mod.pi if k else np.where(mod.keep, 0, mod.pi) / mod.pi[~mod.keep].sum()
        a = env["few"](mod.ty, mod.th, t, y, m, k)
        y2, m2 = y.copy(), m.copy()
        y2[k:] += 50                                                  # readings that the person does not have
        b = env["few"](mod.ty, mod.th, t, y2, m, k)
        u, v = (env["answer"](z, env["weights"](z, mod.mu, pi, mod.back), mod.mu, mod.noise2)[0] for z in (a, b))
        assert np.allclose(u, v), "an unseen reading changed the estimate"
        m2[6:] += 30                                                  # the future of the signals
        w = env["answer"](z := env["few"](mod.ty, mod.th, t, y, m2, k), env["weights"](z, mod.mu, pi, mod.back), mod.mu, mod.noise2)[0]
        assert np.allclose(u[:6], w[:6]), "a later signal changed an earlier estimate"
print(f"largest difference to the method with every reading: {worst:.1e}")
assert worst < 1e-6
print("all checks passed")
