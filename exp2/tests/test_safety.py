"""The promise in the plan: in total log score the mixture never falls further behind the 'keep the last reading' experts than ln(10) + (n - 1) ln(1 / (1 - a)).
Checked on artificial people, also on nasty ones whose pressure is a random walk, for which keeping the reading is the best thing to do."""
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
CODE = HERE / "scripts" if (HERE / "scripts").is_dir() else HERE
sys.path.insert(0, str(CODE / "lib"))
import exp2lib as X  # noqa: E402

src = (CODE / "09_age_and_guard.py").read_text()
exec(src[src.index("KEEP = ["):src.index("# ------------------------------------------------------------------ boosting")])          # add_keep, weights, answer, floor
rng, th = np.random.default_rng(0), X.torch.tensor([114., 119, *np.log([9., 11, 8.5, 13, 104]), .67, .53, *np.log([8.5, 5, 21, 1.6, 7.2])], dtype=X.D64)
ty, lab = X.make_types(th, (.25, 1.))
K = len(lab)
keep = np.r_[np.zeros(K, bool), np.ones(len(KEEP), bool)]
pi = floor(np.r_[np.full(K, 1. / K), np.zeros(len(KEEP))] * .999999 + 1e-9, keep)
worst, gain = {}, []
for back in (0., .02, .05):
    worst[back] = np.inf
    for i in range(400):
        n = int(rng.integers(5, 40))
        t = np.cumsum(rng.uniform(5, 90, n))
        y = 120 + rng.normal(0, 15) + (np.cumsum(rng.normal(0, 6, n)) if i % 2 else rng.normal(0, 9, n))
        m = y + rng.normal(0, 25, n)
        d = X.entry(ty, t, y, m, t[1:], m[1:], y[1:])
        d = add_keep(d, th, t, y, t[1:])
        l = X.surprise(d, th[:2].numpy())
        w, mix, only = pi / pi.sum(), 0., np.logaddexp.reduce(np.log(pi[keep] / pi[keep].sum()) + l[keep].sum(1))
        for k in range(n):
            s = np.logaddexp.reduce(np.log(np.maximum(w, 1e-300)) + l[:, k])
            mix += s
            v = np.exp(np.log(np.maximum(w, 1e-300)) + l[:, k] - s)
            w = (1 - back) * v + back * pi / pi.sum()
        room = np.log(10) + (n - 1) * np.log(1 / (1 - back)) - (only - mix)              # how much of the allowance is left
        worst[back] = min(worst[back], room)
        gain.append(mix - only)
print("weight of the keep experts at the start:", round(float(pi[keep].sum() / pi.sum()), 3))
print("allowance left in the worst case (must be 0 or more):", {k: round(float(v), 3) for k, v in worst.items()}, "| mixture better than keeping in", f"{np.mean(np.array(gain) > 0):.0%} of 1,200 artificial people")
assert min(worst.values()) >= -1e-9
