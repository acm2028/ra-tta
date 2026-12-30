"""Artificial people who wear a sensor for a day. people() is used by test_method.py; run as a script it writes a development file in the format of 30_split_and_dev_data.py, to test
the scripts from 32 on: python fake_day.py FILE [people] [follow]. follow = how strongly the features follow pressure (0 = not at all)."""
import sys

import numpy as np


def people(n, r, follow=.6):
    """A day of pressure: level from the answers, a fall at night, slow and fast changes, a noisy cuff; features that follow the pressure with an own offset."""
    P, w = [], r.normal(0, 1, (12, 2)) * .5
    for _ in range(n):
        k = int(r.integers(20, 40))
        t = np.r_[0, 90 + np.cumsum(np.r_[0, np.where(r.random(k - 1) < .7, 30., 60.) + r.normal(0, 1, k - 1)])]
        clock, home = (r.uniform(9, 14) + t / 60) % 24, np.arange(k + 1) > 0
        a = np.array([r.uniform(20, 75), r.random() < .5, r.normal(28, 5), r.random() < .4, 0])
        a[4] = a[3] * (r.random() < .7)
        level = 105 + .3 * a[0] - 4 * a[1] + .5 * (a[2] - 28) + 8 * a[3] + r.normal(0, 9)
        s = np.zeros((k + 1, 2))
        for tau, sd in ((40, 6), (400, 5)):
            z = np.zeros((k + 1, 2)); z[0] = r.normal(0, sd, 2)
            for i in range(1, k + 1):
                q = np.exp(-(t[i] - t[i - 1]) / tau)
                z[i] = q * z[i - 1] + r.normal(0, sd * np.sqrt(1 - q * q), 2)
            s += z
        bp = np.c_[level + 6 * np.cos(2 * np.pi * (clock - 15) / 24) + s[:, 0], .6 * level + 3 * np.cos(2 * np.pi * (clock - 15) / 24) + .4 * s[:, 0] + .4 * s[:, 1]]
        y = bp + r.normal(0, [6, 4], bp.shape)
        F = follow * s @ w.T + r.normal(0, 3, 12) + r.normal(0, 3, (k + 1, 12))
        F[r.random(k + 1) < .1] = np.nan
        a[r.random(5) < .05] = np.nan
        P.append({"t": t, "clock": clock, "home": home, "y": y, "answers": a, "F": F, "true": bp})
    return P


def save(P, path, r):
    """Features, network value and pulse rate all follow pressure in their own way; four more readings of the first visit stand before the first own one."""
    R = {k: [] for k in ("person", "t", "clock", "phase", "name", "y", "wave", "windows", "net", "feature", "rate")}
    for i, d in enumerate(P):
        n, ok = len(d["t"]), np.isfinite(d["F"][:, 0])
        net = 100 + 8 * d["F"][:, [0]] + r.normal(0, 3, (n, 3))
        net = np.stack([net, 50 + .3 * net], 2)
        name = np.array(["Sitting arm lap"] + [f"measurement {k}" for k in range(1, n)])
        if i % 9 == 0:
            name[0] = "Sitting arm up"
        phase = np.where(d["home"], "ambulatory", "initial")
        more = ["Supine 1", "Supine 2", "Sitting arm down", "Standing arm down"]          # more readings of the visit, which the stream of the day must not use
        e = len(more)
        extra = np.array([0] * e + [*range(n)])
        stir = np.r_[np.ones(e), np.zeros(n)]
        for k, v in (("person", np.full(n + e, i)), ("t", np.r_[np.arange(e), d["t"] + 5]), ("clock", d["clock"][extra]), ("phase", phase[extra]), ("name", np.r_[more, name]),
                     ("y", d["y"][extra] + stir[:, None] * r.normal(0, 6, (n + e, 2))), ("wave", ok[extra]), ("windows", 2 * ok[extra]), ("net", net[extra]),
                     ("feature", d["F"][extra] + stir[:, None] * r.normal(0, 1, (n + e, d["F"].shape[1]))), ("rate", (70 + 3 * d["F"][:, 1] + r.normal(0, 2, n))[extra])):
            R[k].append(v)
    np.savez_compressed(path, **{k: np.concatenate(v) for k, v in R.items()}, answers=np.array([np.r_[d["answers"], np.zeros(4)] for d in P]), pid=np.array([f"o{i:03d}" for i in range(len(P))]))


if __name__ == "__main__":
    q = np.random.default_rng(11)
    save(people(int(sys.argv[2]) if len(sys.argv) > 2 else 60, q, float(sys.argv[3]) if len(sys.argv) > 3 else .6), sys.argv[1], q)
