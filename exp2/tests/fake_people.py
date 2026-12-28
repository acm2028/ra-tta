"""Artificial people for 06_pilot_adaptive_trust.py, drawn from known numbers: python fake_people.py surgery|icu path n"""
import sys

import numpy as np

kind, path, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
rng = np.random.default_rng({"surgery": 5, "icu": 6}[kind])
step, long, mean, between, fast, slow, follow, miss = {"surgery": (1, (90, 320), 112, 9, 9, 13, .6, .1), "icu": (100 / 60, (290, 300), 124, 17, 3, 5, .3, .0)}[kind]


def wander(T, sd, tau):
    a, x = np.exp(-step / tau), np.zeros(T)
    x[0] = rng.normal(0, sd)
    for t in range(1, T):
        x[t] = a * x[t - 1] + rng.normal(0, sd * np.sqrt(1 - a * a))
    return x


Y, P, L = [], [], []
for _ in range(n):
    T, v = int(rng.integers(*long)), np.exp(rng.normal(0, .35))
    A, D = rng.normal(0, between), wander(T, fast * v, 10) + wander(T, slow * v, 90)
    s = mean + A + D
    y = np.stack([s + rng.normal(0, 1, T), .6 * s + wander(T, 2, 30)], 1)
    y[rng.random(T) < miss] = np.nan
    net = 116 + .3 * A + follow * D + rng.normal(0, 7) + wander(T, 5, 30)
    P.append(np.stack([np.stack([net + rng.normal(0, 2, T), 66 + .5 * (net - 116) + rng.normal(0, 1, T)], 1) for _ in range(3)], 1))
    Y.append(y); L.append(T)
np.savez(path, Y=np.concatenate(Y).astype("f4"), P=np.concatenate(P).astype("f4"), length=np.array(L))
print(kind, n, sum(L))
