"""Artificial people with pulse windows, for the scripts that need a network: python fake_pulse.py FOLDER [people] [follow]. Writes dev.npz (format of 30_split_and_dev_data.py), more.npz
(format of 38_motion_and_windows.py) and three small networks. The shape of the pulse follows the changes of blood pressure; every person has an own shape."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[1] / "scripts" / "lib"), str(HERE.parent)]
import exp2lib as X  # noqa: E402
import fake_day  # noqa: E402

torch = X.torch
CFG = {"widths": [8, 12, 16], "kernel": 7, "dropout": .1, "latent": 16}


def networks(folder):
    (folder / "ratta_work/models").mkdir(parents=True, exist_ok=True)
    for s in range(3):
        torch.manual_seed(s)
        e, h = X.Encoder(CFG), torch.nn.Linear(16, 2)
        e.train()
        t = torch.arange(1250) / 125
        for _ in range(60):                                           # the stored statistics of the normalization layers fit pulses
            x = torch.sin(2 * np.pi * (.8 + torch.rand(64, 1)) * t + 6 * torch.rand(64, 1)) + torch.rand(64, 1) * torch.sin(4 * np.pi * t) + .1 * torch.randn(64, 1250)
            with torch.no_grad():
                e(torch.stack([torch.zeros_like(x), x], 1))
        torch.save({"model_cfg": CFG, "state": {**{f"encoder.{k}": v for k, v in e.state_dict().items()}, **{f"head.{k}": v for k, v in h.state_dict().items()},
                                                "y_mean": torch.tensor([115., 65.]), "y_sd": torch.tensor([20., 12.])}}, folder / f"ratta_work/models/vitaldb_reg_mixup_seed{s}.pt")


def write(folder, n=40, follow=1., seed=5):
    folder = Path(folder)
    r = np.random.default_rng(seed)
    networks(folder)
    nets = [X.load(s, str(folder)) for s in range(3)]
    P, R, W = fake_day.people(n, r), {k: [] for k in ("person", "t", "clock", "phase", "name", "y", "wave", "windows", "net", "feature", "rate")}, {"x": [], "reading": [], "level": []}
    t, row = np.arange(1250) / 125, 0
    names, phases = [], []
    for i, d in enumerate(P):
        k = len(d["t"]) + 5                                           # five more readings: three of the first visit before the first own one, two of the return visit
        true = np.concatenate([d["true"][[0]] + r.normal(0, 3, (3, 2)), d["true"], d["true"][[0]] + r.normal(0, 3, (2, 2))])
        names, phases = ["Sitting arm down", "Supine 1", "Supine 2", "Sitting arm lap", *[f"measurement {q}" for q in range(1, k - 5)], "Sitting arm lap", "Supine 1"], ["initial"] * 4 + ["ambulatory"] * (k - 6) + ["return"] * 2
        t0 = np.r_[0, 3, 6, d["t"] + 9, d["t"][-1] + 30, d["t"][-1] + 33]
        d = {**d, "t": t0, "clock": (d["clock"][0] + (t0 - 9) / 60) % 24, "y": np.concatenate([true[:3] + r.normal(0, [6, 4], (3, 2)), d["y"], true[-2:] + r.normal(0, [6, 4], (2, 2))]), "true": true}
        move = (d["true"] - d["true"].mean(0)) / 10                   # what the pulse can know: the changes of the true pressure
        own, rate = r.normal(0, .3, 3), 60 + r.normal(0, 6) + 2 * move[:, 0] + r.normal(0, 3, k)
        there = r.random(k) > .1
        many = np.where(there, r.integers(1, 3, k), 0)
        for j in range(k):
            for _ in range(many[j]):
                p = 2 * np.pi * rate[j] / 60 * t + r.uniform(0, 6)
                x = np.sin(p) + (.5 + own[0] + .25 * follow * move[j, 0]) * np.sin(2 * p + 1 + own[1]) + (.3 + .2 * follow * move[j, 1]) * np.sin(3 * p + own[2]) + r.normal(0, .15, 1250)
                W["x"].append((x - x.mean()) / x.std()); W["reading"].append(row + j); W["level"].append(1 + int(r.random() > .1))
        for a, v in (("person", np.full(k, i)), ("t", d["t"]), ("clock", d["clock"]), ("phase", np.array(phases)), ("name", np.array(names)),
                     ("y", d["y"]), ("wave", there), ("windows", many), ("rate", np.where(there, rate, np.nan))):
            R[a].append(v)
        row += k
    W = {k: np.array(v) for k, v in W.items()}
    W["x"] = W["x"].astype(np.float16)
    x = torch.tensor(W["x"].astype(np.float32))
    with torch.no_grad():
        z = [e(torch.stack([torch.zeros_like(x), x], 1)) for e, *_ in nets]
        v = np.stack([h(q).numpy() * sd + mu for q, (_, h, mu, sd) in zip(z, nets)], 1)
    z, count = torch.cat(z, 1).numpy(), np.bincount(W["reading"], minlength=row)[:, None]
    mean = lambda a: np.where(count > 0, np.stack([np.bincount(W["reading"], a[:, c], row) for c in range(a.shape[1])], 1) / np.maximum(count, 1), np.nan)
    R = {k: np.concatenate(v) for k, v in R.items() if v}
    np.savez_compressed(folder / "dev.npz", **R, net=mean(v.reshape(len(v), 6)).reshape(row, 3, 2).astype("f4"), feature=mean(z).astype("f4"), answers=np.array([np.r_[d["answers"], np.zeros(4)] for d in P]), pid=np.array([f"o{i:03d}" for i in range(n)]))
    np.savez_compressed(folder / "more.npz", **W, motion=np.zeros((row, 9), "f4"))


if __name__ == "__main__":
    write(sys.argv[1], *(int(v) for v in sys.argv[2:3]), *(float(v) for v in sys.argv[3:4]))
