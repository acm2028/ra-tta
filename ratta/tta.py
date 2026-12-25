"""Label-free test-time adaptation on one patient's stream (plan 5.6, 5.7, phase 5).

ssa_b  SSA loss on the adapter output; only the residual adapter moves (proposed variant)
ssa_a  SSA loss on the encoder output; affine parameters of the normalization layers move, and
       those layers use and store batch statistics during an update (the original's image setting)
ssl    masked reconstruction through the frozen decoder; only the adapter moves (Jo-inspired)
bn     no learning: the statistics of the normalization layers become a mix of the source's and the
       patient's (lr = weight of the patient's), layer by layer, always starting from the source's

Written from the SSA paper (Adachi et al., ICLR 2025); no code of the authors is used.
Nothing here ever receives a blood pressure label.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn

from .model import mask_patches

METHODS = ("ssa_b", "ssa_a", "ssl")


def subspace(ssa: dict, head: nn.Linear, var_frac: float) -> dict:
    """Leading source directions that hold var_frac of the feature variance, and their weights
    1 + |w_SBP v_d| + |w_DBP v_d| (this plan's two-output extension of SSA)."""
    lam = ssa["eigvals"]
    k = int(torch.searchsorted(torch.cumsum(lam, 0) / lam.sum(), torch.tensor(float(var_frac)))) + 1
    k = min(k, len(lam))
    dev = head.weight.device
    V = ssa["eigvecs"][:, :k].to(dev)
    return {"mean": ssa["mean"].to(dev), "V": V, "lam": lam[:k].clamp(min=1e-4 * float(lam[0])).to(dev),
            "w": 1 + (head.weight.detach() @ V).abs().sum(0), "k": k}


def ssa_loss(f: torch.Tensor, S: dict) -> torch.Tensor:
    """Weighted symmetric KL between the batch and the source Gaussian along each direction."""
    p = (f - S["mean"]) @ S["V"]
    m2, v, lam = p.mean(0) ** 2, p.var(0) + 1e-8, S["lam"]
    return (S["w"] * (0.5 * ((v + m2) / lam + (lam + m2) / v) - 1)).sum()


def schedule(level: np.ndarray, C) -> dict:
    """What the stream allows, from quality levels alone. After the calibration period, minutes are
    counted in blocks of six windows: even ones feed adaptation, odd ones verification (plan 5.7).
    A decision falls every C.every_min minutes and uses windows that are already complete."""
    ada, per = level == 2, 6
    cal = np.flatnonzero(ada)[: per * C.t_cal_min]
    out = {"calibration": cal, "start": None, "role": np.zeros(len(level), np.int8), "updates": []}
    if len(cal) < per * C.t_cal_min:
        return out
    s = out["start"] = -(-(int(cal[-1]) + 1) // per) * per             # next whole minute, so that these blocks are the witness's minutes
    mi = (np.arange(len(level)) - s) // per
    whole = (np.arange(len(level)) >= s) & (mi < (len(level) - s) // per)
    out["role"][ada & whole & (mi % 2 == 0)] = 1                       # adaptation
    out["role"][ada & whole & (mi % 2 == 1)] = 2                       # verification
    pool, last = np.flatnonzero(out["role"] == 1), -1
    for t in range(s + per * C.every_min, len(level), per * C.every_min):
        b = pool[pool < t][-C.batch:]
        if len(b) == C.batch and (b > last).sum() >= C.min_new:
            out["updates"].append({"t": t, "buffer": b})               # parameters change before window t is read
            last = b[-1]
    return out


def segment_schedule(n: int, batch: int, every: int) -> list:
    """Updates for a patient known only from n separate segments in recorded order (PulseDB-MIMIC):
    one update every `every` segments on the latest `batch` of them, always before segment t is read."""
    return [{"t": t, "buffer": np.arange(t - batch, t)} for t in range(batch, n, every)]


def clean_schedule(clean: np.ndarray, batch: int, every: int) -> list:
    """Short recordings (Auricle): the first update as soon as `batch` clean windows are complete, then one
    after every `every` further clean windows, each on the latest `batch` of them."""
    c = np.flatnonzero(clean)
    out = [{"t": int(c[k - 1]) + 1, "buffer": c[k - batch:k]} for k in range(batch, len(c) + 1, every)]
    return [u for u in out if u["t"] < len(clean)]


def recording_schedule(clean: np.ndarray, rec: np.ndarray, batch: int, every: int) -> list:
    """Spot recordings (Aurora-BP): a few windows, then a pause of half an hour or more. The first update
    comes at the end of the recording that completes `batch` clean windows, the next ones after `every`
    further clean windows, each on the latest `batch` of them and in force from the next recording on."""
    out, need = [], batch
    for t in np.flatnonzero(np.diff(rec)) + 1:                             # t: first window of the next recording
        c = np.flatnonzero(clean[:t])
        if len(c) >= need:
            out.append({"t": int(t), "buffer": c[-batch:]})
            need = len(c) + every
    return out


class Adapter:
    """Holds one patient's copy of the model and applies updates to the allowed parameters only."""

    def __init__(self, model, ssa, method, lr, steps, var_frac=0.95, mask=(0.3, 50), seed=0):
        self.m, self.method, self.lr, self.steps, self.mask = copy.deepcopy(model).eval(), method, lr, steps, mask
        self.m.requires_grad_(False)
        self.S = subspace(ssa, self.m.head, var_frac)
        self.bn = [q for q in self.m.encoder.modules() if isinstance(q, nn.BatchNorm1d)]
        self.full = method in ("ssa_a", "bn")                              # the encoder itself changes
        self.params = ([p for q in self.bn for p in (q.weight, q.bias)] if method == "ssa_a" else [] if method == "bn" else list(self.m.adapter.parameters()))
        self.source_stats = [(q.running_mean.clone(), q.running_var.clone()) for q in self.bn]
        for p in self.params:
            p.requires_grad_(True)
        self.gen = torch.Generator(device=self.S["mean"].device).manual_seed(seed)

    def update(self, x, z=None):
        """x: buffer windows; z: their frozen-encoder features (adapter methods only)."""
        if self.method == "bn":
            self.mix_statistics(x)
            return float("nan"), float("nan")
        opt, losses = torch.optim.Adam(self.params, lr=self.lr), []
        for q in self.bn if self.method == "ssa_a" else []:
            q.train()
        for _ in range(self.steps):
            if self.method == "ssl":
                xm, k = mask_patches(x, *self.mask, self.gen)
                with torch.no_grad():
                    zm = self.m.encoder(xm)
                loss = ((self.m.decoder(self.m.adapter(zm)) - x) ** 2 * k).sum() / k.sum().clamp(min=1)
            else:
                loss = ssa_loss(self.m.features(x) if self.method == "ssa_a" else self.m.adapter(z), self.S)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        self.m.eval()
        return losses[0], losses[-1]

    @torch.no_grad()
    def mix_statistics(self, x):
        """Every layer sees inputs that the layers before it have already normalized with the mix."""
        def before(q, inp, k):
            (m, v), b = self.source_stats[k], inp[0]
            q.running_mean.copy_((1 - self.lr) * m + self.lr * b.mean((0, 2)))
            q.running_var.copy_((1 - self.lr) * v + self.lr * b.var((0, 2), unbiased=False))
        hooks = [q.register_forward_pre_hook(lambda q, inp, k=k: before(q, inp, k)) for k, q in enumerate(self.bn)]
        try:
            self.m.encoder(x)
        finally:
            for h in hooks:
                h.remove()

    def update_cohort(self, X, Z, steps, batch, seed):
        """Hospital-level update: the same loss, but every batch mixes windows of many patients, so a
        population is compared with a population. X: windows, or Z: their frozen-encoder features."""
        opt, A = torch.optim.Adam(self.params, lr=self.lr), self.method == "ssa_a"
        D = X if A else Z
        g = torch.Generator().manual_seed(seed)
        for q in self.bn if A else []:
            q.train()
        for _ in range(steps):
            b = D[torch.randint(0, len(D), (batch,), generator=g).to(D.device)]
            loss = ssa_loss(self.m.features(b) if A else self.m.adapter(b), self.S)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        self.m.eval()

    @torch.no_grad()
    def predict(self, x, z=None):
        h = self.m.features(x) if self.full else self.m.adapter(z)
        return (self.m.head(h) * self.m.y_sd + self.m.y_mean).cpu().numpy()

    @torch.no_grad()
    def predict_dropout(self, x, k, zk=None):
        """k predictions with dropout active in the encoder (model-internal checks only). zk: k sets
        of frozen-encoder features drawn with dropout, for the adapter methods."""
        if self.method != "ssa_a":
            return np.stack([self.predict(None, z) for z in zk])
        drop = [q for q in self.m.modules() if isinstance(q, nn.Dropout)]
        for q in drop:
            q.train()
        out = np.stack([self.predict(x) for _ in range(k)])
        self.m.eval()
        return out

    @torch.no_grad()
    def alignment(self, x, z=None):
        """SSA loss on windows that were not used for the update."""
        return float(ssa_loss(self.m.features(x) if self.method == "ssa_a" else self.m.adapter(z), self.S))

    def state(self):
        return [p.detach().cpu().numpy().copy() for p in self.params]


def run_stream(model, ssa, x, sch, method, lr, steps, var_frac, horizon=0, mask=(0.3, 50), seed=0, z=None, probe=None):
    """Unconditional adaptation: every update is kept. Returns predictions made with the parameters
    in force when each window was read and, with horizon > 0, the candidate and the previous model
    on the windows after every update. With probe (window indices) a third array holds, for every
    window, the mean prediction on the probe windows by the model in force at that window. probe can
    also be {name: [indices per stretch]}, stretch 0 being the windows before the first update; the
    third result is then {name: array}."""
    if z is None and method != "ssa_a":
        with torch.no_grad():
            z = model.encoder(x)
    sub = lambda a, i: None if a is None else a[i]
    A = Adapter(model, ssa, method, lr, steps, var_frac, mask, seed)
    ends = [u["t"] for u in sch["updates"]] + [len(x)]
    P, log = np.zeros((len(x), 2), np.float32), []
    P[: ends[0]] = A.predict(x[: ends[0]], sub(z, slice(0, ends[0])))
    many = probe if isinstance(probe, dict) else {} if probe is None else {"": [probe] * len(ends)}
    R = {k: np.zeros_like(P) for k in many}

    def at_probe(k, w):
        for name, i in many.items():
            R[name][w] = A.predict(x[i[k]], sub(z, i[k])).mean(0)

    at_probe(0, slice(0, ends[0]))
    for n, (u, e) in enumerate(zip(sch["updates"], ends[1:]), 1):
        t, w = u["t"], slice(u["t"], u["t"] + horizon)
        old = A.predict(x[w], sub(z, w)) if horizon else None
        b = torch.as_tensor(u["buffer"], device=x.device)
        l0, l1 = A.update(x[b], sub(z, b))
        r = {"t": t, "loss_first": l0, "loss_last": l1}
        if horizon:
            r |= {"current": old, "candidate": A.predict(x[w], sub(z, w)), "state": A.state()}
        log.append(r)
        P[t:e] = A.predict(x[t:e], sub(z, slice(t, e)))
        at_probe(n, slice(t, e))
    return (P, log) if probe is None else (P, log, R if isinstance(probe, dict) else R[""])
