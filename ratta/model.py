"""BP model (plan 0, 5.3, 5.6): residual 1D-CNN encoder -> z -> residual adapter ->
linear two-output head. Extra heads trained jointly: an evidential (NIG) head that
only reports how unfamiliar an input is, and a masked-reconstruction decoder for the
Jo-inspired baseline. The adapter starts as the identity and is not trained on source
data, so z and a(z) are the same until test-time adaptation begins."""
from __future__ import annotations

import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, i, o, k, drop):
        super().__init__()
        self.b1, self.c1 = nn.BatchNorm1d(i), nn.Conv1d(i, o, k, stride=2, padding=k // 2, bias=False)
        self.b2, self.c2 = nn.BatchNorm1d(o), nn.Conv1d(o, o, k, padding=k // 2, bias=False)
        self.skip = nn.Conv1d(i, o, 1, stride=2, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        h = F.relu(self.b1(x))
        return self.skip(h) + self.c2(self.drop(F.relu(self.b2(self.c1(h)))))


class Encoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        w = list(m["widths"])
        self.stem = nn.Conv1d(2, w[0], 15, stride=2, padding=7, bias=False)
        self.blocks = nn.Sequential(*[ResBlock(a, b, m["kernel"], m["dropout"]) for a, b in zip([w[0]] + w[:-1], w)])
        self.norm = nn.BatchNorm1d(w[-1])
        self.proj = nn.Linear(2 * w[-1], m["latent"])

    def forward(self, x):
        h = F.relu(self.norm(self.blocks(self.stem(x))))
        return self.proj(torch.cat([h.mean(-1), h.amax(-1)], 1))


class InceptionBlock(nn.Module):
    """Three kernel lengths side by side plus a pooled path (InceptionTime)."""

    def __init__(self, i, f, kernels, drop):
        super().__init__()
        self.neck = nn.Conv1d(i, f, 1, bias=False)
        self.convs = nn.ModuleList([nn.Conv1d(f, f, k, padding=k // 2, bias=False) for k in kernels])
        self.pool = nn.Conv1d(i, f, 1, bias=False)
        self.norm, self.drop = nn.BatchNorm1d(f * (len(kernels) + 1)), nn.Dropout(drop)

    def forward(self, x):
        h = self.neck(x)
        return self.drop(F.relu(self.norm(torch.cat([c(h) for c in self.convs] + [self.pool(F.max_pool1d(x, 3, 1, 1))], 1))))


class InceptionEncoder(nn.Module):
    """Second architecture: six inception blocks with a shortcut around every three, pooled and
    projected like the residual network, so that every update method applies to it unchanged."""

    def __init__(self, m):
        super().__init__()
        f, ks = m["inception_filters"], m["inception_kernels"]
        w = f * (len(ks) + 1)
        self.stem = nn.Sequential(nn.Conv1d(2, f, 15, stride=2, padding=7, bias=False), nn.BatchNorm1d(f), nn.ReLU())
        self.blocks = nn.ModuleList([InceptionBlock(f if k == 0 else w, f, ks, m["dropout"]) for k in range(6)])
        self.skips = nn.ModuleList([nn.Sequential(nn.Conv1d(i, w, 1, bias=False), nn.BatchNorm1d(w)) for i in (f, w)])
        self.proj = nn.Linear(2 * w, m["latent"])

    def forward(self, x):
        h = F.max_pool1d(self.stem(x), 2)
        for g in range(2):
            r = h
            for b in self.blocks[3 * g: 3 * g + 3]:
                h = b(h)
            h = F.relu(h + self.skips[g](r))
            if g == 0:
                h = F.max_pool1d(h, 2)
        return self.proj(torch.cat([h.mean(-1), h.amax(-1)], 1))


class Adapter(nn.Module):
    """a(z) = z + W2 sigma(W1 z), W2 initialised to zero (plan 5.6, stage B)."""

    def __init__(self, d, h):
        super().__init__()
        self.w1, self.w2 = nn.Linear(d, h), nn.Linear(h, d, bias=False)
        nn.init.zeros_(self.w2.weight)

    def forward(self, z):
        return z + self.w2(F.relu(self.w1(z)))


class Decoder(nn.Module):
    def __init__(self, d, L=1250):
        super().__init__()
        self.n = L // 25
        self.fc = nn.Linear(d, 64 * self.n)
        self.net = nn.Sequential(nn.Upsample(scale_factor=5), nn.Conv1d(64, 32, 7, padding=3), nn.ReLU(),
                                 nn.Upsample(scale_factor=5), nn.Conv1d(32, 2, 9, padding=4))

    def forward(self, z):
        return self.net(F.relu(self.fc(z)).view(len(z), 64, self.n))


class BPModel(nn.Module):
    def __init__(self, m, y_mean=(0., 0.), y_sd=(1., 1.)):
        super().__init__()
        d = m["latent"]
        self.encoder, self.adapter, self.head = {"resnet": Encoder, "inception": InceptionEncoder}[m.get("backbone", "resnet")](m), Adapter(d, m["adapter_hidden"]), nn.Linear(d, 2)
        self.nig, self.decoder = nn.Linear(d, 8), Decoder(d)
        self.register_buffer("y_mean", torch.tensor(y_mean, dtype=torch.float32))
        self.register_buffer("y_sd", torch.tensor(y_sd, dtype=torch.float32))

    def features(self, x):
        return self.adapter(self.encoder(x))

    def forward(self, x):
        """SBP and DBP in mmHg."""
        return self.head(self.features(x)) * self.y_sd + self.y_mean

    def evidential(self, z):
        g, v, a, b = self.nig(z).chunk(4, 1)
        return g, F.softplus(v) + 1e-4, F.softplus(a) + 1.0001, F.softplus(b) + 1e-4

    def epistemic(self, x):
        """Unfamiliarity indicator per output (never a BP prediction, never a verifier)."""
        _, v, a, b = self.evidential(self.encoder(x))
        return b / (v * (a - 1))


def nig_loss(y, g, v, a, b, reg):
    om = 2 * b * (1 + v)
    nll = (0.5 * torch.log(torch.pi / v) - a * torch.log(om) + (a + 0.5) * torch.log(v * (y - g) ** 2 + om)
           + torch.lgamma(a) - torch.lgamma(a + 0.5))
    return (nll + reg * (y - g).abs() * (2 * v + a)).mean()


@contextlib.contextmanager
def frozen_norm_stats(module):
    """Use batch statistics but do not store them, so masked inputs never enter the
    running statistics that the deployed model uses."""
    bn = [m for m in module.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    old = [m.momentum for m in bn]
    for m in bn:
        m.momentum = 0.0
    try:
        yield
    finally:
        for m, v in zip(bn, old):
            m.momentum = v


def mask_patches(x, frac, patch, gen=None):
    """Zero random patches per channel; returns the masked input and the mask."""
    n = x.shape[-1] // patch
    m = torch.rand(x.shape[0], x.shape[1], n, device=x.device, generator=gen) < frac
    m = m.repeat_interleave(patch, -1)
    return x.masked_fill(m, 0.0), m


@torch.no_grad()
def source_statistics(model, batches) -> dict:
    """Mean and covariance eigen-decomposition of the features entering the head (SSA, plan 5.6)."""
    n, s, c = 0, 0.0, 0.0
    for x in batches:
        z = model.features(x).double()
        n, s, c = n + len(z), s + z.sum(0), c + z.T @ z
    mu = s / n
    lam, V = torch.linalg.eigh(c / n - torch.outer(mu, mu))
    i = torch.argsort(lam, descending=True)
    return {"mean": mu.float().cpu(), "eigvals": lam[i].clamp(min=0).float().cpu(), "eigvecs": V[:, i].float().cpu(), "n": n}
