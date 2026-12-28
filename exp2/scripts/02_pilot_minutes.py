"""Experiment 2, pilot step A: one row per minute for the 280 surgery patients ALREADY USED in experiment 1
(40 development and 240 test A). Nobody new is opened and nothing of experiment 1 is changed. CPU only.
The surgery models (three training runs) read the saved streams; no model is trained.
Saved per minute: reference BP, model reading, 128 features, pulse rate, ECG-to-PPG delay, pulse shape."""
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_grad_enabled(False)
OUT, T0, FS = Path("/kaggle/working/exp2_pilot"), time.time(), 125
OUT.mkdir(parents=True, exist_ok=True)


class ResBlock(nn.Module):                                   # as in ratta/model.py
    def __init__(self, i, o, k, drop):
        super().__init__()
        self.b1, self.c1 = nn.BatchNorm1d(i), nn.Conv1d(i, o, k, stride=2, padding=k // 2, bias=False)
        self.b2, self.c2 = nn.BatchNorm1d(o), nn.Conv1d(o, o, k, padding=k // 2, bias=False)
        self.skip, self.drop = nn.Conv1d(i, o, 1, stride=2, bias=False), nn.Dropout(drop)

    def forward(self, x):
        h = F.relu(self.b1(x))
        return self.skip(h) + self.c2(self.drop(F.relu(self.b2(self.c1(h)))))


class Encoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        w = list(m["widths"])
        self.stem = nn.Conv1d(2, w[0], 15, stride=2, padding=7, bias=False)
        self.blocks = nn.Sequential(*[ResBlock(a, b, m["kernel"], m["dropout"]) for a, b in zip([w[0]] + w[:-1], w)])
        self.norm, self.proj = nn.BatchNorm1d(w[-1]), nn.Linear(2 * w[-1], m["latent"])

    def forward(self, x):
        h = F.relu(self.norm(self.blocks(self.stem(x))))
        return self.proj(torch.cat([h.mean(-1), h.amax(-1)], 1))


def load(seed):
    k = torch.load(glob.glob(f"/kaggle/input/**/ratta_work/models/vitaldb_reg_mixup_seed{seed}.pt", recursive=True)[0], map_location="cpu", weights_only=False)
    e, h, s = Encoder(k["model_cfg"]).eval(), nn.Linear(k["model_cfg"]["latent"], 2).eval(), k["state"]
    e.load_state_dict({a[8:]: v for a, v in s.items() if a.startswith("encoder.")})
    h.load_state_dict({a[5:]: v for a, v in s.items() if a.startswith("head.")})
    assert float(s["adapter.w2.weight"].abs().max()) == 0, "the adapter should still be the identity"
    return e, h, s["y_mean"].numpy(), s["y_sd"].numpy()


def read(models, x):
    """(n, 3 runs, 2) mmHg and (n, 3 runs, 128) features."""
    P, Z = [], []
    for e, h, mu, sd in models:
        z = torch.cat([e(torch.from_numpy(x[i:i + 1024])) for i in range(0, len(x), 1024)])
        Z.append(z.numpy())
        P.append(h(z).numpy() * sd + mu)
    return np.stack(P, 1), np.stack(Z, 1)


def simple_signals(x):
    """Pulse rate, its clarity, pulse shape and the ECG-to-PPG correlation curve per window, without BP."""
    n, e, p = 2500, x[:, 0], x[:, 1] - x[:, 1].mean(1, keepdims=True)
    S = np.fft.rfft(p, n, axis=1)
    ac = np.fft.irfft(np.abs(S) ** 2, n, axis=1)[:, :260]
    ac = ac / (ac[:, :1] + 1e-9) * (1250 / (1250 - np.arange(260)))
    k = 38 + ac[:, 38:250].argmax(1)
    r = np.arange(len(x))
    half = np.maximum(k // 2, 38)
    k = np.where((k // 2 >= 38) & (ac[r, half] > .9 * ac[r, k]), half, k)
    hr, clear, f0 = 60 * FS / k, ac[r, k], n / k
    A = np.abs(S)
    amp = lambda q: np.max([A[r, np.clip(np.round(q * f0).astype(int) + j, 0, A.shape[1] - 1)] for j in (-2, -1, 0, 1, 2)], 0)
    a1 = amp(1) + 1e-9
    box = np.ones(9) / 9
    de = np.apply_along_axis(np.convolve, 1, np.diff(e, axis=1, prepend=e[:, :1]) ** 2, box, "same")
    dp = np.clip(np.diff(p, axis=1, prepend=p[:, :1]), 0, None)
    de, dp = de - de.mean(1, keepdims=True), dp - dp.mean(1, keepdims=True)
    C = np.fft.irfft(np.conj(np.fft.rfft(de, n, axis=1)) * np.fft.rfft(dp, n, axis=1), n, axis=1)[:, :190]
    C = C / (np.sqrt((de ** 2).sum(1) * (dp ** 2).sum(1))[:, None] + 1e-9)
    return np.stack([hr, clear, (p ** 3).mean(1), (p ** 4).mean(1), amp(2) / a1, amp(3) / a1], 1), C


NAMES = ["pulse_rate", "clarity", "skew", "kurtosis", "harmonic2", "harmonic3", "delay_ms", "delay_clarity", "readable", "clean"]


def one_case(f, models):
    d = np.load(f)
    lev, y, m = d["level"], d["y"], d["minute"].astype(int)
    T, use = m.max() + 1, np.flatnonzero(lev >= 1)
    x = d["x"][use].astype(np.float32)
    P, Z = read(models, x)
    s, C = simple_signals(x)
    first = C[:90].sum(0)
    L0 = 25 + int(first[25:163].argmax())
    Y, NY = np.full((T, 2), np.nan, np.float32), np.zeros(T, np.int8)
    MP, MZ, MS = np.full((T, 3, 2), np.nan, np.float32), np.full((T, 3, Z.shape[-1]), np.nan, np.float16), np.full((T, len(NAMES)), np.nan, np.float32)
    ok = np.isfinite(y).all(1)
    for t in range(T):
        w = (m == t) & ok
        NY[t] = w.sum()
        if NY[t] >= 3:
            Y[t] = np.median(y[w], 0)
        q = np.flatnonzero(m[use] == t)
        MS[t, 8:] = len(q), (lev[use][q] == 2).sum()
        if len(q):
            MP[t], MZ[t] = np.median(P[q], 0), Z[q].mean(0)
            MS[t, :6] = np.median(s[q], 0)
            c = C[q].mean(0)[max(L0 - 19, 1):L0 + 20]
            j = int(c.argmax())
            shift = 0 if j in (0, len(c) - 1) else .5 * (c[j - 1] - c[j + 1]) / (c[j - 1] - 2 * c[j] + c[j + 1] - 1e-12)
            MS[t, 6:8] = 1000 / FS * (max(L0 - 19, 1) + j + shift), c[j]
    g = (lev >= 1) & ok
    e = np.abs(P[g[use]] - y[g][:, None])
    return {"Y": Y, "NY": NY, "P": MP, "Z": MZ, "S": MS}, e.mean(0), int(g.sum())


models = [load(s) for s in (0, 1, 2)]
split = json.loads(Path(glob.glob("/kaggle/input/**/ratta_work/splits/split_c6a9016f.json", recursive=True)[0]).read_text())
group = {int(c): g for g, v in split["raw_vitaldb_cases"].items() for c in v}
files = {int(Path(f).stem): f for f in glob.glob("/kaggle/input/**/ratta_work/streams/*.npz", recursive=True)}
print(f"{len(files)} saved streams:", {g: sum(group[c] == g for c in files) for g in ("dev", "test")}, f"({time.time() - T0:.0f} s)", flush=True)
out, err, n = {}, {}, {}
for i, c in enumerate(sorted(files), 1):
    out[c], err[c], n[c] = one_case(files[c], models)
    if i in (1, 2, 5) or i % 40 == 0:
        print(f"[{i}/{len(files)}] case {c}: {len(out[c]['Y'])} minutes, {np.isfinite(out[c]['Y'][:, 0]).mean():.0%} with reference BP ({time.time() - T0:.0f} s)", flush=True)
cases = [c for c in sorted(files) if n[c] >= 30]
np.savez_compressed(OUT / "minutes.npz", case=np.array(cases), group=np.array([group[c] for c in cases]), length=np.array([len(out[c]["Y"]) for c in cases]),
                    names=np.array(NAMES), **{k: np.concatenate([out[c][k] for c in cases]) for k in ("Y", "NY", "P", "Z", "S")})
for g, note in (("dev", "experiment 1 reported SBP 14.7, 14.3, 14.7 and DBP 9.3, 9.2, 9.2"), ("test", "surgery models on test A patients: new, for development only")):
    E = np.stack([err[c] for c in cases if group[c] == g]).mean(0)
    print(f"{g}: {sum(group[c] == g for c in cases)} people, SBP MAE per run {E[:, 0].round(1).tolist()}, DBP {E[:, 1].round(1).tolist()} | {note}")
S = np.concatenate([out[c]["S"] for c in cases])
print("signals, quartiles over minutes:", {k: np.nanpercentile(S[:, j], [25, 50, 75]).round(2).tolist() for j, k in enumerate(NAMES)})
print("size", round((OUT / "minutes.npz").stat().st_size / 1e6), "MB; DONE", f"{time.time() - T0:.0f} s")
