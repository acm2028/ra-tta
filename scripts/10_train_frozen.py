"""Phase 4, step 3: train the frozen BP model of one scenario and score it (plan 0, 5.3).

--source mimic    MIMIC training patients, early stopping on the MIMIC development patients (S1a)
--source vitaldb  PulseDB-VitalDB training patients (S2, S3); early stopping on some of those
                  training patients, held out, because the raw VitalDB development cases score the result
--setting         one of the training settings in the config (12_select_setting.py compares them)

Scoring uses development patients only: the raw VitalDB streams, and MIMIC development
patients for the MIMIC model. The reference is the training-set median (plan 7.2).

    python scripts/10_train_frozen.py --source mimic --setting reg --seed 0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ratta.config import config_hash, load_config, work_path  # noqa: E402
from ratta.data.split import load_split  # noqa: E402
from ratta.data.vitaldb_train import build, split_internal  # noqa: E402
from ratta.metrics import subject_metrics, summarize  # noqa: E402
from ratta.model import BPModel, frozen_norm_stats, mask_patches, nig_loss, source_statistics  # noqa: E402


def load_mimic(cfg, split):
    d = np.load(work_path(cfg, "train", "mimic.npz"))
    x, y = d["x"], d["pulsedb"] if cfg.mimic.labels == "pulsedb" else d["own"]
    u, inv = np.unique(np.char.add("mimic:", d["subject"].astype(str)), return_inverse=True)
    g = np.array([split["patients"].get(p) for p in u])[inv]
    return tuple((x[g == k], y[g == k], u[inv[g == k]]) for k in ("train", "dev"))


def load_vitaldb(cfg, split):
    f = Path(cfg.paths.work_dir) / "train" / "vitaldb.npz"
    return split_internal(dict(np.load(f)) if f.exists() else build(cfg), cfg, split)


def augment(x, y, T):
    """Training-time changes that make single patients harder to recognise."""
    if T.noise_sd:
        x = x + T.noise_sd * torch.rand(len(x), 1, 1, device=x.device) * torch.randn_like(x)
    if T.cutout_frac:
        x = mask_patches(x, T.cutout_frac, T.mask_patch)[0]
    if T.ecg_drop:
        keep = torch.ones(len(x), 2, 1, device=x.device)
        keep[torch.rand(len(x), device=x.device) < T.ecg_drop, 0] = 0
        x = x * keep
    if T.mixup:
        lam = torch.distributions.Beta(T.mixup, T.mixup).sample((len(x),)).to(x.device)
        j = torch.randperm(len(x), device=x.device)
        x = lam[:, None, None] * x + (1 - lam[:, None, None]) * x[j]
        y = lam[:, None] * y + (1 - lam[:, None]) * y[j]
    return x, y


class Average:
    """Exponential moving average of weights and running statistics."""

    def __init__(self, model, decay):
        self.d, self.n, self.s = decay, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.d, (1 + self.n) / (10 + self.n))
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                self.s[k].lerp_(v, 1 - d)
            else:
                self.s[k].copy_(v)


@torch.no_grad()
def predict(model, X, dev, bs=2048):
    model.eval()
    return np.concatenate([model(torch.as_tensor(X[i:i + bs]).to(dev).float()).float().cpu().numpy()
                           for i in range(0, len(X), bs)])


def by_subject(y, p, s, ref):
    return pd.DataFrame([{"subject": k, **subject_metrics(y[s == k], p[s == k], ref)} for k in np.unique(s)])


def score_streams(model, cfg, split, group, ref, dev):
    rows = []
    for c in split["raw_vitaldb_cases"][group]:
        f = Path(cfg.paths.work_dir) / "streams" / f"{c}.npz"
        if not f.exists():
            continue
        d = np.load(f)
        ok = (d["level"] >= 1) & np.isfinite(d["y"]).all(1)       # readable windows with a reliable target (plan 7.4)
        if ok.sum() < 30:
            continue
        rows.append({"subject": c, **subject_metrics(d["y"][ok], predict(model, d["x"][ok], dev), ref, d["minute"][ok])})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--source", choices=("mimic", "vitaldb"), required=True)
    ap.add_argument("--setting", default="base")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int)
    a = ap.parse_args()
    T0 = time.time()
    choices = load_config(a.config).settings
    if a.setting not in choices:
        sys.exit(f"unknown setting {a.setting}; choose from {list(choices)}")
    cfg = load_config(a.config, choices[a.setting])
    T = cfg.train
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    split = load_split(Path(cfg.paths.work_dir))
    (Xt, yt, st), (Xv, yv, sv) = (load_mimic if a.source == "mimic" else load_vitaldb)(cfg, split)
    assert not set(st) & set(sv), "a patient is in both training and early-stopping data"
    ref, mu, sd = np.median(yt, 0), yt.mean(0), yt.std(0)
    print(f"{a.source} / {a.setting} / seed {a.seed} on {dev}: {len(Xt)} segments / {len(set(st))} patients to train, "
          f"{len(Xv)} / {len(set(sv))} for early stopping; reference {ref.round(1)} ({time.time() - T0:.0f} s to load)", flush=True)

    torch.manual_seed(a.seed)
    model = BPModel(cfg.model, mu.tolist(), sd.tolist()).to(dev)
    model.adapter.requires_grad_(False)                           # identity until test time
    X = torch.as_tensor(Xt).to(dev)
    Y = torch.as_tensor((yt - mu) / sd, dtype=torch.float32).to(dev)
    P = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(P, lr=T.lr, weight_decay=T.weight_decay)
    ep, steps = a.epochs or T.epochs, max(1, len(X) // T.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, T.lr, total_steps=ep * steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")
    ema = Average(model, T.ema) if T.ema else None
    shown = BPModel(cfg.model, mu.tolist(), sd.tolist()).to(dev) if ema else model      # the weights that are scored and saved
    best, wait, log = (np.inf, None, -1), 0, []
    marks = {round(steps * (j + 1) / T.evals_per_epoch) for j in range(T.evals_per_epoch)} - {0}
    t0, tot, n = time.time(), np.zeros(3), 0
    for e in range(ep):
        perm = torch.randperm(len(X), device=dev)
        for k in range(steps):
            model.train()
            i = perm[k * T.batch:(k + 1) * T.batch]
            x, y = augment(X[i].float(), Y[i], T)
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                z = model.encoder(x)
                l_bp = torch.nn.functional.smooth_l1_loss(model.head(model.adapter(z)), y, beta=0.5)
                xm, m = mask_patches(x, T.mask_frac, T.mask_patch)
                with frozen_norm_stats(model.encoder):
                    rec = model.decoder(model.encoder(xm))
            l_rec = ((rec.float() - x) ** 2 * m).sum() / m.sum().clamp(min=1)
            l_nig = nig_loss(y, *model.evidential(z.detach().float()), T.nig_reg)      # does not shape the encoder
            loss = l_bp.float() + T.recon_weight * l_rec + T.nig_weight * l_nig
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(P, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema:
                ema.update(model)
            tot, n = tot + [l_bp.item(), l_rec.item(), l_nig.item()], n + 1
            if k + 1 not in marks:
                continue
            if ema:
                shown.load_state_dict(ema.s)
            S = by_subject(yv, predict(shown, Xv, dev), sv, ref)
            v, at, tot = float(S.sbp_mae.mean() + S.dbp_mae.mean()), round(e + (k + 1) / steps, 2), tot / n
            log.append({"epoch": at, "bp": tot[0], "recon": tot[1], "nig": tot[2],
                        "val_sbp_mae": float(S.sbp_mae.mean()), "val_dbp_mae": float(S.dbp_mae.mean())})
            print(f"epoch {at:5.2f}: loss {tot[0]:.4f} recon {tot[1]:.3f} | early-stopping MAE SBP {S.sbp_mae.mean():.2f} "
                  f"DBP {S.dbp_mae.mean():.2f} | {time.time() - t0:.0f} s", flush=True)
            if not np.isfinite(tot).all():
                sys.exit("training diverged (non-finite loss)")
            t0, tot, n = time.time(), np.zeros(3), 0
            if v < best[0]:
                best, wait = (v, {q: t.detach().cpu().clone() for q, t in shown.state_dict().items()}, at), 0
            else:
                wait += 1
        if wait >= T.patience:
            break
    model = shown
    model.load_state_dict(best[1])
    model.eval()
    stats = source_statistics(model, (X[i:i + 2048].float() for i in range(0, len(X), 2048)))
    lam = stats["eigvals"].numpy()
    name = f"{a.source}_{a.setting}_seed{a.seed}"
    torch.save({"state": best[1], "model_cfg": dict(cfg.model), "source": a.source, "setting": a.setting, "seed": a.seed, "ssa": stats,
                "reference": ref, "y_mean": mu, "y_sd": sd, "config_hash": config_hash(cfg), "split": split["sha1"]},
               work_path(cfg, "models", f"{name}.pt"))
    res = {"model": name, "best_epoch": best[2], "minutes": round((time.time() - T0) / 60, 1), "reference_median": ref.tolist(),
           "parameters": sum(p.numel() for p in model.parameters()),
           "feature_dims_for_95pct_variance": int(np.searchsorted(np.cumsum(lam) / lam.sum(), 0.95) + 1), "log": log}
    sets = {"early_stopping_patients": by_subject(yv, predict(model, Xv, dev), sv, ref),
            "raw_vitaldb_development": score_streams(model, cfg, split, "dev", ref, dev)}
    for k, S in sets.items():
        if len(S):
            S.to_csv(work_path(cfg, "reports", f"frozen_{name}_{k}.csv"), index=False)
            res[k] = summarize(S, seed=cfg.seed)
    work_path(cfg, "reports", f"frozen_{name}.json").write_text(json.dumps(res, indent=1))
    for k in sets:
        if k in res:
            for o in ("sbp", "dbp"):
                r = res[k][o]
                print(f"{k:25s} {o.upper()}: MAE {r['mae']:.2f} (reference {r['reference_mae']:.2f}, relative {r['relative_mae']:.2f}, "
                      f"95% CI {r['relative_mae_ci'][0]:.2f}-{r['relative_mae_ci'][1]:.2f}) | tracking {r['tracking_mae']:.2f} "
                      f"(relative {r['relative_tracking_mae']:.2f}) | change rho {r['change_rho_median']:.2f}", flush=True)


if __name__ == "__main__":
    main()
