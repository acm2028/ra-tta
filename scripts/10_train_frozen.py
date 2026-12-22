"""Phase 4, step 3: train the frozen BP model of one scenario and score it (plan 0, 5.3).

--source mimic    train on 600 MIMIC patients, early stopping on the 60 MIMIC development patients (S1a)
--source vitaldb  train on PulseDB-VitalDB training patients (S2, S3); early stopping on 60 of those
                  training patients, held out, because the raw VitalDB development cases score the result

Scoring uses development patients only: the raw VitalDB streams, and MIMIC development
patients for the MIMIC model. The reference is the training-set median (plan 7.2).

    python scripts/10_train_frozen.py --source mimic --seed 0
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
from ratta.data.mapping import id_digits  # noqa: E402
from ratta.data.split import load_split  # noqa: E402
from ratta.io.pulsedb import PulseDBSubset  # noqa: E402
from ratta.metrics import subject_metrics, summarize  # noqa: E402
from ratta.model import BPModel, frozen_norm_stats, mask_patches, nig_loss, source_statistics  # noqa: E402
from ratta.signal.filters import model_input  # noqa: E402


def load_mimic(cfg, split):
    d = np.load(work_path(cfg, "train", "mimic.npz"))
    y = d["pulsedb"] if cfg.mimic.labels == "pulsedb" else d["own"]
    s = np.char.add("mimic:", d["subject"].astype(str))
    g = np.array([split["patients"].get(p) for p in np.unique(s)])[np.unique(s, return_inverse=True)[1]]
    return (d["x"][g == "train"], y[g == "train"], s[g == "train"]), (d["x"][g == "dev"], y[g == "dev"], s[g == "dev"])


def load_vitaldb(cfg, split):
    """Evenly spaced segments per PulseDB-VitalDB training patient, with the same input
    steps as every other source. The supplied signals are already band-passed to these bands."""
    f = next(Path(cfg.paths.pulsedb_vitaldb_dir).rglob(cfg.pulsedb.vitaldb_train_file))
    with PulseDBSubset(f, cfg.pulsedb.subset_group) as D:
        subj = np.array(D.read_vector("Subject"))
        y = np.stack([D.read_vector("SBP"), D.read_vector("DBP")], 1).astype(np.float32)
        u, inv = np.unique(subj, return_inverse=True)
        key = np.array([f"vitaldb:{id_digits(s)}" for s in u])
        wrong = [k for k in key if split["patients"].get(k) != "train"]
        if wrong:
            raise RuntimeError(f"{len(wrong)} PulseDB training patients are not in the training group: {wrong[:3]}")
        keep, X = np.zeros(len(subj), bool), []
        for k in range(len(u)):
            i = np.flatnonzero(inv == k)
            keep[i[np.linspace(0, len(i) - 1, min(len(i), cfg.train.vitaldb_segments_per_subject)).round().astype(int)]] = True
        for i0, b in D.iter_signal_blocks("Signals", 10000):
            m = keep[i0:i0 + len(b)]
            x, ok = model_input(b[m, 0], b[m, 1], cfg)
            keep[np.flatnonzero(m)[~ok] + i0] = False
            X.append(x[ok].astype(np.float16))
    X, y, s = np.concatenate(X), y[keep], key[inv[keep]]
    val = set(np.random.default_rng(cfg.seed + 2).permutation(key)[:cfg.train.vitaldb_internal_val_patients])
    v = np.array([p in val for p in s])
    return (X[~v], y[~v], s[~v]), (X[v], y[v], s[v])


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
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int)
    a = ap.parse_args()
    cfg, T0 = load_config(a.config), time.time()
    T = cfg.train
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    split = load_split(Path(cfg.paths.work_dir))
    (Xt, yt, st), (Xv, yv, sv) = (load_mimic if a.source == "mimic" else load_vitaldb)(cfg, split)
    assert not set(st) & set(sv), "a patient is in both training and early-stopping data"
    ref, mu, sd = np.median(yt, 0), yt.mean(0), yt.std(0)
    print(f"{a.source} seed {a.seed} on {dev}: {len(Xt)} segments / {len(set(st))} patients to train, "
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
    best, wait, log = (np.inf, None, -1), 0, []
    for e in range(ep):
        model.train()
        t0, tot = time.time(), np.zeros(3)
        perm = torch.randperm(len(X), device=dev)
        for k in range(steps):
            i = perm[k * T.batch:(k + 1) * T.batch]
            x, y = X[i].float(), Y[i]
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
            tot += [l_bp.item(), l_rec.item(), l_nig.item()]
        S = by_subject(yv, predict(model, Xv, dev), sv, ref)
        v = float(S.sbp_mae.mean() + S.dbp_mae.mean())
        log.append({"epoch": e, "bp": tot[0] / steps, "recon": tot[1] / steps, "nig": tot[2] / steps,
                    "val_sbp_mae": float(S.sbp_mae.mean()), "val_dbp_mae": float(S.dbp_mae.mean())})
        print(f"epoch {e:2d}: loss {tot[0] / steps:.4f} recon {tot[1] / steps:.3f} | early-stopping MAE SBP {S.sbp_mae.mean():.2f} "
              f"DBP {S.dbp_mae.mean():.2f} | {time.time() - t0:.0f} s", flush=True)
        if not np.isfinite(tot).all():
            sys.exit("training diverged (non-finite loss)")
        if v < best[0]:
            best, wait = (v, {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}, e), 0
        else:
            wait += 1
            if wait >= T.patience:
                break
    model.load_state_dict(best[1])
    model.eval()
    stats = source_statistics(model, (X[i:i + 2048].float() for i in range(0, len(X), 2048)))
    lam = stats["eigvals"].numpy()
    name = f"{a.source}_seed{a.seed}"
    torch.save({"state": best[1], "model_cfg": dict(cfg.model), "source": a.source, "seed": a.seed, "ssa": stats,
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
