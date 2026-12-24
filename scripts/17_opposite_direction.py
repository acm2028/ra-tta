"""Scenario S1b: the surgery (VitalDB) model adapts to ICU (MIMIC) patients. Does the average again hide
patients who get worse, and are they again at one end of the BP range?

Only MIMIC development patients. The surgery model has never seen a MIMIC patient, so the 1,300
MIMIC training patients could confirm this later; they are not touched here.

What differs from S1a (script 14), and cannot be avoided with these data:
- a patient is 300 separate 10-s segments, spread evenly over the recordings and in recorded order,
  not a continuous stream; updates are counted in segments, not minutes;
- every kept segment passed PulseDB's quality flag and has a reliable reference BP, so there are no
  poor windows to leave out, and no quality level of our own is computed;
- no PAT (PulseDB reports ECG-PPG misalignment of up to 500 ms for MIMIC) and no minute-to-minute
  correlation. No segments are kept apart for verification, because nothing is verified here.

Settings: `s1a` = the setting chosen for each method in S1a, with no new tuning; `best` = the setting
with the lowest error on these same patients, so that harm is not the result of poor tuning.

    python scripts/17_opposite_direction.py --seed 0
"""
from __future__ import annotations

import argparse
import json
import sys
from importlib import util
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ratta.config import load_config, work_path  # noqa: E402
from ratta.data.split import load_split  # noqa: E402
from ratta.metrics import summarize  # noqa: E402
from ratta.tta import METHODS, segment_schedule  # noqa: E402


def load(name):
    s = util.spec_from_file_location("s" + name[:2], Path(__file__).with_name(name))
    m = util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def patients(d, split, cfg, dev, which="dev"):
    """Patients of one group (development unless asked otherwise) as sequences in recorded order, and how those sequences lie in time."""
    O, D, T = cfg.opposite, {}, []
    sub = d["subject"].astype(str)
    group = np.array([split["patients"].get(f"mimic:{s}") for s in np.unique(sub)])
    ids = np.unique(sub)[group == which]
    y = d["pulsedb"] if cfg.mimic.labels == "pulsedb" else d["own"]
    X = d["x"]
    for s in ids[: O.max_patients or None]:
        i = np.flatnonzero(sub == s)
        i = i[np.argsort(d["segment"][i], kind="stable")]
        n, t = len(i), d["t_s"][i]
        u = segment_schedule(n, O.batch, O.every_segments)
        D[str(s)] = {"x": torch.as_tensor(X[i]).to(dev).float(), "y": y[i], "ok": np.ones(n, bool), "clean": np.ones(n, bool), "minute": 2 * np.arange(n),      # no neighbouring minutes
                     "sch": {"updates": u}, "first": u[0]["t"] if u else n}
        g = np.diff(t)
        T.append((np.nanmean(g > 0) if np.isfinite(g).any() else np.nan, np.nanmedian(g[g > 0]) if (g > 0).any() else np.nan, float((d["segment"][i][-1] - d["segment"][i][0]) / max(n - 1, 1))))
    T = np.array(T)
    q = lambda v: [float(x) for x in np.nanpercentile(v, [25, 50, 75])] if np.isfinite(v).any() else None
    return D, {"patients": len(D), "segments_per_patient": int(np.median([len(v["y"]) for v in D.values()])), "share_of_steps_forward_in_time": q(T[:, 0]),
               "seconds_between_kept_segments": q(T[:, 1]), "file_segments_per_kept_segment": q(T[:, 2]),
               "within_patient_sd_sbp": q(np.array([v["y"][:, 0].std() for v in D.values()]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg, dev = load_config(a.config), "cuda" if torch.cuda.is_available() else "cpu"
    P, W = load("14_unconditional_tta.py"), Path(cfg.paths.work_dir)
    split, sel = load_split(W), json.loads((W / "reports" / "settings.json").read_text())["vitaldb"]
    S1a = json.loads((W / "reports" / f"phase5_seed{a.seed}.json").read_text())["mimic"]["methods"]
    p = W / "models" / f"vitaldb_{sel['chosen']}_seed{a.seed}.pt"
    model, k = P.load_model(p, split, dev)
    assert k["source"] == "vitaldb"
    with np.load(W / "train" / "mimic.npz") as f:
        D, time_info = patients({q: f[q] for q in ("subject", "segment", "t_s", "pulsedb", "own", "x")}, split, cfg, dev)
    print(f"{p.stem} on {len(D)} MIMIC development patients, {sum(len(d['sch']['updates']) for d in D.values())} updates per method; device {dev}\n"
          f"time order: {json.dumps(time_info)}", flush=True)
    H = cfg.opposite.horizon_segments
    M, frames, keep = P.adapt_all(model, k, D, cfg, a.seed, "opposite", H, min_scored=H, extra={"s1a": {m: S1a[m]["best"]["setting"] for m in METHODS}}, note="S1b")
    base = P.by_subject_frozen(D, keep, k["reference"])
    S = summarize(base, seed=cfg.seed)
    b = M[cfg.checkpoint5.method]["best"]["either"]
    res = {"model": p.stem, "seed": a.seed, "usable": P.usable(cfg, "vitaldb", sel, a.seed), "time": time_info, "frozen": S, "methods": M,
           "checkpoint5_pass": bool(b["harmed"] >= cfg.checkpoint5.min_harmed_share)}
    base.to_csv(work_path(cfg, "reports", f"opposite_frozen_seed{a.seed}.csv"), index=False)
    np.savez_compressed(work_path(cfg, "tta", f"predictions_opposite_seed{a.seed}.npz"), subject=np.concatenate([[c] * len(d["y"]) for c, d in D.items()]),
                        y=np.concatenate([d["y"] for d in D.values()]), **{q: np.concatenate([v[q] for v in keep.values()]) for q in next(iter(keep.values()))})
    md = [f"# S1b: surgery model on ICU development patients, seed {a.seed}", "", "Frozen model: " + "; ".join(
        f"{o.upper()} MAE {S[o]['mae']:.2f} (median reference {S[o]['reference_mae']:.2f}, relative {S[o]['relative_mae']:.2f}, 95% CI {S[o]['relative_mae_ci'][0]:.2f}-"
        f"{S[o]['relative_mae_ci'][1]:.2f}), tracking relative {S[o]['relative_tracking_mae']:.2f}" for o in ("sbp", "dbp")), ""]
    md += P.table("vitaldb", {**res, "usable": res["usable"]}, cfg) + P.direction_table(M, cfg)
    work_path(cfg, "reports", f"opposite_seed{a.seed}.json").write_text(json.dumps(res, indent=1))
    work_path(cfg, "reports", f"opposite_seed{a.seed}.md").write_text("\n".join(md))
    print("\n".join(md))
    print("\nGRID " + json.dumps({m: [[round(v, 4) for v in g.values()] for g in M[m]["grid"]] for m in M}))
    print("PATIENTS " + json.dumps({"columns": ["true", "frozen", "adapted", "mae_change"], **{
        o: [[round(float(v), 1) for v in (d["y"][:, j].mean(), keep[c]["frozen"][:, j].mean(), keep[c]["ssa_b_best"][:, j].mean(), frames["ssa_b", "best"][f"{o}_change"].iloc[n])]
            for n, (c, d) in enumerate(D.items())] for j, o in enumerate(("sbp", "dbp"))}}))
    plot(D, keep, frames, W / "reports" / f"opposite_seed{a.seed}.png")


def plot(D, keep, frames, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for j, o in enumerate(("sbp", "dbp")):
        y = [d["y"][:, j].mean() for d in D.values()]
        ax[j].scatter(y, frames["ssa_b", "best"][f"{o}_change"], s=12)
        ax[j].axhline(0, color="k", lw=.7)
        ax[j].axhline(2, color="r", lw=.7, ls="--")
        ax[j].set_xlabel(f"patient's true mean {o.upper()} (mmHg)")
        ax[j].set_ylabel("MAE change (mmHg), above 0 = worse")
    fig.suptitle("Surgery model on ICU patients, adapter SSA, best setting")
    fig.tight_layout()
    fig.savefig(out, dpi=110)


if __name__ == "__main__":
    main()
