"""Phase 4, step 4: choose the training setting of each model (rule fixed before the runs).

Chosen: lowest mean per-patient SBP + DBP MAE on the early-stopping patients of the
model's own source. The raw VitalDB development scores are shown but never choose; for
the MIMIC model they are the target domain of S1a.
Usable: on those same patients the SBP error is below the median reference and SBP
tracking is below a constant prediction, both with the 95% patient interval under 1.

    python scripts/12_select_setting.py --seed 0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ratta.config import load_config, work_path  # noqa: E402


def paired(a, b, seed, n=5000):
    d = (a - b).values
    i = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    return float(d.mean()), [float(v) for v in np.percentile(d[i].mean(1), [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = load_config(a.config)
    R, out, md = Path(cfg.paths.work_dir) / "reports", {}, ["# Training settings compared on development patients", ""]
    f = lambda r, k, ci: f"{r[k]:.2f} ({r[ci][0]:.2f}-{r[ci][1]:.2f})"
    for src in ("mimic", "vitaldb"):
        J, C = {}, {}
        for s in cfg.compared_settings:
            p = R / f"frozen_{src}_{s}_seed{a.seed}.json"
            if p.exists():
                J[s] = json.loads(p.read_text())
                c = pd.read_csv(R / f"frozen_{src}_{s}_seed{a.seed}_early_stopping_patients.csv").set_index("subject")
                C[s] = c.sbp_mae + c.dbp_mae
        if not J:
            continue
        best = min(C, key=lambda s: C[s].mean())
        o = J[best]["early_stopping_patients"]["sbp"]
        usable = o["relative_mae_ci"][1] < 1 and o["relative_tracking_ci"][1] < 1
        out[src] = {"chosen": best, "usable": bool(usable), "settings_run": list(J),
                    "missing": [s for s in cfg.compared_settings if s not in J],
                    "chosen_minus_other": {s: paired(C[best], C[s], cfg.seed) for s in C if s != best}}
        md += [f"## {src}: chosen **{best}**, usable: **{'yes' if usable else 'NO'}**", "",
               "| Setting | best epoch | SBP+DBP MAE | SBP rel. MAE | SBP rel. tracking | DBP rel. MAE | DBP rel. tracking | "
               "raw VitalDB: SBP rel. MAE | SBP rel. tracking | DBP rel. MAE |", "|" + "---|" * 10]
        for s, r in J.items():
            e, v = r["early_stopping_patients"], r.get("raw_vitaldb_development")
            row = [s, r["best_epoch"], f"{C[s].mean():.2f}"]
            row += [f(e[o], k, c) for o in ("sbp", "dbp") for k, c in (("relative_mae", "relative_mae_ci"), ("relative_tracking_mae", "relative_tracking_ci"))]
            row += [f(v["sbp"], "relative_mae", "relative_mae_ci"), f(v["sbp"], "relative_tracking_mae", "relative_tracking_ci"),
                    f(v["dbp"], "relative_mae", "relative_mae_ci")] if v else ["", "", ""]
            md.append("| " + " | ".join(map(str, row)) + " |")
        md += ["", "Chosen minus each other setting, mean per-patient SBP+DBP MAE (95% interval): "
               + "; ".join(f"{s} {d:+.2f} ({c[0]:+.2f} to {c[1]:+.2f})" for s, (d, c) in out[src]["chosen_minus_other"].items()), ""]
        if out[src]["missing"]:
            md += [f"Not run or failed: {', '.join(out[src]['missing'])}", ""]
    md += ["The early-stopping patients also choose the epoch and the setting, so their numbers are slightly optimistic."]
    work_path(cfg, "reports", "settings.json").write_text(json.dumps(out, indent=1))
    work_path(cfg, "reports", "settings.md").write_text("\n".join(md))
    print("\n".join(md))
    plot(R, cfg, a.seed)


def plot(R, cfg, seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    for x, src in zip(ax, ("mimic", "vitaldb")):
        for s in cfg.compared_settings:
            p = R / f"frozen_{src}_{s}_seed{seed}.json"
            if p.exists():
                l = json.loads(p.read_text())["log"]
                x.plot([q["epoch"] for q in l], [q["val_sbp_mae"] + q["val_dbp_mae"] for q in l], ".-", label=s)
                x.legend(fontsize=8)
        x.set_title(f"{src}: early-stopping patients")
        x.set_xlabel("epoch")
        x.set_ylabel("SBP + DBP MAE (mmHg)")
    fig.tight_layout()
    fig.savefig(R / "settings.png", dpi=110)


if __name__ == "__main__":
    main()
