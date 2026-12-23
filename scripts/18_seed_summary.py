"""The same experiments with the models of every seed that is present: does the harm hold when only the
random start of the training changes, and does it hit the same patients? Development patients only.

For the final run on test patients each method gets one setting for all seeds: the lowest mean
per-patient SBP + DBP MAE averaged over the seeds (rule fixed 2026-12-23, before seeds 1 and 2).

    python scripts/18_seed_summary.py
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

SCEN = {"S1a: ICU model on surgery patients": ("phase5", "mimic", "mimic"), "S1b: surgery model on ICU patients": ("opposite", None, "opposite"),
        "Same source: surgery model on surgery patients": ("phase5", "vitaldb", "vitaldb")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    R, h, out, md = Path(cfg.paths.work_dir) / "reports", cfg.harm.h_mmhg, {}, ["# All seeds, development patients", ""]
    for name, (file, key, tag) in SCEN.items():
        J = {s: json.loads(f.read_text()) for s in cfg.train.seeds if (f := R / f"{file}_seed{s}.json").exists()}
        J = {s: (v[key] if key else v) for s, v in J.items() if key is None or key in v}
        if not J:
            md += [f"## {name}", "", "no results here", ""]
            continue
        out[name] = {"seeds": list(J), "usable": {s: v["usable"] for s, v in J.items()}, "methods": {}}
        md += [f"## {name} (seeds {', '.join(map(str, J))})", "", "Model usable by the fixed rule: " + ", ".join(f"seed {s} {'yes' if v['usable'] else 'NO'}" for s, v in J.items()), "",
               "| Method, best setting of each seed | seed | setting | SBP frozen, change (95% CI) | DBP frozen, change (95% CI) | harmed | improved | SBP moved toward source mean | SBP harm by BP end, AUROC |",
               "|" + "---|" * 9]
        for m in next(iter(J.values()))["methods"]:
            bad = {}
            for s, v in J.items():
                q = v["methods"][m]["best"]
                S = pd.read_csv(R / f"tta_{tag}_{m}_best_seed{s}.csv")
                bad[s] = set(S.caseid[(S[["sbp_change", "dbp_change"]] > h).any(axis=1)])
                f = lambda o: f"{q[o]['frozen_mae']:.1f}, {q[o]['mean_change']:+.2f} ({q[o]['mean_change_ci'][0]:+.2f} to {q[o]['mean_change_ci'][1]:+.2f})"
                d = q["direction"]["sbp"]
                md.append(f"| {m} | {s} | " + ", ".join(f"{x} {y:g}" for x, y in q["setting"].items()) + f" | {f('sbp')} | {f('dbp')} | {q['either']['harmed_n']}/{q['patients']} ({q['either']['harmed']:.0%}) | "
                          f"{q['either']['improved']:.0%} | {d['share_moved_toward_source_mean']:.0%} | " + (f"{d['auroc']:.2f} ({d['auroc_ci'][0]:.2f}-{d['auroc_ci'][1]:.2f})" if "auroc" in d else f"only {d['harmed']} harmed") + " |")
            G = pd.concat([pd.DataFrame(v["methods"][m]["grid"]).assign(seed=s) for s, v in J.items()])
            n = next(iter(J.values()))["methods"][m]["best"]["patients"]
            g = G.groupby(["lr", "steps", "var_frac"]).agg(mae=("mae", "mean"), change=("change", "mean"), harmed=("harmed", list)).reset_index()
            b = g.loc[g.mae.idxmin()]
            out[name]["methods"][m] = {"one_setting_for_all_seeds": {"lr": float(b.lr), "steps": int(b.steps), "var_frac": float(b.var_frac)}, "mean_change_sbp_plus_dbp": float(b.change),
                                       "harmed_per_seed": [int(x) for x in b.harmed], "patients": int(n), "harmed_in_every_seed": len(set.intersection(*bad.values())), "harmed_in_any_seed": len(set.union(*bad.values()))}
        md += [""]
        for m, q in out[name]["methods"].items():
            md.append(f"- {m}: one setting for all seeds {q['one_setting_for_all_seeds']}: SBP + DBP change {q['mean_change_sbp_plus_dbp']:+.2f}, harmed per seed {q['harmed_per_seed']} of {q['patients']}. "
                      f"With each seed's own best setting, {q['harmed_in_every_seed']} patients are harmed in every seed and {q['harmed_in_any_seed']} in at least one.")
        md += [""]
    work_path(cfg, "reports", "seeds.json").write_text(json.dumps(out, indent=1))
    work_path(cfg, "reports", "seeds.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
