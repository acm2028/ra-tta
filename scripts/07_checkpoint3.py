"""Phase 3 and checkpoint 3 (plan 5.8, 8): does the witness follow SBP changes?

Development patients only. For each patient: Spearman correlation between
minute-to-minute witness and SBP changes, on the minutes after the calibration
period (when the witness would be in use). Variant 2-3 weights are calibrated
leave-one-patient-out, so no patient's own SBP enters its witness.

Decision rows use only the pre-specified variants and thresholds. Rows marked
'diagnostic' explain the result and never decide it.

    python scripts/07_checkpoint3.py [--config ...]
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
from ratta.data.split import load_split  # noqa: E402
from ratta.witness import (bootstrap_median, center_scale, combine, concordance, prepare,  # noqa: E402
                           standardize, weights)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    cfg = load_config(ap.parse_args().config)
    W, C = cfg.witness, cfg.checkpoint3
    work = Path(cfg.paths.work_dir)
    dev = load_split(work)["raw_vitaldb_cases"]["dev"]
    feats = ["pat"] + list(W.features)
    other = "upstroke" if W.fiducial == "foot" else "foot"
    recs, abstain = {}, []
    for c in dev:
        p = work / "minutes" / f"{c}.parquet"
        if not p.exists():
            continue
        M = prepare(pd.read_parquet(p), W)
        if M is None:
            abstain.append(c)
        else:
            recs[c] = M
    ids = list(recs)
    print(f"{len(ids)} development patients with a calibrated witness, {len(abstain)} abstain")
    cs = {c: center_scale(recs[c], feats) for c in ids}
    on = {c: recs[c][recs[c].online] for c in ids}
    R = pd.DataFrame({f: {c: concordance(on[c].minute, on[c][f], on[c].sbp, W)[0] for c in ids} for f in feats})
    mads = pd.DataFrame({f: {c: cs[c][f][1] for c in ids} for f in feats})

    rows, folds = [], []
    for c in ids:
        tr = [i for i in ids if i != c]
        floors = {f: max(float(np.nanpercentile(mads.loc[tr, f], W.s_floor_pct)), 1e-9) for f in feats}
        Z = standardize(on[c], cs[c], floors)
        beta = weights(R.loc[tr], W)
        folds.append(beta)
        ppg = {f: b for f, b in beta.items() if f != "pat"}
        w = {"1 PAT only": -Z["pat"], "2 PPG morphology": combine(Z, ppg),
             "3 combined": combine(Z, beta, need=("pat",)) if ppg else pd.Series(np.nan, index=Z.index)}
        o = on[c]
        r = {"caseid": c, "online_minutes": len(o), "sbp_sd": float(o.sbp.std()),
             "pat_coverage": float(o.pat.notna().mean()) if len(o) else np.nan}
        for v, x in w.items():
            r[v], r[f"pairs {v}"] = concordance(o.minute, x, o.sbp, W)
            r[f"cover {v}"] = float(x.notna().mean()) if len(o) else np.nan
        flag = o.timing_flag.astype(bool)
        r["diag: PAT, other fiducial"] = concordance(o.minute, -o[f"pat_{other}"].where(~flag), o.sbp, W)[0]
        r["diag: ECG-to-arterial timing"] = concordance(o.minute, -o[f"art_{W.fiducial}"], o.sbp, W)[0]
        # 5-minute blocks: slower changes, less timing noise
        b5 = pd.DataFrame({"b": o.minute // 5, "w": -o.pat, "s": o.sbp}).dropna().groupby("b").agg(
            w=("w", "median"), s=("s", "median"), n=("w", "size"))
        b5 = b5[b5.n >= 3]
        r["diag: PAT, 5-min blocks"] = concordance(b5.index, b5.w, b5.s, {**W, "min_pairs": 10})[0]
        rows.append(r)
    P = pd.DataFrame(rows)
    P.to_csv(work_path(cfg, "reports", "witness_per_patient.csv"), index=False)

    res = []
    for v in ("1 PAT only", "2 PPG morphology", "3 combined", "diag: PAT, other fiducial",
              "diag: ECG-to-arterial timing", "diag: PAT, 5-min blocks"):
        x = P[v].dropna()
        lo, hi = bootstrap_median(x, C.n_boot, cfg.seed)
        r = {"variant": v, "patients": len(x), "median_rho": float(x.median()) if len(x) else np.nan,
             "ci_low": lo, "ci_high": hi, "reversed_frac": float((x <= C.reversed_rho).mean()) if len(x) else np.nan,
             "share_above_0.2": float((x > 0.2).mean()) if len(x) else np.nan}
        if not v.startswith("diag"):
            uses_pat = v != "2 PPG morphology"
            r["coverage"] = float(P["pat_coverage" if uses_pat else f"cover {v}"].median())
            r["conditions"] = {"a_patients": len(x) >= C.min_patients,
                               "b_coverage": bool(r["coverage"] >= C.min_pat_coverage) if uses_pat else True,
                               "c_concordance": bool(lo > C.rho_lower_bound),
                               "d_reversed": bool(len(x) and r["reversed_frac"] <= C.max_reversed_frac)}
            r["pass"] = all(r["conditions"].values())
        res.append(r)
    full = weights(R, W)
    keep = {f: sum(f in b for b in folds) / max(1, len(folds)) for f in feats}
    passed = [r["variant"] for r in res if r.get("pass")]
    out = {"checkpoint3": "PASS" if passed else "FAIL: use the plan's fallback", "passing_variants": passed,
           "fiducial": W.fiducial, "abstaining_cases": abstain, "beta_all_development": full,
           "feature_kept_in_folds": keep, "feature_rho_median": R.median().to_dict(),
           "feature_patients": R.notna().sum().to_dict(), "variants": res}
    work_path(cfg, "reports", "checkpoint3.json").write_text(json.dumps(out, indent=1, default=float))
    f2 = lambda z: "n/a" if z is None or not np.isfinite(z) else f"{z:.2f}"
    yn = lambda b: "yes" if b else "NO"
    md = ["# Checkpoint 3: does the witness follow SBP changes?", "", f"**Result: {out['checkpoint3']}**", "",
          "| Variant | patients | median rho (95% CI) | rho > 0.2 | reversed | a | b | c | d | pass |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        k = r.get("conditions")
        md.append(f"| {r['variant']} | {r['patients']} | {f2(r['median_rho'])} ({f2(r['ci_low'])} to {f2(r['ci_high'])}) | "
                  f"{f2(r['share_above_0.2'])} | {f2(r['reversed_frac'])} | "
                  + (" | ".join(yn(z) for z in k.values()) + f" | {yn(r['pass'])} |" if k else "| | | | |"))
    md += ["", f"a: at least {C.min_patients} patients. b: PAT in at least {C.min_pat_coverage:.0%} of adaptation-level minutes. "
           f"c: lower bound of the median above {C.rho_lower_bound}. d: at most {C.max_reversed_frac:.0%} of patients with rho <= {C.reversed_rho}.",
           "Rows starting with 'diag' never decide the result.", "",
           "| Feature | median rho with SBP change | patients | kept in folds |", "|---|---|---|---|"]
    md += [f"| {f} | {f2(R[f].median())} | {R[f].notna().sum()} | {keep[f]:.0%} |" for f in feats]
    work_path(cfg, "reports", "checkpoint3.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
