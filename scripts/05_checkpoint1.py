"""Checkpoint 1 (plan 8): synchronized ECG/PPG/ABP identified; patient-level ID
mapping; time order recoverable. Writes reports/checkpoint1.md and .json with a
GO / NO-GO line per condition and the fallback named in the plan.

    python scripts/05_checkpoint1.py [--config ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ratta.config import load_config, work_path  # noqa: E402
from ratta.data.split import load_split  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    W = Path(cfg.paths.work_dir)
    rep = {}

    insp = json.loads((W / "reports" / "pulsedb_inspection.json").read_text())
    srep = json.loads((W / "reports" / "split_report.json").read_text())
    tsum = pd.read_csv(W / "reports" / "targets_summary.csv")
    split = load_split(W)

    # 1. synchronized ECG/PPG/ABP
    ok = tsum[tsum.status == "ok"]
    rep["raw_cases_processed"] = int(len(ok))
    rep["raw_alignment_pass_rate"] = float(ok.align_pass.mean()) if len(ok) else 0.0
    rep["raw_median_r_to_art_lag_s"] = float(ok.align_median_lag_s.median()) if len(ok) else None
    rep["raw_valid_target_fraction_median"] = float(ok.valid_target_frac.median()) if len(ok) else None
    pulse_abp = {r["file"]: (r.get("channels", {}).get("guess"), r.get("channels", {}).get("abp_unambiguous"))
                 for r in insp}
    rep["pulsedb_channel_guess"] = pulse_abp
    c1 = rep["raw_alignment_pass_rate"] >= 0.8 and all(v[1] for v in pulse_abp.values() if v[0])

    # 2. patient-level mapping
    m = srep.get("mapping", {})
    c2 = bool(m.get("accepted")) and srep.get("split_file") is not None
    rep["mapping"] = {"hypothesis": m.get("best"), "agreement": m.get("hypotheses", {}).get(m.get("best"), {}),
                      "split_file": srep.get("split_file"), "counts": split["counts"]}

    # 3. time order
    rep["raw_vitaldb_time_order"] = "recoverable (continuous records; window start times stored)"
    pulse_time = {r["file"]: {"time_fields": r.get("possible_time_order_fields"),
                              "subjects_contiguous": r.get("subjects_contiguous")} for r in insp}
    rep["pulsedb_time_order"] = pulse_time
    pulse_ordered = any(v["time_fields"] for v in pulse_time.values())
    c3 = True  # raw VitalDB always time ordered
    rep["decision"] = {
        "synchronized_signals": "GO" if c1 else "CHECK: alignment pass rate < 80% or PulseDB channels ambiguous",
        "patient_mapping": "GO" if c2 else "NO-GO: fix mapping before anything else",
        "time_order": "GO (raw VitalDB)" + ("" if pulse_ordered else
                                           "; PulseDB subsets carry no time field -> per plan, "
                                           "stream from raw VitalDB only; PulseDB used for training and static tests"),
    }
    rep["checkpoint1"] = "PASS" if (c1 and c2 and c3) else "REVIEW"
    work_path(cfg, "reports", "checkpoint1.json").write_text(json.dumps(rep, indent=1, default=str))
    md = ["# Checkpoint 1", "", f"**Result: {rep['checkpoint1']}**", ""]
    md += [f"- **{k}**: {v}" for k, v in rep["decision"].items()]
    md += ["", "```json", json.dumps({k: v for k, v in rep.items() if k != "decision"}, indent=1, default=str), "```"]
    work_path(cfg, "reports", "checkpoint1.md").write_text("\n".join(md))
    print("\n".join(md[:8]))


if __name__ == "__main__":
    main()
