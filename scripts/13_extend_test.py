"""Phase 7 data, step 1: more raw VitalDB test cases (vitaldb.n_test_cases_total), chosen without
BP information, before any test result exists. Every patient already in the split keeps the group.

    python scripts/13_extend_test.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ratta.config import load_config, work_path  # noqa: E402
from ratta.data.split import add_test_cases, load_split, save_split  # noqa: E402
from ratta.io.vitaldb_raw import cases_with_tracks, load_clinical, load_track_index  # noqa: E402

if __name__ == "__main__":
    cfg = load_config()
    V, old = cfg.vitaldb, load_split(Path(cfg.paths.work_dir))
    if not any(p.startswith("mimic:") for p in old["patients"]):
        sys.exit("this split has no MIMIC patients: attach the output of phase 4a, not phase 1")
    eligible = cases_with_tracks(load_track_index(work_path(cfg, "cache", "vitaldb_trks.csv")),
                                 [V.tracks.ecg, V.tracks.ppg, V.tracks.art])
    doc = add_test_cases(old, load_clinical(work_path(cfg, "cache", "vitaldb_cases.csv")), eligible,
                         V.n_test_cases_total, V.min_case_hours, cfg.seed)
    moved = [p for p, g in old["patients"].items() if doc["patients"].get(p) != g]
    if moved or doc["raw_vitaldb_cases"]["dev"] != old["raw_vitaldb_cases"]["dev"]:
        sys.exit(f"{len(moved)} patients would change group: {moved[:3]}")
    out = save_split(doc, work_path(cfg, "splits", "split.json"))
    rep = {"from": old["sha1"][:8], "split_file": out.name, "test_cases_before": len(old["raw_vitaldb_cases"]["test"]),
           "test_cases": len(doc["raw_vitaldb_cases"]["test"]), "patients": doc["counts"]}
    work_path(cfg, "reports", "test_extension.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
