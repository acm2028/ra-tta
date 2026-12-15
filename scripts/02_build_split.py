"""Phase 1, step 2: patient mapping and the versioned patient-level split.

1. Read PulseDB-VitalDB subject ids and demographics (training + CalFree test).
2. Verify the id -> caseid (or subjectid) correspondence against the VitalDB
   clinical table; stop if agreement is below the configured threshold.
3. Groups: PulseDB-VitalDB training patients -> train; CalFree test -> test;
   raw VitalDB dev (fresh patients) and test cases chosen without BP information.
4. MIMIC subjects (if their files are available) split by subject id.
5. Save splits/split_<sha>.json and assert zero patient overlap.

    python scripts/02_build_split.py [--config ...] [--mimic-subjects file.txt]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ratta.config import config_hash, load_config, work_path  # noqa: E402
from ratta.data.mapping import map_pulsedb_vitaldb, per_subject_demographics  # noqa: E402
from ratta.data.split import (assign, build_split_doc, save_split, select_raw_cases,  # noqa: E402
                              split_mimic)
from ratta.io.pulsedb import PulseDBSubset, guess_fields  # noqa: E402
from ratta.io.vitaldb_raw import cases_with_tracks, check_clinical, load_clinical, load_track_index  # noqa: E402


def subject_table(path: Path, cfg) -> pd.DataFrame:
    with PulseDBSubset(path, cfg.pulsedb.subset_group) as s:
        guessed = guess_fields(s.fields())
        f = {k: (cfg.pulsedb.fields.get(k) or guessed.get(k)) for k in guessed}
        missing = [k for k in ("subject", "age", "gender") if not f[k]]
        if missing:
            raise KeyError(f"{path.name}: cannot find fields {missing}; set pulsedb.fields in the config")
        vec = {k: (s.read_vector(f[k]) if f[k] else [np.nan] * s.n)
               for k in ("subject", "age", "gender", "height", "weight")}
    return per_subject_demographics(vec["subject"], vec["age"], vec["gender"], vec["height"], vec["weight"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--mimic-subjects", help="text file, one MIMIC subject id per line")
    args = ap.parse_args()
    cfg = load_config(args.config)
    report = {"config_hash": config_hash(cfg)}

    clin = load_clinical(work_path(cfg, "cache", "vitaldb_cases.csv"))
    trks = load_track_index(work_path(cfg, "cache", "vitaldb_trks.csv"))
    report["clinical"] = check_clinical(clin)

    vdir = Path(cfg.paths.pulsedb_vitaldb_dir)
    tables = {}
    for role, fname in (("train", cfg.pulsedb.vitaldb_train_file), ("test", cfg.pulsedb.vitaldb_calfree_test_file)):
        p = next(iter(vdir.rglob(fname)), None)
        if p is None:
            sys.exit(f"{fname} not found under {vdir}")
        tables[role] = subject_table(p, cfg)
        tables[role]["pulsedb_role"] = role
    subj = pd.concat(tables.values(), ignore_index=True)
    report["pulsedb_subjects"] = {r: int(len(t)) for r, t in tables.items()}
    report["pulsedb_inconsistent_age_within_subject"] = int((~subj.age_consistent).sum())

    mapping, mrep = map_pulsedb_vitaldb(subj, clin, cfg.mapping)
    mapping["pulsedb_role"] = subj.pulsedb_role.values
    report["mapping"] = mrep
    mapping.to_csv(work_path(cfg, "splits", "pulsedb_vitaldb_mapping.csv"), index=False)
    print(json.dumps(mrep, indent=1))
    if not mrep["accepted"]:
        work_path(cfg, "reports", "split_report.json").write_text(json.dumps(report, indent=1, default=str))
        sys.exit("ID mapping NOT verified (agreement below threshold). Inspect pulsedb_vitaldb_mapping.csv; "
                 "do not build a split on an unverified mapping.")

    mapping = mapping.dropna(subset=["vitaldb_patient"])
    mapping["pkey"] = "vitaldb:" + mapping.vitaldb_patient.astype(int).astype(str)
    groups = {"train": set(mapping.loc[mapping.pulsedb_role == "train", "pkey"]),
              "test": set(mapping.loc[mapping.pulsedb_role == "test", "pkey"])}
    clash = groups["train"] & groups["test"]
    report["pulsedb_train_test_patient_clash"] = sorted(clash)
    if clash:
        sys.exit(f"{len(clash)} patients in both PulseDB training and CalFree test: {sorted(clash)[:5]}")
    taken = assign(groups)

    t = cfg.vitaldb.tracks
    eligible = cases_with_tracks(trks, [t.ecg, t.ppg, t.art])
    report["raw_cases_with_ecg_ppg_art"] = len(eligible)
    dev_cases, test_cases = select_raw_cases(
        clin, eligible, taken, cfg.vitaldb.n_dev_cases, cfg.vitaldb.n_test_cases,
        cfg.vitaldb.min_case_hours, cfg.seed, cfg.vitaldb.one_case_per_patient)
    chosen = set(dev_cases) | set(test_cases)
    case_patient = {int(r.caseid): f"vitaldb:{int(r.subjectid)}" for r in clin.itertuples()
                    if int(r.caseid) in chosen}
    groups.setdefault("dev", set()).update(case_patient[c] for c in dev_cases)
    groups["test"].update(case_patient[c] for c in test_cases)

    if args.mimic_subjects:
        subs = [l.strip() for l in Path(args.mimic_subjects).read_text().splitlines() if l.strip()]
        for g, pats in split_mimic(subs, cfg.split.mimic_n_train, cfg.split.mimic_n_dev, cfg.seed).items():
            groups.setdefault(g, set()).update(pats)
        report["mimic_subjects_available"] = len(set(subs))
    else:
        report["mimic"] = "not yet available; split is extended when MIMIC files are prepared"

    pg = assign(groups)
    doc = build_split_doc(pg, {"dev": dev_cases, "test": test_cases}, case_patient,
                          meta={"config_hash": config_hash(cfg), "config_version": cfg.version,
                                "seed": cfg.seed, "mapping_hypothesis": mrep["best"],
                                "mapping_agreement": mrep["hypotheses"][mrep["best"]]["agreement"]})
    out = save_split(doc, work_path(cfg, "splits", "split.json"))
    report["split_file"] = out.name
    report["counts"] = doc["counts"]
    work_path(cfg, "reports", "split_report.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report["counts"], indent=1), "\nwrote", out)


if __name__ == "__main__":
    main()
