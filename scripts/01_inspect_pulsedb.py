"""Phase 1, step 1: inspect PulseDB subset files before fixing any assumption.

Reports, per file: fields (shape, dtype, MATLAB class), segment count, guessed
field roles, channel roles inferred from the data, a label sanity check
(provided SBP/DBP vs the ABP channel), and any field that could carry time order.

    python scripts/01_inspect_pulsedb.py [--config configs/fasttrack.yaml] [--sample 500]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ratta.config import load_config, work_path  # noqa: E402
from ratta.io.pulsedb import PulseDBSubset, guess_fields, identify_channels  # noqa: E402

TIME_HINTS = ("time", "seg", "idx", "index", "start", "order", "clip", "t")


def inspect_file(path: Path, group: str, n_sample: int, rng) -> dict:
    rep = {"file": path.name, "size_gb": round(path.stat().st_size / 1e9, 2)}
    with PulseDBSubset(path, group) as s:
        infos = s.fields()
        rep["fields"] = [vars(fi) for fi in infos]
        rep["n_segments"] = s.n
        roles = guess_fields(infos)
        rep["guessed_fields"] = roles
        rep["possible_time_order_fields"] = [
            fi.name for fi in infos
            if any(h == fi.name.lower() or (len(h) > 1 and h in fi.name.lower()) for h in TIME_HINTS)
            and fi.name != roles.get("signals")]
        if roles["subject"]:
            subj = s.read_vector(roles["subject"])
            subj = [str(x) for x in subj]
            rep["n_subjects"] = len(set(subj))
            rep["subject_examples"] = sorted(set(subj))[:10]
            # are each subject's segments contiguous in file order?
            change = sum(1 for a, b in zip(subj, subj[1:]) if a != b)
            rep["subject_runs"] = change + 1
            rep["subjects_contiguous"] = (change + 1) == len(set(subj))
            _, counts = np.unique(subj, return_counts=True)
            rep["segments_per_subject"] = {"min": int(counts.min()), "median": float(np.median(counts)),
                                           "max": int(counts.max())}
        if roles["signals"]:
            rep["signal_shape_matlab"] = s.signal_shape(roles["signals"])
            idx = np.sort(rng.choice(s.n, size=min(n_sample, s.n), replace=False))
            sig = s.read_signals(roles["signals"], idx)
            ch = identify_channels(sig)
            rep["channels"] = ch
            a = ch["guess"]["abp"]
            if a is not None and roles["sbp"] and roles["dbp"]:
                sbp = s.read_vector(roles["sbp"])[idx]
                dbp = s.read_vector(roles["dbp"])[idx]
                mx = np.nanmax(sig[:, a, :], axis=1)
                mn = np.nanmin(sig[:, a, :], axis=1)
                rep["label_check"] = {
                    "median(SBP_label - max(ABP))": float(np.nanmedian(sbp - mx)),
                    "median(DBP_label - min(ABP))": float(np.nanmedian(dbp - mn)),
                    "SBP_label_range": [float(np.nanmin(sbp)), float(np.nanmax(sbp))],
                    "DBP_label_range": [float(np.nanmin(dbp)), float(np.nanmax(dbp))],
                    "note": "labels are means of beat values (PulseDB); expect SBP label slightly below window max",
                }
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--sample", type=int, default=500)
    ap.add_argument("--files", nargs="*", help="explicit .mat paths (default: all in the PulseDB dirs)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    rng = np.random.default_rng(cfg.seed)
    if args.files:
        files = [Path(f) for f in args.files]
    else:
        files = []
        for d in (cfg.paths.pulsedb_vitaldb_dir, cfg.paths.pulsedb_mimic_dir):
            if d and Path(d).exists():
                files += sorted(Path(d).rglob("*.mat"))
    if not files:
        sys.exit("no .mat files found; check paths in the config")
    reports = []
    for f in files:
        print(f"inspecting {f} ...", flush=True)
        try:
            reports.append(inspect_file(f, cfg.pulsedb.subset_group, args.sample, rng))
        except Exception as e:  # report and continue
            reports.append({"file": f.name, "error": repr(e)})
        print(json.dumps(reports[-1], indent=1, default=str)[:3000])
    out = work_path(cfg, "reports", "pulsedb_inspection.json")
    out.write_text(json.dumps(reports, indent=1, default=str))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
