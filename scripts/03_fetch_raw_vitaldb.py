"""Phase 1, step 3: download raw VitalDB dev and test cases (ECG_II, PLETH, ART
at 500 Hz, plus infusion-rate tracks at 1 Hz for analysis only).

Resumable: finished cases are skipped. Output: <work>/raw_vitaldb/<caseid>.npz/.json

    python scripts/03_fetch_raw_vitaldb.py [--config ...] [--limit 3]
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ratta.config import load_config, work_path  # noqa: E402
from ratta.data.split import load_split  # noqa: E402
from ratta.io.vitaldb_raw import extract_case, infusion_tracks, load_track_index  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--limit", type=int, default=None, help="only the first N cases (smoke test)")
    ap.add_argument("--group", choices=("dev", "test"), help="default: both")
    args = ap.parse_args()
    cfg = load_config(args.config)
    split = load_split(Path(cfg.paths.work_dir))
    trks = load_track_index(work_path(cfg, "cache", "vitaldb_trks.csv"))
    cases = [c for g in ([args.group] if args.group else ("dev", "test")) for c in split["raw_vitaldb_cases"][g]]
    if args.limit:
        cases = cases[: args.limit]
    out_dir = work_path(cfg, "raw_vitaldb", "x").parent
    tracks = dict(cfg.vitaldb.tracks)

    def job(c):
        return extract_case(c, tracks, infusion_tracks(trks, c, cfg.vitaldb.infusion_track_regex),
                            out_dir, fs=cfg.vitaldb.fs_native)

    metas = []
    with ThreadPoolExecutor(cfg.vitaldb.download_workers) as ex:
        futs = {ex.submit(job, c): c for c in cases}
        for i, f in enumerate(as_completed(futs), 1):
            m = f.result()
            metas.append(m)
            status = "ok" if m.get("ok") else f"FAILED: {m.get('error')}"
            print(f"[{i}/{len(cases)}] case {m['caseid']}: {status} "
                  f"{m.get('duration_s', 0) / 3600:.2f} h", flush=True)
    summ = {"n": len(metas), "ok": sum(bool(m.get("ok")) for m in metas),
            "failed": [m["caseid"] for m in metas if not m.get("ok")],
            "hours_total": round(sum(m.get("duration_s", 0) for m in metas) / 3600, 1)}
    work_path(cfg, "reports", "raw_fetch_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
