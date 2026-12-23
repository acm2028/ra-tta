"""Phase 1, step 4: BP targets and ECG->arterial alignment check per raw case (plan 6.3).

For each case: arterial beats -> beat SBP/DBP -> 10-s window medians with the
rejection rules; ECG R-peaks -> R-to-arterial-upstroke lag -> alignment check.
Output: <work>/targets/<caseid>.parquet (one row per 10-s window, time ordered)
and reports/targets_summary.csv.

    python scripts/04_make_targets.py [--config ...] [--limit 3] [--workers 2]
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ratta.config import load_config, work_path  # noqa: E402
from ratta.data.split import load_split  # noqa: E402
from ratta.io.vitaldb_raw import load_case_npz  # noqa: E402
from ratta.signal.abp import detect_abp_beats, window_targets  # noqa: E402
from ratta.signal.ecg import alignment_check, ecg_to_art_lags, r_peaks  # noqa: E402
from ratta.signal.filters import windows  # noqa: E402


def process_case(args):
    caseid, group, cfg = args
    raw_dir = Path(cfg.paths.work_dir) / "raw_vitaldb"
    out = Path(cfg.paths.work_dir) / "targets" / f"{caseid}.parquet"
    p = raw_dir / f"{caseid}.npz"
    if not p.exists():
        return {"caseid": caseid, "group": group, "status": "no_raw_file"}
    d = load_case_npz(p)
    fs = cfg.vitaldb.fs_native
    art, ecg = d["art"].astype(np.float64), d["ecg"].astype(np.float64)
    L = int(cfg.window.window_s * fs)
    starts = windows(len(art), fs, cfg.window.window_s)
    beats = detect_abp_beats(art, fs, cfg.targets.min_beat_interval_s)
    rows = window_targets(art, fs, starts, L, cfg.targets, beats)
    df = pd.DataFrame(rows)
    df.insert(0, "caseid", caseid)
    df["t_start_s"] = df.start / fs + float(d["t0_s"])        # seconds from file start
    df["minute"] = (df.start // (60 * fs)).astype(int)
    rpk = r_peaks(ecg, fs)
    lags = ecg_to_art_lags(rpk, beats["upstroke"], fs)
    al = alignment_check(rpk, lags, fs, cfg.alignment)
    df["case_alignment_pass"] = al["pass"]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    valid = df.reject.isna()
    return {"caseid": caseid, "group": group, "status": "ok",
            "hours": round(len(art) / fs / 3600, 2), "n_windows": int(len(df)),
            "valid_target_frac": round(float(valid.mean()), 3),
            "sbp_median": float(df.sbp.median()) if valid.any() else np.nan,
            "sbp_p5_p95": [float(df.sbp.quantile(.05)), float(df.sbp.quantile(.95))] if valid.any() else None,
            "reject_counts": df.reject.value_counts().to_dict(),
            "n_rpeaks": int(len(rpk)), "n_art_beats": int(len(beats["peak"])),
            **{f"align_{k}": v for k, v in al.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--group", choices=("dev", "test"), help="default: both")
    args = ap.parse_args()
    cfg = load_config(args.config)
    split = load_split(Path(cfg.paths.work_dir))
    jobs = [(c, g, cfg) for g in ([args.group] if args.group else ("dev", "test")) for c in split["raw_vitaldb_cases"][g]]
    if args.limit:
        jobs = jobs[: args.limit]
    res = []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, r in enumerate(ex.map(process_case, jobs), 1):
            res.append(r)
            print(f"[{i}/{len(jobs)}] {r['caseid']} {r['status']} valid={r.get('valid_target_frac')} "
                  f"align={r.get('align_pass')} lag={r.get('align_median_lag_s')}", flush=True)
    summ = pd.DataFrame(res)
    summ.to_csv(work_path(cfg, "reports", "targets_summary.csv"), index=False)
    print(json.dumps({"cases": len(summ), "ok": int((summ.status == "ok").sum()),
                      "alignment_pass": int(summ.get("align_pass", pd.Series(dtype=bool)).fillna(False).sum())},
                     indent=1))


if __name__ == "__main__":
    main()
