"""Phase 4, step 2: raw VitalDB cases as model-ready, time-ordered streams.

One file per case with every 10-s window: model input at 125 Hz, quality level
(plan 5.2), minute, and the reference targets for offline scoring. Cases that failed
the ECG-to-arterial alignment check are left out of scoring (plan 6.3).

    python scripts/09_build_streams.py [--group dev] [--workers 4] [--limit 3]
"""
from __future__ import annotations

import argparse
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ratta.config import load_config, work_path  # noqa: E402
from ratta.data.split import load_split  # noqa: E402
from ratta.io.vitaldb_raw import load_case_npz  # noqa: E402
from ratta.signal.filters import model_input, resample_500_to_125, windows  # noqa: E402
from ratta.signal.quality import window_quality  # noqa: E402

LEVELS = ("abstain", "inference", "adaptation")


def job(args):
    warnings.filterwarnings("ignore")
    c, cfg = args
    W, fs = Path(cfg.paths.work_dir), cfg.vitaldb.fs_native
    d = load_case_npz(W / "raw_vitaldb" / f"{c}.npz")
    L, l = int(cfg.window.window_s * fs), int(cfg.window.window_s * cfg.window.fs_model)
    st = windows(len(d["ecg"]), fs, cfg.window.window_s)
    x, lev = np.zeros((len(st), 2, l), np.float16), np.zeros(len(st), np.int8)
    for w, s in enumerate(st):
        q = window_quality(d["ecg"][s:s + L].astype(float), d["ppg"][s:s + L].astype(float), fs, cfg)
        if q["level"] == "abstain":
            continue
        v, ok = model_input(resample_500_to_125(q["ecg"]), resample_500_to_125(q["ppg_filled"]), cfg)
        if ok:
            x[w], lev[w] = v, LEVELS.index(q["level"])
    t = pd.read_parquet(W / "targets" / f"{c}.parquet")
    if len(t) != len(st) or not np.array_equal(t.start.values, st):
        raise RuntimeError(f"case {c}: targets and windows do not line up")
    out = W / "streams" / f"{c}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, x=x, level=lev, y=t[["sbp", "dbp"]].values.astype(np.float32), minute=t.minute.values.astype(np.int32))
    return c, len(st), float((lev > 0).mean()), float(((lev > 0) & t.sbp.notna().values).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--group", choices=("dev", "test"), default="dev")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    cfg = load_config(a.config)
    cases = load_split(Path(cfg.paths.work_dir))["raw_vitaldb_cases"][a.group]
    s = pd.read_csv(work_path(cfg, "reports", "targets_summary.csv")).set_index("caseid")
    cases = [c for c in cases if c in s.index and str(s.align_pass.get(c)) == "True"][: a.limit]
    res = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(job, [(c, cfg) for c in cases]):
            res.append(r)
            print(f"[{len(res)}/{len(cases)}] case {r[0]}: {r[1]} windows, {r[2]:.0%} readable, {r[3]:.0%} scored", flush=True)
    R = pd.DataFrame(res, columns=["caseid", "windows", "readable_frac", "scored_frac"])
    R.to_csv(work_path(cfg, "reports", f"streams_{a.group}.csv"), index=False)
    print(R.describe().loc[["min", "50%", "max"]].round(3).to_string())


if __name__ == "__main__":
    main()
