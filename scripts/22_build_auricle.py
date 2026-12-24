"""Test C, data only: Auricle sessions as model-ready streams, once with the ear PPG and once with the
finger PPG. No model is loaded here, so the yields can be seen before the rules of test C are fixed.

- 1 kHz -> 500 Hz, then exactly the steps used for raw VitalDB (script 09).
- Reference BP: beats of the continuous finger-cuff pressure (channel NIBP) with the same rules as for the
  arterial line. A window counts only if the monitor marks all of it as calibrated. The monitor's own
  Systolic_BP and Diastolic_BP are compared, not used.
- If a PPG site is recorded upside down (its pulses fall faster than they rise in most sessions), it is
  turned over for all sessions. This uses the pulse shape only, never BP.

    python scripts/22_build_auricle.py --data /kaggle/input/ra-tta-auricle-data/auricle
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ratta.config import load_config, work_path  # noqa: E402
from ratta.io.auricle import read_record  # noqa: E402
from ratta.signal.abp import detect_abp_beats, window_targets  # noqa: E402
from ratta.signal.ecg import alignment_check, ecg_to_art_lags, r_peaks  # noqa: E402
from ratta.signal.filters import filt_window, model_input, resample_500_to_125, windows  # noqa: E402
from ratta.signal.quality import window_quality  # noqa: E402
from ratta.tta import clean_schedule  # noqa: E402

LEVELS, SITES, FS = ("abstain", "inference", "adaptation"), ("ear", "finger"), 500
CH = {"ecg": "ECG", "ear": "PPG_Ear", "finger": "PPG_Finger", "bp": "NIBP", "mask": "CNAP_Annotations", "sbp": "Systolic_BP", "dbp": "Diastolic_BP"}


def signals(hea):
    d, fs = read_record(hea, list(CH.values()))
    if fs != 1000:
        raise ValueError(f"{hea}: {fs} Hz")
    out = {}
    for k, n in CH.items():
        v = d[n]
        if k in ("ecg", "ear", "finger", "bp"):
            bad = ~np.isfinite(v)
            y = resample_poly(np.where(bad, np.nanmedian(v) if (~bad).any() else 0, v), 1, 2, padtype="edge")
            y[bad[::2][: len(y)]] = np.nan
            out[k] = y
        else:
            out[k] = v[::2]
    return out


def rise_over_fall(x):
    """Median over windows of the steepest rise divided by the steepest fall; above 1 for upright pulses."""
    r = []
    for s in windows(len(x), FS, 10):
        w = x[s:s + 10 * FS]
        if np.isfinite(w).all() and np.ptp(w) > 0:
            g = np.gradient(filt_window(w, FS, .5, 8., order=2))
            r.append(np.percentile(g, 99) / max(-np.percentile(g, 1), 1e-12))
    return float(np.median(r)) if r else np.nan


def polarity(hea):
    d = signals(hea)
    return {"record": Path(hea).stem, **{s: rise_over_fall(d[s]) for s in SITES}}


def job(args):
    warnings.filterwarnings("ignore")
    hea, cfg, sign = args
    rec, d = Path(hea).stem, signals(hea)
    L, st = 10 * FS, windows(len(d["ecg"]), FS, cfg.window.window_s)
    beats = detect_abp_beats(d["bp"], FS, cfg.targets.min_beat_interval_s)
    T = pd.DataFrame(window_targets(d["bp"], FS, st, L, cfg.targets, beats))
    cal = np.array([(d["mask"][s:s + L] >= .5).all() for s in st])
    T.loc[~cal, ["sbp", "dbp"]] = np.nan
    T.loc[~cal, "reject"] = "not_calibrated"
    dev = np.array([[np.nanmedian(d[k][s:s + L]) for k in ("sbp", "dbp")] for s in st])
    rp = r_peaks(d["ecg"], FS)
    al = alignment_check(rp, ecg_to_art_lags(rp, beats["upstroke"], FS), FS, cfg.alignment)
    y, rows = T[["sbp", "dbp"]].values.astype(np.float32), []
    for site in SITES:
        x, lev = np.zeros((len(st), 2, 1250), np.float16), np.zeros(len(st), np.int8)
        for w, s in enumerate(st):
            q = window_quality(d["ecg"][s:s + L], sign[site] * d[site][s:s + L], FS, cfg)
            if q["level"] == "abstain":
                continue
            v, ok = model_input(resample_500_to_125(q["ecg"]), resample_500_to_125(q["ppg_filled"]), cfg)
            if ok:
                x[w], lev[w] = v, LEVELS.index(q["level"])
        np.savez(work_path(cfg, "auricle", site, f"{rec}.npz"), x=x, level=lev, y=y, minute=(st // (60 * FS)).astype(np.int32))
        ok, up = (lev >= 1) & np.isfinite(y).all(1), clean_schedule(lev == 2, cfg.opposite.batch, cfg.opposite.every_segments)
        after = int(ok[up[0]["t"]:].sum()) if up else 0
        rows.append({"record": rec, "person": rec.rsplit("_", 1)[0], "cohort": rec[:3], "session": int(rec[-1]), "site": site, "windows": len(st), "readable": float((lev >= 1).mean()),
                     "clean": float((lev == 2).mean()), "with_bp": float(np.isfinite(y).all(1).mean()), "scored": int(ok.sum()), "updates": len(up), "scored_after_first_update": after,
                     "reading_possible": bool(up and ok[:up[0]["t"]].sum() >= 3), "sbp_mean": float(np.nanmean(y[ok, 0])) if ok.any() else np.nan, "sbp_sd": float(np.nanstd(y[ok, 0])) if ok.any() else np.nan,
                     "minus_device_sbp": float(np.nanmedian(y[:, 0] - dev[:, 0])), "minus_device_dbp": float(np.nanmedian(y[:, 1] - dev[:, 1])), "lag_s": al.get("median_lag_s"), "lag_iqr_s": al.get("minute_lag_iqr_s"),
                     "rejects": json.dumps(T.reject.value_counts().to_dict())})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--data", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    cfg = load_config(a.config)
    recs = sorted(Path(a.data).glob("data/*/*.hea"))[: a.limit]
    if not recs:
        sys.exit(f"no records below {a.data}/data")
    work_path(cfg, "auricle", "ear", "x"), work_path(cfg, "auricle", "finger", "x")
    with ProcessPoolExecutor(a.workers) as ex:
        P = pd.DataFrame(ex.map(polarity, recs))
        up = {s: float((P[s] > 1).mean()) for s in SITES}
        sign = {s: 1 if up[s] >= .5 else -1 for s in SITES}
        print(f"{len(recs)} sessions; share with upright pulses {up}; turned over: {[s for s in SITES if sign[s] < 0] or 'none'}", flush=True)
        rows = []
        for i, r in enumerate(ex.map(job, [(h, cfg, sign) for h in recs]), 1):
            rows += r
            print(f"[{i}/{len(recs)}] {r[0]['record']}: BP in {r[0]['with_bp']:.0%}, clean ear {r[0]['clean']:.0%} finger {r[1]['clean']:.0%}, updates {r[0]['updates']} / {r[1]['updates']}", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(work_path(cfg, "reports", "auricle_streams.csv"), index=False)
    work_path(cfg, "reports", "auricle_polarity.json").write_text(json.dumps({"upright_share": up, "sign": sign}))
    R["usable"] = (R.updates > 0) & R.reading_possible & (R.scored_after_first_update >= 30)
    g = R.groupby(["site", "cohort"])
    print(g[["windows", "readable", "clean", "with_bp", "scored", "updates", "scored_after_first_update", "sbp_mean", "sbp_sd", "minus_device_sbp", "minus_device_dbp", "lag_s", "lag_iqr_s"]].median().round(3).T.to_string())
    print("\nusable sessions and people (an update, a reading before it, 30 scored windows after it):")
    print(g.agg(sessions=("record", "size"), usable_sessions=("usable", "sum")).to_string())
    print(R[R.usable].groupby(["site", "cohort"]).person.nunique().to_string())
    E = R[R.site == "ear"]
    print("\nmean SBP per session, quartiles:", E.sbp_mean.quantile([0, .25, .5, .75, 1]).round(0).tolist(), "| reasons without a reference:",
          pd.DataFrame([json.loads(v) for v in E.rejects]).sum().astype(int).to_dict())


if __name__ == "__main__":
    main()
