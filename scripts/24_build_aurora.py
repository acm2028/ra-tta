"""Test D, data only: the oscillometric part of Aurora-BP as model-ready recordings. No model is loaded here, so
the yields can be seen before the rules of test D are locked.

- One cuff reading per recording. The ECG and the PPG of the arm device come at 500 Hz; each recording gives up to
  two 10-s windows, which then go through exactly the steps used for the hospital data (scripts 09 and 22).
- If the PPG is recorded upside down (pulses fall faster than they rise in most recordings), it is turned over for
  everybody. This uses the pulse shape only, never BP.
- Only numbers summed over many people are printed: the data use agreement forbids passing the data on.

    python scripts/24_build_aurora.py --data FOLDER        (holds measurements_oscillometric.tsv and .zip)
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from importlib import util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import iirnotch, sosfiltfilt, tf2sos

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ratta.config import load_config, work_path  # noqa: E402
from ratta.io.aurora import FS, Waveforms, read_measurements, window_starts  # noqa: E402
from ratta.signal.filters import filt_window, model_input, resample_500_to_125  # noqa: E402
from ratta.signal.ecg import r_peaks  # noqa: E402
from ratta.signal.quality import ecg_class, window_quality  # noqa: E402
from ratta.tta import recording_schedule  # noqa: E402

LEVELS, L, PART = ("abstain", "inference", "adaptation"), 10 * FS, "measurements_oscillometric"
_open = {}


def waves(archive):
    """One open archive per worker process."""
    if archive not in _open:
        _open[archive] = Waveforms(archive)
    return _open[archive]


def rise_over_fall(job):
    archive, rel = job
    w = waves(archive).read(rel)["ppg"]
    if len(w) < L or not np.isfinite(w[:L]).all() or np.ptp(w[:L]) == 0:
        return np.nan
    g = np.gradient(filt_window(w[:L], FS, .5, 8., order=2))
    return float(np.percentile(g, 99) / max(-np.percentile(g, 1), 1e-12))


def person(job):
    """All recordings of one person in time order."""
    warnings.filterwarnings("ignore")
    archive, pid, G, cfg, sign = job
    X, lev, lev_ppg, rec, why = [], [], [], [], {"too_short": 0, "unreadable": 0, "gap": 0, "ecg": 0, "ppg": 0}
    for r, rel in enumerate(G.waveform_file_path):
        try:
            d = waves(archive).read(rel)
        except (KeyError, ValueError):
            why["unreadable"] += 1
            continue
        st = window_starts(len(d["ecg"]), L, cfg.aurora.windows, int(cfg.aurora.min_window_step_s * FS))
        why["too_short"] += len(st) == 0
        for s in st:
            q = window_quality(d["ecg"][s:s + L], sign * d["ppg"][s:s + L], FS, cfg)
            x, level, only = np.zeros((2, 1250), np.float16), 0, 0
            if not q["gap"] and q["ppg_q"] >= cfg.quality.q1:                      # the PPG alone is enough for the version without ECG
                v, ok = model_input(resample_500_to_125(q["ecg"]), resample_500_to_125(q["ppg_filled"]), cfg)
                if v[1].any():
                    x, only = v, 2 if q["ppg_q"] >= cfg.quality.q2 else 1
                level = LEVELS.index(q["level"]) if ok else 0
            if q["gap"]:
                why["gap"] += 1
            elif q["level"] == "abstain":
                why["ppg" if q["ecg_class"] not in ("Unacceptable", "error") else "ecg"] += 1
            X.append(x); lev.append(level); lev_ppg.append(only); rec.append(r)
    y = G[["sbp", "dbp"]].values.astype(np.float32)
    lev, lev_ppg, rec = np.array(lev, np.int8), np.array(lev_ppg, np.int8), np.array(rec, np.int32)
    if len(X):
        np.savez(work_path(cfg, "aurora", f"{pid}.npz"), x=np.stack(X).astype(np.float16), level=lev, level_ppg=lev_ppg, rec=rec, y=y, phase=G.phase.values.astype("U12"), hour=((G.time - G.time.iloc[0]).dt.total_seconds() / 3600).values)
    row = {"recordings": len(y), "windows": len(X), "sbp_mean": float(y[:, 0].mean()), "sbp_sd": float(y[:, 0].std()),
           "hours": float((G.time.iloc[-1] - G.time.iloc[0]).total_seconds() / 3600), **{f"lost_{k}": v for k, v in why.items()}}
    for s, v in (("both", lev), ("ppg", lev_ppg)):
        good = np.bincount(rec, v >= 1, len(y)) > 0 if len(X) else np.zeros(len(y), bool)
        row |= {f"readable_{s}": int((v >= 1).sum()), f"clean_{s}": int((v == 2).sum()), f"scored_{s}": int(good.sum())}
        for b in cfg.aurora.batch:
            u = recording_schedule(v == 2, rec, b, b // 2) if len(X) else []
            r0 = rec[u[0]["t"]] if u else len(y)
            n = int(good[r0:].sum())
            row |= {f"updates_{s}_{b}": len(u), f"after_{s}_{b}": n, f"day_{s}_{b}": float((good & (np.arange(len(y)) >= r0) & (G.phase == "ambulatory").values).sum() / max(n, 1)),
                    f"usable_{s}_{b}": bool(u and good[:r0].any() and n >= cfg.aurora.min_scored)}
    return row


def look(job):
    """ECG and PPG of the first window of one recording, without BP: is the ECG there at all, and do its beats
    agree with those of the PPG?"""
    warnings.filterwarnings("ignore")
    archive, rel, phase, cfg = job
    d = waves(archive).read(rel)
    if len(d["ecg"]) < L:
        return None
    e, x = d["ecg"][:L], d["ppg"][:L]
    q = window_quality(e, x, FS, cfg)
    f = filt_window(np.nan_to_num(e), FS, .5, 40., order=2)
    rp, foot = q.get("rp", []), q["fid"]["foot"] if "fid" in q else []
    hr = [60 / np.median(np.diff(v)) if len(v) > 2 else np.nan for v in (np.asarray(rp) / FS, foot)]       # beats in samples, pulse feet in seconds
    v, n = np.unique(e, return_counts=True)
    # is a refused ECG hidden under mains hum (60 Hz in the USA)? Power by band, and the beats again without the hum
    z = np.nan_to_num(e) - np.nanmean(e)
    pw, fr = np.abs(np.fft.rfft(z * np.hanning(L))) ** 2, np.fft.rfftfreq(L, 1 / FS)
    band = lambda a, b: float(pw[(fr >= a) & (fr < b)].sum() / max(pw[fr >= .5].sum(), 1e-30))
    c = filt_window(sosfiltfilt(tf2sos(*iirnotch(60, 20, FS)), z), FS, .5, 40., order=2)
    r2 = r_peaks(c, FS, chunk_s=10)
    h2 = 60 * FS / np.median(np.diff(r2)) if len(r2) > 2 else np.nan
    m = int(round(np.median(np.diff(foot)) * FS)) if len(foot) > 2 else 0
    beat = float(np.corrcoef(c[:-m], c[m:])[0, 1]) if 0 < m < L // 2 and c.std() > 0 else np.nan            # does the ECG repeat at the pulse's pace?
    extra = {"hum60": band(58, 62), "hum50": band(48, 52), "low": band(.5, 5), "mid": band(5, 40), "high": band(62, 251), "n_beats": len(rp), "n_beats_no_hum": len(r2),
             "hr_agree_no_hum": float(abs(h2 - hr[1]) <= 5) if np.isfinite([h2, hr[1]]).all() else 0., "class_no_hum": ecg_class(c, r2, FS), "repeats": beat}
    return {"phase": phase, "flat": float(np.ptp(e) == 0), "same_value_share": float(n.max() / L), "range_mv": float(np.ptp(e)), "filtered_sd_mv": float(f.std()), "ecg_class": q.get("ecg_class", "gap"),
            "ppg_good": float(q.get("ppg_q", 0) >= cfg.quality.q1), "hr_agree": float(abs(hr[0] - hr[1]) <= 5) if np.isfinite(hr).all() else 0., "level": q["level"], "seconds": len(d["ecg"]) / FS, **extra}


def inspect(M, archive, cfg, ex):
    S = pd.concat([g.sample(min(700, len(g)), random_state=cfg.seed) for _, g in M.groupby("phase")])
    T = pd.DataFrame([r for r in ex.map(look, [(archive, r.waveform_file_path, r.phase, cfg) for r in S.itertuples()], chunksize=8) if r])
    for ph, g in T.groupby("phase"):
        print(f"\n{ph}: {len(g)} recordings, {g.seconds.median():.0f} s (median)")
        print("  ECG class:", g.ecg_class.value_counts(normalize=True).round(2).to_dict(), "| level:", g.level.value_counts(normalize=True).round(2).to_dict())
        print(f"  ECG flat {g.flat.mean():.0%}; one value in more than half of the samples {(g.same_value_share > .5).mean():.0%}; PPG good {g.ppg_good.mean():.0%}")
        for name, h in (("ECG acceptable", g[g.level != "abstain"]), ("ECG acceptable, by ECG range below 1 mV", g[(g.level != "abstain") & (g.range_mv < 1)]), ("ECG refused, PPG good", g[~g.ecg_class.isin(["Excellent", "Barely acceptable"]) & (g.ppg_good == 1)])):
            if len(h):
                print(f"  {name}: {len(h)}; range mV quartiles {h.range_mv.quantile([.25, .5, .75]).round(2).tolist()}, SD after filter {h.filtered_sd_mv.quantile([.25, .5, .75]).round(3).tolist()}, ECG and PPG heart rate agree within 5/min in {h.hr_agree.mean():.0%}")
                print("    share of power: " + ", ".join(f"{k} {h[k].median():.2f}" for k in ("low", "mid", "hum50", "hum60", "high")) + f"; beats found {h.n_beats.median():.0f}; without hum: beats {h.n_beats_no_hum.median():.0f}, "
                      f"class {h.class_no_hum.value_counts(normalize=True).round(2).to_dict()}, heart rate agrees {h.hr_agree_no_hum.mean():.0%}; correlation one pulse later {h.repeats.quantile([.25, .5, .75]).round(2).tolist()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--data", required=True)
    ap.add_argument("--look", action="store_true", help="only describe the ECG and PPG by phase; builds nothing")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cfg, root = load_config(a.config), Path(a.data)
    M = read_measurements(root / f"{PART}.tsv", cfg)
    archive = next((p for p in (root / f"{PART}.zip", root / PART) if p.exists()), None)
    if archive is None:
        sys.exit(f"neither {PART}.zip nor a folder {PART} below the data folder")
    print("table:", json.dumps(M.attrs["counts"]), "| phases:", M.phase.value_counts().to_dict(), flush=True)
    if a.look:
        with ProcessPoolExecutor(a.workers) as ex:
            return inspect(M, archive, cfg, ex)
    work_path(cfg, "aurora", "x")
    with ProcessPoolExecutor(a.workers) as ex:
        some = M.sample(min(400, len(M)), random_state=cfg.seed).waveform_file_path
        q = pd.Series(list(ex.map(rise_over_fall, [(archive, r) for r in some], chunksize=8))).dropna()
        up = float((q > 1).mean())
        sign = 1 if up >= .5 else -1
        print(f"PPG upright in {up:.0%} of {len(q)} recordings; turned over: {'yes' if sign < 0 else 'no'}", flush=True)
        rows = []
        for i, r in enumerate(ex.map(person, [(archive, p, g.reset_index(drop=True), cfg, sign) for p, g in M.groupby("pid", sort=True)]), 1):
            rows.append(r)
            if i % 100 == 0:
                print(f"{i} people done", flush=True)
    R = pd.DataFrame(rows)
    q3 = lambda v: v.quantile([.25, .5, .75]).round(2).tolist() if len(v) else None
    out = {"people": len(R), "recordings": int(R.recordings.sum()), "windows": int(R.windows.sum()),
           "signals": {s: {"readable": float(R[f"readable_{s}"].sum() / R.windows.sum()), "clean": float(R[f"clean_{s}"].sum() / R.windows.sum()), "clean_per_person": q3(R[f"clean_{s}"]), "scored_per_person": q3(R[f"scored_{s}"]),
                           "by_batch": {str(b): {"usable_people": int(R[f"usable_{s}_{b}"].sum()), **{n: q3(R.loc[R[f"usable_{s}_{b}"], f"{k}_{s}_{b}"]) for n, k in (("updates", "updates"), ("scored_after_first_update", "after"), ("share_of_them_in_daily_life", "day"))}}
                                        for b in cfg.aurora.batch}} for s in ("both", "ppg")},
           "lost_windows_or_recordings": {k[5:]: int(R[k].sum()) for k in R if k.startswith("lost_")}, "ppg_upright": up, "sign": sign,
           "per_person_quartiles": {k: R[k].quantile([.25, .5, .75]).round(1).tolist() for k in ("recordings", "windows", "hours", "sbp_mean", "sbp_sd")}}
    work_path(cfg, "reports", "aurora_streams.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
