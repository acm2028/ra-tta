"""Phase 2: PAT and PPG features per minute, and which PPG fiducial to use (plan 5.1, 5.8).

For each raw VitalDB case: per-window signal quality, ECG R-peaks, PLETH and ART
fiducials (same method), delay-aware matching, timing flags, minute medians.
The PPG timing is then compared with ECG-to-arterial timing at the corresponding
fiducial. Runs on DEVELOPMENT patients unless --group test is given; ART is used
for this comparison on development patients only and is left out for test.

Output: <work>/minutes/<caseid>.parquet, reports/pat_summary.csv, pat_report.md/.json

    python scripts/06_extract_pat.py [--limit 3] [--workers 4] [--group dev]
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
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ratta.config import load_config, work_path  # noqa: E402
from ratta.data.split import load_split  # noqa: E402
from ratta.io.vitaldb_raw import load_case_npz  # noqa: E402
from ratta.signal.ecg import r_peaks  # noqa: E402
from ratta.signal.filters import resample_500_to_125, windows  # noqa: E402
from ratta.signal.pat import frame_period, match_beats, pat_steps, record_lag  # noqa: E402
from ratta.signal.pulse import ppg_quality, pulse_fiducials  # noqa: E402
from ratta.witness import bootstrap_median  # noqa: E402

FID = ("foot", "upstroke")


def ecg_class(seg, rpk, fs):
    """Zhao and Zhang (2018) class; 'error' is counted in the report, never hidden."""
    import neurokit2 as nk
    if len(rpk) < 3:
        return "Unacceptable"
    try:
        return str(nk.ecg_quality(nk.ecg_clean(seg, sampling_rate=int(fs)), rpeaks=rpk, sampling_rate=int(fs),
                                  method="zhao2018", approach="fuzzy"))
    except Exception:
        return "error"


def longest_gap(x):
    b = np.flatnonzero(np.diff(np.r_[0, ~np.isfinite(x), 0]))
    return int((b[1::2] - b[::2]).max()) if len(b) else 0


def process_case(args):
    warnings.filterwarnings("ignore")
    caseid, cfg, use_art = args
    W = Path(cfg.paths.work_dir)
    p = W / "raw_vitaldb" / f"{caseid}.npz"
    if not p.exists():
        return {"caseid": caseid, "status": "no_raw_file"}
    d = load_case_npz(p)
    fs, C, Q = cfg.vitaldb.fs_native, cfg.pat, cfg.quality
    ecg, ppg, art = (d[k].astype(np.float64) for k in ("ecg", "ppg", "art"))
    L = int(cfg.window.window_s * fs)
    per_min = int(60 // cfg.window.window_s)
    wins = []
    for w, s in enumerate(windows(len(ecg), fs, cfg.window.window_s)):
        e, x, a = ecg[s:s + L], ppg[s:s + L], art[s:s + L]
        r = {"w": w, "minute": w // per_min, "level": "abstain", "gap": False}
        wins.append(r)
        if max(longest_gap(e), longest_gap(x)) > C.max_gap_s * fs:
            r["gap"] = True
            continue
        e, x = (np.interp(np.arange(L), np.flatnonzero(np.isfinite(v)), v[np.isfinite(v)]) for v in (e, x))
        f = pulse_fiducials(x, fs, cfg.pulse)
        q = ppg_quality(x, fs, f["foot"], cfg.pulse, Q.min_template_beats)
        rp = r_peaks(e, fs, chunk_s=cfg.window.window_s)
        ec = ecg_class(e, rp, fs)
        r["ecg_class"], r["ppg_q"] = ec, q
        if ec in ("Unacceptable", "error") or not q >= Q.q1:
            continue
        r["level"] = "adaptation" if ec == "Excellent" and q >= Q.q2 else "inference"
        r["r"] = rp / fs
        r["ppg"] = f
        m125 = pulse_fiducials(resample_500_to_125(x), cfg.window.fs_model, cfg.pulse)  # morphology at 125 Hz
        r["rt"], r["pw50"] = m125["rt"], m125["pw50"]
        r["art"] = pulse_fiducials(a, fs, cfg.pulse) if use_art and np.isfinite(a).all() else None
    ec = pd.Series([r.get("ecg_class", "gap") for r in wins]).value_counts(normalize=True)
    qual = {f"ecg_{k.split()[0].lower()}_frac": float(ec.get(k, 0)) for k in
            ("Excellent", "Barely acceptable", "Unacceptable", "error", "gap")}
    if qual["ecg_error_frac"] > 0.05:
        raise RuntimeError(f"case {caseid}: ECG quality failed on {qual['ecg_error_frac']:.0%} of windows")
    qual["ppg_q_median"] = float(pd.Series([r.get("ppg_q", np.nan) for r in wins], dtype=float).median())
    ada = [r for r in wins if r["level"] == "adaptation"]
    if len(ada) < per_min * 5:
        return {"caseid": caseid, "status": "too_few_clean_windows", "n_windows": len(wins),
                "adaptation_frac": len(ada) / max(1, len(wins)), **qual}
    cal = ada[: per_min * cfg.witness.t_cal_min]                    # initial calibration period
    fr = frame_period(np.concatenate([ppg[r["w"] * L:(r["w"] + 1) * L] for r in cal[:30]]), fs)
    lag, alag = {}, {}
    for k in FID:
        lag[k] = record_lag([r["r"] for r in cal], [r["ppg"][k] for r in cal], C.lag_bin_s, C.max_lag_s)
        c = [r for r in cal if r["art"] is not None]
        alag[k] = record_lag([r["r"] for r in c], [r["art"][k] for r in c], C.lag_bin_s, 0.8)

    beats = []
    for r in ada:
        row = {"minute": r["minute"], "t": r["w"] * cfg.window.window_s + r["r"]}
        for k in FID:
            for name, src, lg in (("pat", r["ppg"], lag), ("art", r["art"], alag)):
                v = np.full(len(r["r"]), np.nan)
                if src is not None:
                    j = match_beats(r["r"], src[k], lg[k]["lag_s"], C.match_tol_s, C.match_tol_rr)
                    v[j >= 0] = src[k][j[j >= 0]] - r["r"][j >= 0]
                row[f"{name}_{k}"] = v
        beats.append(pd.DataFrame(row))
    B = pd.concat(beats, ignore_index=True)

    # timing flags: a held step of step_range_s seen in BOTH fiducials, or missing samples.
    # The frame period is only reported: it is not identified reliably enough to set the range.
    hit = {}
    for k in FID:
        b = B[B[f"pat_{k}"].notna()]
        hit[k] = b.t.values[pat_steps(b[f"pat_{k}"].values, list(C.step_range_s), C.step_hold_beats)]
    steps = [t for t in hit["upstroke"] if len(hit["foot"]) and np.abs(hit["foot"] - t).min() <= 3]
    flagged = {int(t // 60) for t in steps} | {r["minute"] for r in wins if r["gap"]}

    g = B.groupby("minute")
    M = g.median(numeric_only=True).drop(columns="t")
    for k in FID:
        M[f"n_{k}"] = g[f"pat_{k}"].count()
    M["n_r"] = g.size()
    by = {}
    for r in ada:
        z = by.setdefault(r["minute"], {"rt": [], "pw50": [], "hr": [], "n_ada": 0})
        z["n_ada"] += 1
        z["rt"].append(r["rt"]); z["pw50"].append(r["pw50"])
        rr = np.diff(r["r"])
        ok = (rr >= .3) & (rr <= 2) & (np.abs(rr - np.median(rr)) <= .2 * np.median(rr)) if len(rr) else np.array([], bool)
        z["hr"].append(60 / rr[ok])
    for c in ("rt", "pw50", "hr"):
        M[c] = pd.Series({m: np.nanmedian(np.concatenate(z[c])) if np.isfinite(np.concatenate(z[c])).any()
                          else np.nan for m, z in by.items()})
    M["n_adaptation_windows"] = pd.Series({m: z["n_ada"] for m, z in by.items()})
    M["timing_flag"] = [m in flagged for m in M.index]
    for k in FID:
        M.loc[M[f"n_{k}"] < cfg.witness.n_min_beats_per_minute, [f"pat_{k}", f"art_{k}"]] = np.nan
    if use_art:
        t = pd.read_parquet(W / "targets" / f"{caseid}.parquet", columns=["minute", "sbp", "dbp"])
        M = M.join(t.groupby("minute").median())
    M = M.reset_index()
    M.insert(0, "caseid", caseid)
    out = W / "minutes" / f"{caseid}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    M.to_parquet(out, index=False)

    n_min = len(windows(len(ecg), fs, 60))
    res = {"caseid": caseid, "status": "ok", "minutes": n_min, "adaptation_minutes": len(M),
           "abstain_frac": float(np.mean([r["level"] == "abstain" for r in wins])),
           "adaptation_frac": len(ada) / len(wins),
           "frame_period_ms": fr["period_s"] * 1e3, "frame_strength": fr["strength"],
           "n_steps": len(steps), "flagged_minute_frac": float(M.timing_flag.mean()), **qual}
    for k in FID:
        res[f"lag_{k}_s"], res[f"runner_up_{k}"] = lag[k]["lag_s"], lag[k]["runner_up"]
        res[f"match_rate_{k}"] = float(B[f"pat_{k}"].notna().mean())
        v = M[M[f"pat_{k}"].notna() & ~M.timing_flag]
        res[f"valid_minute_frac_{k}"] = len(v) / max(1, len(M))
        res.update({f"{n}_{k}": x for n, x in trend_agreement(v, k).items()} if use_art else {})
    return res


def trend_agreement(v: pd.DataFrame, k: str) -> dict:
    """PPG timing against arterial timing at the same fiducial, within one record."""
    v = v[v[f"art_{k}"].notna()]
    out = {"rho": np.nan, "resid_ms": np.nan, "drift_ms_per_min": np.nan}
    adj = np.diff(v.minute.values) == 1
    if adj.sum() < 30:
        return out
    dp, da = np.diff(v[f"pat_{k}"].values)[adj], np.diff(v[f"art_{k}"].values)[adj]
    diff = (v[f"pat_{k}"] - v[f"art_{k}"]).values * 1e3
    out["rho"] = float(spearmanr(dp, da)[0])
    dd = np.diff(diff)[adj]
    out["resid_ms"] = float(1.4826 * np.median(np.abs(dd - np.median(dd))) / np.sqrt(2))   # noise of one minute value
    out["drift_ms_per_min"] = float(np.polyfit(v.minute.values, diff, 1)[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--group", choices=("dev", "test"), default="dev")
    a = ap.parse_args()
    cfg = load_config(a.config)
    cases = load_split(Path(cfg.paths.work_dir))["raw_vitaldb_cases"][a.group]
    tsum = pd.read_csv(work_path(cfg, "reports", "targets_summary.csv")).set_index("caseid")
    good = [c for c in cases if c in tsum.index and str(tsum.align_pass.get(c)) == "True"]
    print(f"{len(good)} of {len(cases)} {a.group} cases passed the ECG-to-arterial alignment check")
    good = good[: a.limit] if a.limit else good
    res = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, r in enumerate(ex.map(process_case, [(c, cfg, a.group == "dev") for c in good]), 1):
            res.append(r)
            print(f"[{i}/{len(good)}] {r['caseid']} {r['status']} adaptation={r.get('adaptation_frac', 0):.2f} "
                  f"lag={r.get('lag_upstroke_s', np.nan):.3f} rho foot={r.get('rho_foot', np.nan):.2f} "
                  f"upstroke={r.get('rho_upstroke', np.nan):.2f}", flush=True)
    S = pd.DataFrame(res)
    suf = "" if a.group == "dev" else "_test"
    S.to_csv(work_path(cfg, "reports", f"pat_summary{suf}.csv"), index=False)
    ok = S[S.status == "ok"]
    if a.group != "dev" or ok.empty:
        print(S.status.value_counts().to_string())
        return
    rep = {"cases_ok": len(ok), "cases_run": len(S), "status": S.status.value_counts().to_dict(),
           "frame_period_identified": int(ok.frame_period_ms.notna().sum())}
    base = ["ecg_excellent_frac", "ecg_unacceptable_frac", "ppg_q_median", "adaptation_frac", "frame_period_ms", "n_steps", "flagged_minute_frac"]
    names = ["lag_{}_s", "runner_up_{}", "match_rate_{}", "valid_minute_frac_{}", "rho_{}", "resid_ms_{}",
             "drift_ms_per_min_{}"]
    q = lambda c: [None if np.isnan(z) else round(float(z), 3) for z in ok[c].quantile([.5, .25, .75])]
    rep["median_q1_q3"] = {c: q(c) for c in base + [n.format(k) for n in names for k in FID]}
    # fiducial: paired by patient; a difference counts only if its 95% interval excludes 0
    cmp = {}
    for n in ("rho", "resid_ms"):
        x = (ok[f"{n}_upstroke"] - ok[f"{n}_foot"]).dropna()
        cmp[n] = {"upstroke_minus_foot": float(x.median()), "ci": bootstrap_median(x, 10000, cfg.seed), "patients": len(x)}
    side = lambda c, better: 0 if not (c["ci"][0] > 0 or c["ci"][1] < 0) else better * (1 if c["ci"][0] > 0 else -1)
    votes = {side(cmp["rho"], 1), side(cmp["resid_ms"], -1)} - {0}
    rep["fiducial_comparison"] = cmp
    rep["fiducial"] = ("upstroke" if votes == {1} else "foot" if votes == {-1} else
                       f"tied; '{cfg.witness.fiducial}' used (set in the config before any PAT-SBP result)")
    work_path(cfg, "reports", "pat_report.json").write_text(json.dumps(rep, indent=1))
    md = ["# Phase 2: PAT on development patients", "", f"Cases analysed: {len(ok)} of {len(S)}",
          f"Primary fiducial by the plan's rule: **{rep['fiducial']}**", "",
          "| Measure | median | Q1 | Q3 |", "|---|---|---|---|"]
    for n, c in cmp.items():
        md.insert(4, f"- {n}, upstroke minus foot: {c['upstroke_minus_foot']:.3f} "
                     f"(95% CI {c['ci'][0]:.3f} to {c['ci'][1]:.3f}, {c['patients']} patients)")
    md += [f"| {c} | {v[0]} | {v[1]} | {v[2]} |" for c, v in rep["median_q1_q3"].items()]
    md += ["", "rho: Spearman of minute-to-minute changes, PPG timing vs arterial timing at the same fiducial. "
           "resid_ms: noise of one minute value. The simplified timing check can miss slow frame drift; "
           "see drift_ms_per_min."]
    work_path(cfg, "reports", "pat_report.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
