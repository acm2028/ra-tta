"""Raw VitalDB access: clinical table, track index, case extraction.

vitaldb>=1.7.2 reads each case from the versioned, timeline-correct .vital file
(api.vitaldb.net/<version>/<caseid>.vital). The older per-track CSV API could be
offset by a per-case constant, which would bias PAT, so it is not used here.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

API = "https://api.vitaldb.net"


def load_clinical(cache: Path) -> pd.DataFrame:
    cache = Path(cache)
    if cache.exists():
        return pd.read_csv(cache)
    df = pd.read_csv(f"{API}/cases")
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def load_track_index(cache: Path) -> pd.DataFrame:
    """caseid, tname, tid for every track (deprecated index, still the fastest
    way to find cases with given tracks; selection is re-checked on load)."""
    cache = Path(cache)
    if cache.exists():
        return pd.read_csv(cache)
    df = pd.read_csv(f"{API}/trks")
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


REQUIRED_CLINICAL = ["caseid", "subjectid"]


def check_clinical(df: pd.DataFrame) -> dict:
    missing = [c for c in REQUIRED_CLINICAL if c not in df.columns]
    if missing:
        raise KeyError(f"clinical table lacks {missing}; columns: {list(df.columns)}")
    return {
        "n_cases": int(df.caseid.nunique()),
        "n_patients": int(df.subjectid.nunique()),
        "columns": list(df.columns),
    }


def cases_with_tracks(trks: pd.DataFrame, names: list[str]) -> set[int]:
    sets = [set(trks.loc[trks.tname == n, "caseid"].astype(int)) for n in names]
    return set.intersection(*sets) if sets else set()


def infusion_tracks(trks: pd.DataFrame, caseid: int, regex: str) -> list[str]:
    pat = re.compile(regex)
    names = trks.loc[trks.caseid == caseid, "tname"].astype(str)
    return sorted(n for n in names if pat.match(n))


def extract_case(caseid: int, tracks: dict, infusion_names: list[str], out_dir: Path,
                 fs: int = 500, retries: int = 3) -> dict:
    """Download one case and save waveforms (fs Hz, NaN where absent) and
    infusion rates (1 Hz) to <out_dir>/<caseid>.npz. Returns a metadata dict."""
    import vitaldb

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{caseid}.npz"
    meta_path = out_dir / f"{caseid}.json"
    if out.exists() and meta_path.exists():
        return json.loads(meta_path.read_text())

    wave_names = [tracks["ecg"], tracks["ppg"], tracks["art"]]
    err = None
    for attempt in range(retries):
        try:
            vf = vitaldb.VitalFile(int(caseid), wave_names + list(infusion_names))
            break
        except Exception as e:  # network hiccup
            err = e
            time.sleep(5 * (attempt + 1))
    else:
        return {"caseid": int(caseid), "ok": False, "error": repr(err)}

    present = set(vf.get_track_names())
    meta = {"caseid": int(caseid), "ok": True, "fs": fs, "srate": {}, "missing": []}
    for n in wave_names:
        if n not in present:
            meta["missing"].append(n)
        else:
            meta["srate"][n] = float(getattr(vf.trks[n], "srate", 0) or 0)
    if meta["missing"]:
        meta["ok"] = False
        meta["error"] = f"missing tracks {meta['missing']}"
        meta_path.write_text(json.dumps(meta))
        return meta

    w = vf.to_numpy(wave_names, 1.0 / fs).astype(np.float32)   # (T, 3)
    valid = ~np.isnan(w).any(axis=1)
    if not valid.any():
        meta.update(ok=False, error="no sample with all three waveforms")
        meta_path.write_text(json.dumps(meta))
        return meta
    i0, i1 = int(np.argmax(valid)), int(len(valid) - np.argmax(valid[::-1]))
    w = w[i0:i1]
    inf_names = [n for n in infusion_names if n in present]
    inf = vf.to_numpy(inf_names, 1.0).astype(np.float32) if inf_names else np.zeros((0, 0), np.float32)
    np.savez_compressed(out, ecg=w[:, 0], ppg=w[:, 1], art=w[:, 2], infusion=inf,
                        infusion_names=np.array(inf_names), t0_s=np.float64(i0 / fs))
    meta.update(t0_s=i0 / fs, duration_s=(i1 - i0) / fs, n_infusion=len(inf_names),
                frac_all_valid=float(valid[i0:i1].mean()))
    meta_path.write_text(json.dumps(meta))
    return meta


def load_case_npz(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}
