"""Experiment 2: how many never-used people are there in a second hospital? MIMIC-III Waveform Database Matched Subset (PhysioNet, open licence, no form).

People of experiment 1 (training, development and test B) are left out. A random 2,000 of the others are checked by their file headers only:
hours in which ECG and PPG (and arterial pressure) are recorded together, in pieces of at least 10 minutes, and whether real cuff readings exist.
For 60 of them the times of the cuff readings are counted. Blood pressure values are never printed."""
import glob
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE, T0, LIMIT = "https://physionet.org/files/mimic3wdb-matched/1.0/", time.time(), 60 * 60
WANT, FS, OUT = int(os.environ.get("EXP2_N", 2000)), 125, Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_mimic"))
OUT.mkdir(parents=True, exist_ok=True)
own, gate, last = threading.local(), threading.Lock(), [0.0]


def get(path, span=None, tries=7):
    """One file, politely: one lasting connection per worker, at most 15 requests a second in total, longer waits after each failure."""
    for k in range(tries):
        with gate:
            wait = last[0] + 1 / 15 - time.time()
            last[0] = max(time.time(), last[0] + 1 / 15)
        if wait > 0:
            time.sleep(wait)
        try:
            if not hasattr(own, "s"):
                own.s = requests.Session()
            r = own.s.get(BASE + path, timeout=40, headers={"Range": f"bytes=0-{span - 1}"} if span else None)
            if r.status_code in (200, 206):
                return r.content if span else r.text
            if r.status_code in (403, 404):
                return None
        except requests.RequestException:
            own.__dict__.pop("s", None)
        time.sleep(min(60, 3 * 2 ** k))
    return None


def signals(text):
    """Names of the signals in a header, in order."""
    return [q.split(None, 8)[-1].strip() for q in text.splitlines()[1:] if q and q[0] != "#" and len(q.split(None, 8)) == 9]


def record(text):
    """Layout name, [(segment, samples)], unit of the hospital."""
    rows, seg, unit, lay = text.splitlines(), [], "", None
    for q in rows[1:]:
        if q.startswith("#"):
            unit = q.split("Location:")[-1].strip() if "Location:" in q else unit
        elif q.split() and q.split()[0] != "~":
            name, n = q.split()[:2]
            if name.endswith("_layout"):
                lay = name
            else:
                seg.append((name, int(n)))
    return lay, seg, unit


ECG = {"I", "II", "III", "AVR", "AVL", "AVF", "V", "V1", "V2", "V3", "V4", "V5", "V6", "MCL", "MCL1"}


def person(p):
    """Totals for one person from headers."""
    d = {"person": p, "unit": "", "ep": 0., "ep2": 0., "epa": 0., "cuff": False, "cuff_hours": 0., "records": len(waves[p]), "missing": 0, "numerics": ""}
    todo = []
    for w in waves[p]:
        if time.time() - T0 > LIMIT:
            return None
        folder, h = w.rsplit("/", 1)[0] + "/", get(w + ".hea")
        if h is None:
            d["missing"] += 1
            continue
        lay, seg, unit = record(h)
        d["unit"] = d["unit"] or unit
        if "nicu" in unit.lower() or lay is None:
            continue
        L = get(folder + lay + ".hea")
        names = set(signals(L or ""))
        if "PLETH" not in names or not names & ECG:
            continue
        n = get(w + "n.hea") if w + "n" in nums else None
        cuff = bool(n) and "NBP Sys" in signals(n)
        todo += [(folder, s, k, cuff, w) for s, k in seg if k >= 600 * FS]
    best = 0
    for folder, s, k, cuff, w in sorted(todo, key=lambda q: -q[2])[:10]:
        names, h = set(signals(get(folder + s + ".hea") or "")), k / FS / 3600
        if "PLETH" in names and names & ECG:
            d["ep"] += h
            d["ep2"] += h if "II" in names else 0
            d["epa"] += h if names & {"ABP", "ART"} else 0
            if cuff:
                d["cuff"], d["cuff_hours"] = True, d["cuff_hours"] + h
                if h > best:
                    best, d["numerics"] = h, w + "n"
        if d["ep"] >= 6:
            break
    return d


def cuff_times(rec, hours=24):
    """How cuff readings appear in the once-a-second numbers: only times and counts, no values."""
    h = get(rec + ".hea")
    if h is None:
        return None
    first, names = h.splitlines()[0].split(), signals(h)
    fs, n, k = float(first[2].split("/")[0]), int(first[3]), len(names)
    f = next(q.split()[0] for q in h.splitlines()[1:] if q and q[0] != "#")
    m = min(n, int(hours * 3600 * fs))
    b = get(rec.rsplit("/", 1)[0] + "/" + f, span=2 * k * m)
    if b is None:
        return None
    x = np.frombuffer(b[:len(b) // (2 * k) * 2 * k], "<i2").reshape(-1, k)[:, [names.index(q) for q in ("NBP Sys", "NBP Dias")]]
    ok = (x > 0).all(1)
    if not ok.any():
        return {"fs": fs, "hours": len(x) / fs / 3600, "valid": 0., "changes": 0, "starts": 0, "gap": np.nan, "run": np.nan}
    new = ok & np.r_[True, (x[1:] != x[:-1]).any(1) | ~ok[:-1]]                  # a value appears, or it changes
    start = ok & np.r_[True, ~ok[:-1]]
    t = np.flatnonzero(new) / fs / 60
    return {"fs": fs, "hours": len(x) / fs / 3600, "valid": ok.mean(), "changes": int(new.sum()), "starts": int(start.sum()), "gap": np.median(np.diff(t)) if len(t) > 2 else np.nan,
            "run": ok.sum() / max(1, start.sum()) / fs}


if __name__ == "__main__":
    split = json.load(open(glob.glob(os.environ.get("EXP2_SPLIT", "/kaggle/input/**/split_c6a9016f.json"), recursive=True)[0]))["patients"]
    used = {k[6:] for k in split if k.startswith("mimic:")}
    waves, nums = {}, set(get("RECORDS-numerics").split())
    for w in get("RECORDS-waveforms").split():
        waves.setdefault(w.split("/")[-2], []).append(w)
    never = sorted(set(waves) - used)
    print(f"people with waveforms {len(waves)} | used in experiment 1: {len(used)}, of them found here {len(used & set(waves))} | never used {len(never)}", flush=True)
    draw = [never[i] for i in np.random.default_rng(20261229).permutation(len(never))[:WANT]]
    rows = []
    with ThreadPoolExecutor(5) as ex:
        for k, d in enumerate(ex.map(person, draw), 1):
            if d is not None:
                rows.append(d)
            if k % 250 == 0:
                print(f"  {k} people, {time.time() - T0:.0f} s", flush=True)
    A = pd.DataFrame(rows)
    A.drop(columns=["person", "numerics"]).to_csv(OUT / "sample_without_ids.csv", index=False)
    n, all_ = len(A), len(never)
    adult = ~A.unit.str.lower().str.contains("nicu")
    print(f"\nchecked {n} random never-used people ({A.records.sum()} records, {A.missing.sum()} headers not readable) in {time.time() - T0:.0f} s; newborn unit: {(~adult).mean():.1%}")
    print("units:", A.unit.str.lower().value_counts().head(12).to_dict())
    print("\n| never-used adults with at least | " + " | ".join(f"{h} h" for h in (1, 2, 3, 4)) + " |\n|---|---|---|---|---|")
    for name, v in (("ECG and PPG", A.ep), ("ECG lead II and PPG", A.ep2), ("ECG, PPG and arterial line", A.epa), ("ECG, PPG and real cuff readings", A.cuff_hours), ("ECG, PPG, cuff, no arterial line", A.cuff_hours.where(A.epa == 0, 0))):
        c = []
        for h in (1, 2, 3, 4):
            p = ((v >= h) & adult).mean()
            c.append(f"{p:.1%}, about {p * all_:,.0f} (+/- {1.96 * np.sqrt(p * (1 - p) / n) * all_:,.0f})")
        print(f"| {name} | " + " | ".join(c) + " |")
    # times of cuff readings: first the format, on people already used; then 60 never-used people
    seen = [w + "n" for p in sorted(used & set(waves))[:40] for w in waves[p][:1] if w + "n" in nums]
    for label, recs in (("USED people, to learn the format", seen[:12]), ("NEVER USED, ECG + PPG + cuff for at least 1 h", list(A[(A.cuff_hours >= 1) & adult].numerics)[:60])):
        with ThreadPoolExecutor(3) as ex:
            C = pd.DataFrame([q for q in ex.map(lambda r: cuff_times(r) if "NBP Sys" in signals(get(r + ".hea") or "") else None, recs) if q])
        if len(C):
            q = lambda v: np.round(np.nanpercentile(v, [10, 25, 50, 75, 90]), 2).tolist()
            print(f"\n{label}: {len(C)} records, first 24 hours\n  values per second {C.fs.unique().tolist()} | share of seconds with a cuff value {q(C.valid)} | seconds a value stays {q(C.run)}\n"
                  f"  new cuff values per record {q(C.changes)} | minutes between them (median per record) {q(C.gap)} | per hour {q(C.changes / C.hours)} | hours {q(C.hours)}")
            print("  records with at least n cuff values:", {k: int((C.changes >= k).sum()) for k in (5, 10, 20, 30, 50)})
    print(f"\nDONE {time.time() - T0:.0f} s")
