"""Experiment 2, pilot step J, part 1 (development only): the real cuff readings of the OTHER used ICU patients.

Step E looked at the first 700 of the 1,492 used MIMIC-III patients in a fixed random order. This script collects the same data, in the same way, for all the
others. Their cuff readings were never looked at. It saves the file for the check (12_rethink.py) and prints counts only: no blood pressure, no error.
A second file holds the same people and readings with the network fed by PPG alone (the ECG input is zero), for the wearable version of the method."""
import glob
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent))
import exp2lib as X  # noqa: E402

BASE, T0 = "https://physionet.org/files/mimic3wdb-matched/1.0/", time.time()
SKIP, LIMIT, HOURS, FS = int(os.environ.get("EXP2_SKIP", 700)), 60 * float(os.environ.get("EXP2_MIN", 240)), 16, 125
OUT = Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_fresh_icu"))
OUT.mkdir(parents=True, exist_ok=True)
own, gate, last, RATE = threading.local(), threading.Lock(), [0.0], 15


def get(path, a=None, b=None, tries=7):
    """One file or the bytes a..b-1 of it, politely: lasting connections, at most 15 requests a second in total."""
    for k in range(tries):
        with gate:
            wait = last[0] + 1 / RATE - time.time()
            last[0] = max(time.time(), last[0] + 1 / RATE)
        if wait > 0:
            time.sleep(wait)
        try:
            if not hasattr(own, "s"):
                own.s = requests.Session()
            r = own.s.get(BASE + path, timeout=60, headers={"Range": f"bytes={a}-{b - 1}"} if b else None)
            if r.status_code == 206 or (r.status_code == 200 and not b):
                return r.content if b else r.text
            if r.status_code in (200, 403, 404, 416):
                return None
        except requests.RequestException:
            own.__dict__.pop("s", None)
        time.sleep(min(60, 3 * 2 ** k))
    return None


def signals(text):
    return [q.split(None, 8)[-1].strip() for q in text.splitlines()[1:] if q and q[0] != "#" and len(q.split(None, 8)) == 9]


def record(text):
    """Layout, [(segment, first sample, samples)], unit."""
    seg, unit, lay, at = [], "", None, 0
    for q in text.splitlines()[1:]:
        if q.startswith("#"):
            unit = q.split("Location:")[-1].strip() if "Location:" in q else unit
        elif q.split():
            name, n = q.split()[0], int(q.split()[1])
            if name.endswith("_layout"):
                lay = name
            else:
                if name != "~":
                    seg.append((name, at, n))
                at += n
    return lay, seg, unit


def good(v, lo, hi):
    return np.isfinite(v) & (v >= lo) & (v <= hi)


def one(p):
    """Real cuff readings of one person with the network's estimate shortly before each."""
    if time.time() - T0 > LIMIT:
        return None
    best = None
    for w in waves[p][:4]:
        h = get(w + ".hea")
        if h is None or w + "n" not in nums:
            continue
        lay, seg, unit = record(h)
        size = sum(n for _, _, n in seg if n >= 600 * FS)
        if "nicu" in unit.lower() or lay is None or not size or (best and size <= best[0]):
            continue
        L = signals(get(w.rsplit("/", 1)[0] + "/" + lay + ".hea") or "")
        if "II" in L and "PLETH" in L:
            N = get(w + "n.hea")
            if N and "NBP Sys" in signals(N):
                best = (size, w, seg, N)
    if best is None:
        return {"why": "no ECG, PPG and cuff together"}
    _, w, seg, N = best
    folder, names, first = w.rsplit("/", 1)[0] + "/", signals(N), N.splitlines()[0].split()
    fs, n, k = float(first[2].split("/")[0]), int(first[3]), len(names)
    f = next(q.split()[0] for q in N.splitlines()[1:] if q and q[0] != "#")
    t_first = next(s for _, s, m in seg if m >= 600 * FS) / FS
    a, b = int(t_first * fs), min(n, int((t_first + HOURS * 3600) * fs))
    raw = get(folder + f, 2 * k * a, 2 * k * b) if b > a else None
    if raw is None:
        return {"why": "numbers not readable"}
    x = np.frombuffer(raw[:len(raw) // (2 * k) * 2 * k], "<i2").reshape(-1, k).astype(float)
    x[x == -32768] = np.nan
    col = lambda name: x[:, names.index(name)] if name in names else np.full(len(x), np.nan)
    S, D, M, AS, AD = col("NBP Sys"), col("NBP Dias"), col("NBP Mean"), col("ABP Sys"), col("ABP Dias")
    ok = good(S, 60, 220) & good(D, 30, 130) & (S - D >= 10)
    at = np.flatnonzero(ok)                                          # a reading is new when the three values differ from the last ones shown, also after a gap
    if not len(at):
        return {"why": "fewer than four cuff readings"}
    trio = np.stack([S, D, np.nan_to_num(M)], 1)[at]
    new = at[np.r_[True, (trio[1:] != trio[:-1]).any(1)]]
    t = (a + new) / fs                                               # seconds since the start of the record
    keep, prev = [], -1e9
    for j, v in enumerate(t):
        if v - prev >= 300 and new[j] > 0:                           # a value that is there in the first second is old
            keep.append(j); prev = v
    keep = keep[:40]
    if len(keep) < 4:
        return {"why": "fewer than four cuff readings"}
    heads, wins, idx = {}, [], []
    for r, j in enumerate(keep):
        s0 = int((t[j] - 120) * FS)
        hit = next((g for g in seg if g[1] <= s0 and s0 + 3750 <= g[1] + g[2]), None)
        if hit is None:
            continue
        name, start, _ = hit
        if name not in heads:
            q = get(folder + name + ".hea")
            heads[name] = (signals(q), next((z.split()[0] for z in q.splitlines()[1:] if z and z[0] != "#"), None)) if q else ([], None)
        L, dat = heads[name]
        if "II" not in L or "PLETH" not in L or dat is None:
            continue
        raw = get(folder + dat, 2 * len(L) * (s0 - start), 2 * len(L) * (s0 - start + 3750))
        if raw is None or len(raw) != 7500 * len(L):
            continue
        z = np.frombuffer(raw, "<i2").reshape(-1, len(L)).astype(float)
        z[z == -32768] = np.nan
        e, g = z[:, L.index("II")].reshape(3, 1250), z[:, L.index("PLETH")].reshape(3, 1250)
        inp, fine = X.model_input(e, g)
        for c in range(3):
            if fine[c] and (X.ppg_quality(g[c]) or 0) >= .8:
                wins.append(inp[c]); idx.append(r)
    m, alone = np.full((len(keep), 2), np.nan), np.full((len(keep), 2), np.nan)
    if wins:
        both = np.stack(wins)
        ppg = both.copy()
        ppg[:, 0] = 0
        for v, inp in ((m, both), (alone, ppg)):
            P = X.read(models, inp).mean(1)
            for r in set(idx):
                v[r] = P[np.array(idx) == r].mean(0)
    art = np.full((len(keep), 2), np.nan)
    for r, j in enumerate(keep):
        i0, i1 = max(0, int(new[j] - 90 * fs)), max(1, int(new[j] - 30 * fs))
        for c, v, lo, hi in ((0, AS, 60, 220), (1, AD, 30, 130)):
            v = v[i0:i1]
            v = v[good(v, lo, hi)]
            art[r, c] = np.median(v) if len(v) >= .5 * (i1 - i0) else np.nan
    return {"t": t[keep] / 60, "y": np.stack([S[new[keep]], D[new[keep]]], 1), "m": m, "alone": alone, "art": art}


if __name__ == "__main__":
    split = json.load(open(glob.glob(os.environ.get("EXP2_SPLIT", "/kaggle/input/**/split_c6a9016f.json"), recursive=True)[0]))["patients"]
    used = sorted(k[6:] for k in split if k.startswith("mimic:"))
    models = [X.load(s, os.environ.get("EXP2_ROOT", "/kaggle/input")) for s in (0, 1, 2)]
    X.torch.set_num_threads(max(1, (os.cpu_count() or 2)))
    nums, waves = set(get("RECORDS-numerics").split()), {}
    for w in get("RECORDS-waveforms").split():
        waves.setdefault(w.split("/")[-2], []).append(w)
    order = [used[i] for i in np.random.default_rng(7).permutation(len(used)) if used[i] in waves]
    first, order = set(order[:SKIP]), order[SKIP:]
    assert not first & set(order)
    print(f"{len(used)} used people, {len(first)} of them in step E, {len(order)} others asked for", flush=True)
    P, why = [], {}
    with ThreadPoolExecutor(5) as ex:
        for k, d in enumerate(ex.map(one, order), 1):
            if d is None:
                why["time over"] = why.get("time over", 0) + 1
            elif "why" in d:
                why[d["why"]] = why.get(d["why"], 0) + 1
            else:
                P.append(d)
            if k % 40 == 0:
                print(f"  {k} people asked for, {len(P)} usable, {time.time() - T0:.0f} s", flush=True)
    for folder, key in ((OUT, "m"), (OUT.with_name(OUT.name + "_ppg"), "alone")):
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder / "people.npz", n=np.array([len(d["t"]) for d in P]), t=np.concatenate([d["t"] for d in P]), y=np.concatenate([d["y"] for d in P]), m=np.concatenate([d[key] for d in P]), art=np.concatenate([d["art"] for d in P]))
    n, g = np.array([len(d["t"]) for d in P]), np.concatenate([np.diff(d["t"]) for d in P])
    line = sum(np.isfinite(d["art"][1:]).all(1).sum() >= 3 for d in P)
    print(f"\n{len(P)} people with at least four real cuff readings, {n.sum()} readings; left out: {why}\nreadings per person, 10/25/50/75/90%: {np.percentile(n, [10, 25, 50, 75, 90]).tolist()} | minutes between readings: {np.percentile(g, [10, 25, 50, 75, 90]).round(1).tolist()}"
          f" | hours covered: {np.percentile([d['t'][-1] / 60 - d['t'][0] / 60 for d in P], [25, 50, 75]).round(1).tolist()} | readings with a usable signal just before: {np.mean(np.concatenate([np.isfinite(d['m'][:, 0]) for d in P])):.0%} | also with an arterial line: {line} people")
    print(f"DONE {time.time() - T0:.0f} s")
