"""Experiment 2, AFTER THE ANSWERS, exploratory (not registered): the pulse windows behind the network's values in intensive care. 63_boston_data.py kept only the values of the network; the
comparison methods that change the network (78, 79) need the windows themselves.

EXP2_WHO=used: the 399 patients of step J, who belong to the development. EXP2_WHO=locked: the 2,682 patients of main question 1 again, after their answer is known and stored. Nobody new is opened:
the script asks only for people who already count, and every time, every cuff reading and every value of the network must be the stored one. Printed are counts only, no blood pressure and no error."""
import glob
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2lib as X  # noqa: E402

BASE, T0, FS = "https://physionet.org/files/mimic3wdb-matched/1.0/", time.time(), 125
WHO, LIMIT, HOURS = os.environ.get("EXP2_WHO", "used"), 60 * float(os.environ.get("EXP2_MIN", 690)), 16
PART, PARTS = (int(v) for v in os.environ.get("EXP2_PART", "1/1").split("/"))
LINES, OUT = int(os.environ.get("EXP2_LINES", 5)), Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_boston_windows"))             # all notebooks together: at most 5 connections, 15 requests a second
own, gate, last, RATE = threading.local(), threading.Lock(), [0.0], 3 * LINES


def get(path, a=None, b=None, tries=12):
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
    raise ConnectionError("the server does not answer")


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


def one(p, ecg=False, least=3600):
    """Real cuff readings of one person with the network's estimate shortly before each. ecg=True and least=0: the conditions of step J."""
    if time.time() - T0 > LIMIT:
        return {"why": "time over"}
    best, need = None, {"PLETH", "II"} if ecg else {"PLETH"}
    for w in waves[p][:4]:
        h = get(w + ".hea")
        if h is None or w + "n" not in nums:
            continue
        lay, seg, unit = record(h)
        size = sum(n for _, _, n in seg if n >= 600 * FS)
        if "nicu" in unit.lower() or lay is None or size < max(1, least * FS) or (best and size <= best[0]):
            continue
        if need <= set(signals(get(w.rsplit("/", 1)[0] + "/" + lay + ".hea") or "")):
            N = get(w + "n.hea")
            if N and "NBP Sys" in signals(N):
                best = (size, w, seg, N)
    if best is None:
        return {"why": "no hour of PPG together with a cuff"}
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
    at = np.flatnonzero(good(S, 60, 220) & good(D, 30, 130) & (S - D >= 10))                                        # a reading is new when the three values differ from the last ones shown, also after a gap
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
    heads, wins, idx, like = {}, [], [], []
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
        if not need <= set(L) or dat is None:
            continue
        raw = get(folder + dat, 2 * len(L) * (s0 - start), 2 * len(L) * (s0 - start + 3750))
        if raw is None or len(raw) != 7500 * len(L):
            continue
        z = np.frombuffer(raw, "<i2").reshape(-1, len(L)).astype(float)
        z[z == -32768] = np.nan
        g = z[:, L.index("PLETH")].reshape(3, 1250)
        inp, fine = X.model_input(z[:, L.index("II")].reshape(3, 1250) if ecg else g, g)                            # without an ECG only the PPG decides whether a window can be used
        for c in range(3):
            q = X.ppg_quality(g[c]) if fine[c] else 0
            if (q or 0) >= .8:
                wins.append(inp[c]); idx.append(r); like.append(q)
    m = np.full((len(keep), 3, 2), np.nan)
    if wins:
        v = np.stack(wins)
        v[:, 0] = 0                                                  # the PPG alone
        with lock:
            P = X.read(models, v)
        for r in set(idx):
            m[r] = P[np.array(idx) == r].mean(0)
    art = np.full((len(keep), 2), np.nan)
    for r, j in enumerate(keep):
        i0, i1 = max(0, int(new[j] - 90 * fs)), max(1, int(new[j] - 30 * fs))
        for c, v, lo, hi in ((0, AS, 60, 220), (1, AD, 30, 130)):
            v = v[i0:i1]
            v = v[good(v, lo, hi)]
            art[r, c] = np.median(v) if len(v) >= .5 * (i1 - i0) else np.nan
    begin = w.rsplit("-", 2)[-2:]                                    # hour and minute at which the record begins (the dates of this database are shifted, the time of day is not)
    clock = int(begin[0]) + int(begin[1]) / 60 if all(v.isdigit() for v in begin) else np.nan
    return {"t": t[keep] / 60, "y": np.stack([S[new[keep]], D[new[keep]]], 1), "m": m, "x": np.array([v[1] for v in wins], np.float16).reshape(-1, 1250), "reading": np.array(idx, np.int32), "like": np.array(like, np.float32),
            "clock": clock}


def safe(p, **how):
    try:
        return one(p, **how)
    except ConnectionError:
        return {"why": "the server does not answer"}


def stored(files):
    """The saved readings of 63 or 13, one dict per person in the order of the file."""
    P = []
    for f in files:
        D = np.load(f)
        off = np.r_[0, np.cumsum(D["n"])]
        P += [{"place": int(D["drawn"][i]) if "drawn" in D else i, **{k: D[k][a:b] for k in ("t", "y", "m")}} for i, (a, b) in enumerate(zip(off[:-1], off[1:]))]
    return sorted(P, key=lambda d: d["place"])


lock = threading.Lock()
if __name__ == "__main__":
    split = json.load(open(glob.glob(os.environ.get("EXP2_SPLIT_OLD", "/kaggle/input/**/split_c6a9016f.json"), recursive=True)[0]))["patients"]
    used = sorted(k[6:] for k in split if k.startswith("mimic:"))
    models = [X.load(s, os.environ.get("EXP2_ROOT", "/kaggle/input")) for s in (0, 1, 2)]
    X.torch.set_num_threads(max(1, (os.cpu_count() or 2)))
    nums, waves = set(get("RECORDS-numerics").split()), {}
    for w in get("RECORDS-waveforms").split():
        waves.setdefault(w.split("/")[-2], []).append(w)
    few = int(os.environ.get("EXP2_N", 10 ** 6))
    if WHO == "locked":                                               # the order of the registration; only people who count are asked for
        never = sorted(set(waves) - set(used))
        order = [never[i] for i in np.random.default_rng(20261230).permutation(len(never))]
        old = stored(sorted(glob.glob(os.environ.get("EXP2_PEOPLE") or "/kaggle/input/**/exp2_boston/people_*.npz", recursive=True)))
        assert len(old) == 2682 or "EXP2_PEOPLE" in os.environ, len(old)
        mine = np.array_split(np.arange(len(old)), PARTS)[PART - 1][:few]
        if "EXP2_AGAIN" in os.environ:
            again = {int(v) for v in os.environ["EXP2_AGAIN"].split(",")}
            mine = [i for i, d in enumerate(old) if d["place"] in again]
        todo, how = [(order[old[i]["place"]], old[i]) for i in mine], {}
    else:                                                             # the order of step J; who counts is found again
        order = [used[i] for i in np.random.default_rng(7).permutation(len(used)) if used[i] in waves][700:][:few]
        old, how = stored([glob.glob(os.environ.get("EXP2_ALONE", "/kaggle/input/**/exp2_fresh_icu_ppg/people.npz"), recursive=True)[0]]), {"ecg": True, "least": 0}
        todo = [(p, None) for p in order]
    print(f"{WHO}, part {PART} of {PARTS}: {len(todo)} people asked for, {len(old)} stored", flush=True)
    P, why, far, k, missing = [], {}, {"t": 0., "y": 0., "m": 0.}, 0, []
    with ThreadPoolExecutor(LINES) as ex:
        for c, ((p, o), d) in enumerate(zip(todo, ex.map(lambda v: safe(v[0], **how), todo)), 1):
            if "why" not in d:
                if o is None:                                         # step J kept no names: the next person of the file with the same times
                    j = next((q for q in range(k, min(k + 20, len(old))) if len(old[q]["t"]) == len(d["t"]) and np.abs(old[q]["t"] - d["t"]).max() < 1e-3), None)
                    o, k = (None, k) if j is None else (old[j], j + 1)
                if o is None or len(o["t"]) != len(d["t"]):
                    d = {"why": "other readings than in the stored file"}
                else:
                    gap = {}
                    for v in far:
                        u, z = o[v], d[v]
                        z = z.mean(1) if z.ndim > u.ndim else z          # step J stored the average of the three networks
                        gap[v] = float(np.nanmax(np.abs(u - z), initial=0.)) if (np.isfinite(u) == np.isfinite(z)).all() else np.inf
                    if max(gap.values()) > 1e-3:
                        d = {"why": "other numbers than in the stored file"}
            if "why" in d:                                           # a part of the recording did not come: this person is asked for again in a second, short run
                why[d["why"]] = why.get(d["why"], 0) + 1
                missing.append(o["place"] if o else -1)
            else:
                far = {v: max(far[v], gap[v]) for v in far}
                P.append({**d, "place": o["place"]})
            if c % 100 == 0:
                print(f"  {c} people asked for, {len(P)} found again, {time.time() - T0:.0f} s; largest differences from the stored numbers: " + ", ".join(f"{a} {b:.1e}" for a, b in far.items()), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    base = np.r_[0, np.cumsum([len(d["t"]) for d in P])]
    np.savez_compressed(OUT / f"{WHO}_{PART}_of_{PARTS}.npz", place=np.array([d["place"] for d in P]), n=np.array([len(d["t"]) for d in P]), clock=np.array([d["clock"] for d in P]), x=np.concatenate([d["x"] for d in P]),
                        reading=np.concatenate([d["reading"] + b for d, b in zip(P, base)]), like=np.concatenate([d["like"] for d in P]), **{k: np.concatenate([d[k] for d in P]) for k in ("t", "y", "m")})
    print(f"\n{len(P)} people found again with {base[-1]} readings and {sum(len(d['x']) for d in P)} windows; left out: {why}; places to ask for again: {[v for v in missing if v >= 0]}\nlargest differences from the stored numbers: " + ", ".join(f"{a} {b:.1e}" for a, b in far.items())
          + f"\nTHE CHECK {'PASSES' if max(far.values()) < 1e-3 and (len(P) == (len(mine) if WHO == 'locked' else len(old)) or few < 10 ** 6) else 'FAILS'} (all below 0.001, nobody missing)\nDONE {time.time() - T0:.0f} s")
