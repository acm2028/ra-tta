"""Experiment 2, data for main question 1: real cuff readings of intensive care patients in Boston (MIMIC-III Waveform Database Matched Subset, open licence) with the network's estimate from the
PPG alone, 30 seconds that end 90 seconds before each value appears on the monitor. The steps are those of 13_fresh_people.py.

EXP2_WHO=used (the default) is the rehearsal: the first people of step J, who are already used, must give the numbers of step J again. EXP2_WHO=locked opens the people whom nobody has used. It works
only with the address of the public registration and the second yes. Printed are counts only, no blood pressure and no error."""
import glob
import hashlib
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
import exp2final as Z  # noqa: E402
import exp2lib as X  # noqa: E402

RULES = """WHO COUNTS (plan, sections 5 and 6): people of the database who were not used in experiment 1, not from the newborn unit, with one record (the longest of their first four) that holds the PPG in
pieces of at least 10 minutes, one hour or more in total, and real cuff readings; at least four valid ones, at least 5 minutes apart, in the first 16 hours, at most 40. An ECG is not asked for,
because the method uses the PPG alone.
THE DRAW: the numbers of all never-used people are sorted and put into random order by numpy's default_rng(20261230). The first 50 who count teach the place and are never judged."""
BASE, T0, FS = "https://physionet.org/files/mimic3wdb-matched/1.0/", time.time(), 125
WHO, LIMIT, HOURS = os.environ.get("EXP2_WHO", "used"), 60 * float(os.environ.get("EXP2_MIN", 660)), 16
PART, PARTS = (int(v) for v in os.environ.get("EXP2_PART", "1/1").split("/"))
OUT = Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_boston"))
own, gate, last, RATE = threading.local(), threading.Lock(), [0.0], 15
mark = lambda v: hashlib.sha256("\n".join(v).encode()).hexdigest()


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
            if fine[c] and (X.ppg_quality(g[c]) or 0) >= .8:
                wins.append(inp[c]); idx.append(r)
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
    return {"t": t[keep] / 60, "y": np.stack([S[new[keep]], D[new[keep]]], 1), "m": m, "art": art}


def collect(order, **how):
    P, who, why = [], [], {}
    with ThreadPoolExecutor(5) as ex:
        for k, (p, d) in enumerate(zip(order, ex.map(lambda p: one(p, **how), order)), 1):
            if "why" in d:
                why[d["why"]] = why.get(d["why"], 0) + 1
            else:
                P.append(d); who.append(p)
            if k % 100 == 0:
                print(f"  {k} people asked for, {len(P)} count, {time.time() - T0:.0f} s", flush=True)
    return P, who, why


lock = threading.Lock()
if __name__ == "__main__":
    print(RULES + "\n", flush=True)
    split = json.load(open(glob.glob(os.environ.get("EXP2_SPLIT_OLD", "/kaggle/input/**/split_c6a9016f.json"), recursive=True)[0]))["patients"]
    used = sorted(k[6:] for k in split if k.startswith("mimic:"))
    if WHO == "locked":
        Z.unlocked("Boston, never-used people")
    models = [X.load(s, os.environ.get("EXP2_ROOT", "/kaggle/input")) for s in (0, 1, 2)]
    X.torch.set_num_threads(max(1, (os.cpu_count() or 2)))
    nums, waves = set(get("RECORDS-numerics").split()), {}
    for w in get("RECORDS-waveforms").split():
        waves.setdefault(w.split("/")[-2], []).append(w)
    if WHO != "locked":
        order = [used[i] for i in np.random.default_rng(7).permutation(len(used)) if used[i] in waves][700:][:int(os.environ.get("EXP2_N", 60))]                # the order of step J
        P, who, why = collect(order, ecg=True, least=0)
        old = np.load(glob.glob(os.environ.get("EXP2_ALONE", "/kaggle/input/**/exp2_fresh_icu_ppg/people.npz"), recursive=True)[0])
        off = np.r_[0, np.cumsum(old["n"])]
        n = off[len(P)]
        far = {k: np.nanmax(np.abs(np.concatenate([d[k].mean(1) if k == "m" else d[k] for d in P]) - old[k][:n])) if len(P) and old["n"][:len(P)].tolist() == [len(d["t"]) for d in P] else np.inf for k in ("t", "y", "m", "art")}
        ok = max(far.values()) < 1e-3
        print(f"\n{len(order)} used people asked for, {len(P)} count as in step J; largest differences from the saved numbers: " + ", ".join(f"{k} {v:.1e}" for k, v in far.items()) + f"\nTHE REHEARSAL {'PASSES' if ok else 'FAILS'} (all below 0.001)")
        P, who, why = collect(order)
        print(f"with the conditions of the locked run (no ECG needed, one hour of PPG): {len(P)} count; left out: {why}\nDONE {time.time() - T0:.0f} s")
        raise SystemExit(0 if ok else 1)
    never = sorted(set(waves) - set(used))
    order = [never[i] for i in np.random.default_rng(20261230).permutation(len(never))]
    print(f"people with waveforms {len(waves)}, never used {len(never)}; sha256 of the drawn order {mark(order)}", flush=True)
    if os.environ.get("EXP2_ORDER_SHA", "") != mark(order):
        raise SystemExit("this order is not that of the registration (EXP2_ORDER_SHA); nothing was opened")
    mine = np.array_split(np.arange(len(order)), PARTS)[PART - 1]
    P, who, why = collect([order[i] for i in mine])
    if "time over" in why:
        raise SystemExit("the time was too short; nothing is saved, the part must be cut smaller")
    OUT.mkdir(parents=True, exist_ok=True)
    place = {p: i for i, p in enumerate(order)}
    np.savez_compressed(OUT / f"people_{PART}_of_{PARTS}.npz", drawn=np.array([place[p] for p in who]), n=np.array([len(d["t"]) for d in P]), **{k: np.concatenate([d[k] for d in P]) for k in ("t", "y", "m", "art")})
    n = np.array([len(d["t"]) for d in P])
    print(f"\npart {PART} of {PARTS}: {len(mine)} people asked for, {len(P)} count, {n.sum()} readings; left out: {why}\nreadings per person, 10/25/50/75/90%: {np.percentile(n, [10, 25, 50, 75, 90]).tolist()}; readings with a usable pulse just before: "
          f"{np.mean(np.concatenate([np.isfinite(d['m'][:, 0, 0]) for d in P])):.0%}; people with an arterial line at three or more readings: {sum(np.isfinite(d['art'][1:]).all(1).sum() >= 3 for d in P)}\nDONE {time.time() - T0:.0f} s")
