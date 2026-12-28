"""Experiment 2, pilot step E (development only): does the method also work with REAL cuff readings in the other hospital?

People: MIMIC-III patients already used in experiment 1 (their results are known). Nobody new. Raw recordings from PhysioNet (open licence).
Every real cuff reading is compared with what the device would have shown just before it. ECG and PPG are taken 120 to 90 seconds before the value
appears, so the inflating cuff cannot disturb them. The trust model is learned on surgery patients, then only cuff readings of ICU patients are used.

RULE, fixed on 29 December 2026 before any result. GO if, with one real cuff reading about every 60 minutes as input, the method that learns the person and
the hospital (cuff readings of 50 others) (1) has a mean SBP error at least 0.5 mmHg below the last reading held, with the 95% interval below 0, (2) has a
lower mean SBP error than the two simple averages (all readings, last three readings), and (3) leaves fewer people more than 2 mmHg worse than holding
(SBP or DBP) than the trust copied from surgery does. Otherwise STOP and rethink."""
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
WANT, LIMIT, HOURS, FS = int(os.environ.get("EXP2_N", 700)), 60 * float(os.environ.get("EXP2_MIN", 100)), 16, 125
OUT = Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_real_icu"))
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
    m = np.full((len(keep), 2), np.nan)
    if wins:
        P = X.read(models, np.stack(wins)).mean(1)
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


# ------------------------------------------------------------------ surgery: where the trust model is learned
def surgery():
    D = np.load(os.environ.get("EXP2_IN") or glob.glob("/kaggle/input/**/exp2_pilot/minutes.npz", recursive=True)[0])
    L, out = D["length"], []
    off = np.r_[0, np.cumsum(L)]
    for i in range(len(L)):
        Y, R = D["Y"][off[i]:off[i + 1]].astype(float), D["P"][off[i]:off[i + 1]].astype(float).mean(1)
        R = np.stack([np.nanmean(R[max(0, t - 2):t + 1], 0) if np.isfinite(R[max(0, t - 2):t + 1, 0]).any() else [np.nan] * 2 for t in range(len(R))])
        s = np.flatnonzero(np.isfinite(Y[:, 0]) & np.isfinite(R[:, 0]))
        q = np.flatnonzero(np.isfinite(Y[:, 0]))
        if len(s) and (q > s[0]).sum() >= 45:
            out.append((np.r_[s[0], q[q > s[0]]], Y, R))
    return out


def draws(P, j, rng, sd=8., k=3):
    """Readings at random times, 3 to 120 minutes apart, with a random error: what the trust model is learned from."""
    out = []
    for q, Y, R in P:
        for _ in range(k):
            g = [q[0]]
            while len(g) < 24:
                r = q[q >= g[-1] + max(1, np.exp(rng.uniform(np.log(3), np.log(120))))]
                if not len(r):
                    break
                g.append(r[0])
            g = np.array(g)
            out.append((g.astype(float), Y[g, j] + rng.normal(0, sd, len(g)), R[g, j]))
    return out


GAPS, NAME = [0, 30, 60, 120], {0: "every reading", 30: "30 min apart", 60: "60 min apart", 120: "120 min apart"}
METHODS = ["last reading held", "mean of all readings", "mean of the last three readings", "trust copied from surgery", "+ learns the person", "+ person and hospital (25 people)", "+ person and hospital (50 people)", "+ person and hospital (100 people)",
           "person and hospital (50), no signals", "best case: learned from ICU cuff readings"]
SHOW = ("last reading held", "trust copied from surgery", "+ person and hospital (50 people)")


def interval(d, types, mu, pi, learn=True):
    """Half width of the 90% interval for the next cuff reading (cuff noise included)."""
    w = X.weights(d, mu, pi, learn)
    e = d["Q"][..., 0] + mu[0] * d["Q"][..., 1] + mu[1] * d["Q"][..., 2]
    c = (w * e).sum(0)
    return c, 1.645 * np.sqrt((w * (d["V"] + np.exp(2 * types[:, X.AT["sR"]].numpy())[:, None] + e ** 2)).sum(0) - c ** 2)


def evaluate(P, truth, rng, label):
    """P: people with t, y, m, art. truth: 'y' (the next cuff reading) or 'art' (arterial line at that moment)."""
    f, rows, cover, signed, info = rng.permutation(np.arange(len(P)) % 4), [], [], [], {}
    for j in (0, 1):
        th, noise = theta[j], (.25, 1.)
        ty, lab = X.make_types(th, noise)
        main, ro = np.flatnonzero((lab == [1, 1, 1, 1]).all(1))[0], lab[:, 2] == 0
        one_type, pi0, mu0 = np.eye(len(lab))[main], shares[j], th[:2].numpy()
        for g in GAPS:
            tab = {}
            for i, d in enumerate(P):
                r = X.spaced(d["t"], g)
                q = np.setdiff1d(np.arange(1, len(d["t"])), [])
                tab[i] = X.entry(ty, d["t"][r], d["y"][r, j], d["m"][r, j], d["t"][q], d["m"][q, j], d[truth][q, j])
            for q in range(4):
                tr, te = rng.permutation(np.flatnonzero(f != q)), np.flatnonzero(f == q)
                E = {"trust copied from surgery": (mu0, one_type, False), "+ learns the person": (mu0, pi0, True)}
                for n in (25, 50, 100):
                    E[f"+ person and hospital ({n} people)"] = (*X.hospital(tab, tr[:n], mu0, pi0), True)
                E["person and hospital (50), no signals"] = (*X.hospital(tab, tr[:50], mu0, pi0, allowed=ro), True)
                if (j, q) not in info:
                    seq = [(P[i]["t"][:24] - P[i]["t"][0], P[i]["y"][:24, j], P[i]["m"][:24, j]) for i in tr]
                    th2 = X.fit(seq, 6.)
                    info[j, q] = (th2, X.make_types(th2, noise)[0])
                th2, ty2 = info[j, q]
                t2 = {i: X.entry(ty2, P[i]["t"][(r := X.spaced(P[i]["t"], g))], P[i]["y"][r, j], P[i]["m"][r, j], P[i]["t"][1:], P[i]["m"][1:, j], P[i][truth][1:, j]) for i in np.r_[tr, te]}
                own2 = X.hospital(t2, tr, th2[:2].numpy(), np.full(len(lab), 1 / len(lab)), strength=2)
                for i in te:
                    d = tab[i]
                    v = np.isfinite(d["truth"])
                    if v.sum() < 3:
                        continue
                    for name in METHODS:
                        e = d["held"] if name == METHODS[0] else d["mean"] if name == METHODS[1] else np.array([d["y"][max(0, k - 3):k].mean() for k in d["n"]]) if name == METHODS[2] else X.estimate(t2[i], *own2) if name == METHODS[-1] else X.estimate(d, *E[name])
                        a = np.abs(e - d["truth"])[v]
                        rows.append((i, g, name, j, a.mean(), (a > 15).mean()))
                        if j == 0 and g == 60 and name in SHOW:
                            signed += [(name, x0, y0) for x0, y0 in zip(d["truth"][v], (e - d["truth"])[v])]
                    if truth == "y":
                        for name, (mu, pi, learn) in (("trust copied from surgery", E["trust copied from surgery"]), ("+ learns the person", E["+ learns the person"]), ("+ person and hospital (50 people)", E["+ person and hospital (50 people)"])):
                            c, h = interval(d, ty, mu, pi, learn)
                            cover.append((name, g, j, i, (np.abs(c - d["truth"]) <= h)[v].mean(), h[v].mean()))
    A = pd.DataFrame(rows, columns=["person", "gap", "method", "bp", "error", "over15"])
    T = A.pivot_table(index=["method", "gap", "person"], columns="bp", values="error")
    O = A[A.bp == 0].set_index(["method", "gap", "person"]).over15
    people = np.sort(A.person.unique())
    boot = rng.integers(0, len(people), (3000, len(people)))
    print(f"\n===== {label}: {len(people)} people =====\nSBP / DBP error (mmHg), share of readings with an SBP error above 15 mmHg, by the readings that the device may use")
    print("| method | " + " | ".join(NAME[g] for g in GAPS) + " |\n|" + "---|" * (len(GAPS) + 1))
    for m in METHODS:
        print(f"| {m} | " + " | ".join(f"{T.loc[(m, g)][0].mean():.1f} / {T.loc[(m, g)][1].mean():.1f}, {O.loc[(m, g)].mean():.0%}" for g in GAPS) + " |")
    for ref in (METHODS[0], METHODS[2], SHOW[1]):
        print(f"\nSBP error minus '{ref}' (95% interval); people more than 2 mmHg worse / better in SBP or DBP; more than 5 mmHg worse\n| method | " + " | ".join(NAME[g] for g in GAPS) + " |\n|" + "---|" * (len(GAPS) + 1))
        for m in METHODS:
            if m != ref:
                c = []
                for g in GAPS:
                    d = (T.loc[(m, g)] - T.loc[(ref, g)]).loc[people].values
                    lo, hi = np.percentile(d[:, 0][boot].mean(1), [2.5, 97.5])
                    c.append(f"{d[:, 0].mean():+.2f} ({lo:+.2f} to {hi:+.2f}); {(d > 2).any(1).mean():.0%} / {(d < -2).any(1).mean():.0%}; {(d > 5).any(1).mean():.0%}")
                print(f"| {m} | " + " | ".join(c) + " |")
    if cover:
        C = pd.DataFrame(cover, columns=["method", "gap", "bp", "person", "inside", "half"]).groupby(["method", "gap", "bp"])[["inside", "half"]].mean()
        print("\n90% interval for the next cuff reading: how often it holds the reading, and its half width (mmHg), SBP | DBP\n| method | " + " | ".join(NAME[g] for g in GAPS) + " |\n|" + "---|" * (len(GAPS) + 1))
        for m in ("trust copied from surgery", "+ learns the person", "+ person and hospital (50 people)"):
            print(f"| {m} | " + " | ".join(f"{C.loc[(m, g, 0)].inside:.0%}, {C.loc[(m, g, 0)].half:.0f} \\| {C.loc[(m, g, 1)].inside:.0%}, {C.loc[(m, g, 1)].half:.0f}" for g in GAPS) + " |")
    s = pd.DataFrame(signed, columns=["method", "truth", "e"])
    print("\nReading minus truth in SBP (mmHg), inputs 60 min apart, by true SBP: " + " | ".join(f"{m}: " + ", ".join(f"{a}-{b}: {s[(s.method == m) & (s.truth >= a) & (s.truth < b)].e.mean():+.1f} (mean size {s[(s.method == m) & (s.truth >= a) & (s.truth < b)].e.abs().mean():.1f}, n={((s.method == m) & (s.truth >= a) & (s.truth < b)).sum()})"
          for a, b in ((60, 100), (100, 140), (140, 221))) for m in SHOW))
    print(flush=True)
    return A, info


if __name__ == "__main__":
    print("RULE" + __doc__.split("RULE")[1].replace("\n", " "))
    split = json.load(open(glob.glob(os.environ.get("EXP2_SPLIT", "/kaggle/input/**/split_c6a9016f.json"), recursive=True)[0]))["patients"]
    used = sorted(k[6:] for k in split if k.startswith("mimic:"))
    models = [X.load(s, os.environ.get("EXP2_ROOT", "/kaggle/input")) for s in (0, 1, 2)]
    X.torch.set_num_threads(max(1, (os.cpu_count() or 2)))
    rng = np.random.default_rng(20261231)
    SUR = surgery()
    theta, shares = {}, {}
    for j in (0, 1):
        theta[j] = X.fit(draws(SUR, j, rng), 8.)
        ty, lab = X.make_types(theta[j], (.25, 1.))
        tab = {}
        for i, (q, Y, R) in enumerate(SUR):
            r = X.spaced(q.astype(float), 30)
            tab[i] = X.entry(ty, q[r], Y[q[r], j] + rng.normal(0, 8, len(r)), R[q[r], j], q[1:], R[q[1:], j], Y[q[1:], j])
        shares[j] = X.hospital(tab, range(len(SUR)), theta[j][:2].numpy(), np.full(len(lab), 1 / len(lab)), strength=2)[1]
    print(f"trust model learned on {len(SUR)} surgery patients ({time.time() - T0:.0f} s)", flush=True)
    nums, waves = set(get("RECORDS-numerics").split()), {}
    for w in get("RECORDS-waveforms").split():
        waves.setdefault(w.split("/")[-2], []).append(w)
    order = [used[i] for i in np.random.default_rng(7).permutation(len(used)) if used[i] in waves][:WANT]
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
    np.savez_compressed(OUT / "people.npz", n=np.array([len(d["t"]) for d in P]), t=np.concatenate([d["t"] for d in P]), y=np.concatenate([d["y"] for d in P]), m=np.concatenate([d["m"] for d in P]), art=np.concatenate([d["art"] for d in P]))
    n, g = np.array([len(d["t"]) for d in P]), np.concatenate([np.diff(d["t"]) for d in P])
    print(f"\n{len(P)} people with at least four real cuff readings, {n.sum()} readings; left out: {why}\nreadings per person, 10/25/50/75/90%: {np.percentile(n, [10, 25, 50, 75, 90]).tolist()} | minutes between readings: {np.percentile(g, [10, 25, 50, 75, 90]).round(0).tolist()}"
          f" | hours covered: {np.percentile([d['t'][-1] / 60 - d['t'][0] / 60 for d in P], [25, 50, 75]).round(1).tolist()} | readings with a usable signal just before: {np.mean(np.concatenate([np.isfinite(d['m'][:, 0]) for d in P])):.0%}")
    dif = [d["y"] - d["art"] for d in P]
    dif = [v[np.isfinite(v).all(1)] for v in dif]
    dif = [v for v in dif if len(v) >= 3]
    if dif:
        c = np.concatenate(dif)
        print(f"real cuff minus arterial line at the same time: {len(dif)} people, {len(c)} pairs | SBP mean {c[:, 0].mean():+.1f}, SD {c[:, 0].std():.1f} (between people {np.std([v[:, 0].mean() for v in dif]):.1f}, within {np.sqrt(np.mean([v[:, 0].var() for v in dif])):.1f})"
              f" | DBP mean {c[:, 1].mean():+.1f}, SD {c[:, 1].std():.1f} (between {np.std([v[:, 1].mean() for v in dif]):.1f}, within {np.sqrt(np.mean([v[:, 1].var() for v in dif])):.1f})", flush=True)
    A, info = evaluate(P, "y", rng, "REAL CUFF READINGS IN THE ICU, judged by the next cuff reading")
    A.to_csv(OUT / "errors.csv", index=False)
    Q = [d for d in P if np.isfinite(d["art"][1:, 0]).sum() >= 3 and np.isfinite(d["art"][1:, 1]).sum() >= 3]
    if len(Q) >= 40:
        evaluate(Q, "art", rng, "REAL CUFF READINGS IN THE ICU, judged by the arterial line at the same moment")
    for j in (0, 1):
        for name, th in (("surgery, simulated readings", theta[j]), ("ICU, real cuff readings", info[j, 0][0])):
            print(f"{'SBP' if j == 0 else 'DBP'}, {name}: " + ", ".join(f"{k} {(v.exp() if l else v):.2f}" for k, v, l in zip(X.NAMES, th, X.LOG)))
    print(f"DONE {time.time() - T0:.0f} s")
