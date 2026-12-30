"""Experiment 2, data for a supporting question (pressure that moves fast): arm-cuff readings during surgery in Seoul (VitalDB, open data) with the estimate of the surgery network from the PPG
alone, 30 seconds that end 90 seconds before each value appears on the monitor. The network was trained on other patients of this hospital.

EXP2_WHO=used (the default) is the rehearsal on patients who are already used. EXP2_WHO=locked opens the people whom nobody has used, once, after the main questions, and needs the address of the
public registration and the second yes. Printed are counts only, no blood pressure and no error."""
import glob
import gzip
import hashlib
import io
import json
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal as ss

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2final as Z  # noqa: E402
import exp2lib as X  # noqa: E402
import exp2raw as R  # noqa: E402

RULES = """WHO COUNTS (plan, sections 5 and 6): people of VitalDB who were not used in experiment 1 and have no arterial line, with an operation of at least one hour that has the PPG and arm-cuff
readings; of several operations the longest. At least four valid readings, at least one minute apart. THE DRAW: the numbers of these people are sorted and put into random order by numpy's
default_rng(20261230). The first 50 who count teach the place and are never judged."""
API, ROOT, T0, FS = os.environ.get("EXP2_API", "https://api.vitaldb.net"), os.environ.get("EXP2_ROOT", "/kaggle/input"), time.time(), 500
WHO, LIMIT, OUT = os.environ.get("EXP2_WHO", "used"), 60 * float(os.environ.get("EXP2_MIN", 660)), Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_seoul"))
PPG, CUFF, LINE = "SNUADC/PLETH", ("Solar8000/NIBP_SBP", "Solar8000/NIBP_DBP"), "SNUADC/ART"
find = lambda rel: sorted(glob.glob(f"{ROOT}/**/ratta_work/{rel}", recursive=True))[0]
mark, lock = (lambda v: hashlib.sha256("\n".join(map(str, v)).encode()).hexdigest()), threading.Lock()


def track(case, name):
    """Times and values of one track; a waveform gives only the first times and then one value after the other."""
    for k in range(8):
        try:
            with urllib.request.urlopen(f"{API}/{tid[(case, name)]}", timeout=120) as r:
                raw = r.read()
            raw = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
            d = pd.read_csv(io.BytesIO(raw), dtype=np.float64).iloc[:, :2].values
            return d[:, 0], d[:, 1]
        except (OSError, ValueError):
            time.sleep(min(60, 3 * 2 ** k))
    raise ConnectionError("the server does not answer")


def one(case):
    if time.time() - T0 > LIMIT:
        return {"why": "time over"}
    (ts, s), (td, d) = (track(case, n) for n in CUFF)
    a = pd.DataFrame({"t": np.round(ts, 1), "s": s}).dropna().merge(pd.DataFrame({"t": np.round(td, 1), "d": d}).dropna(), on="t").sort_values("t")
    a = a[a.s.between(60, 220) & a.d.between(30, 130) & (a.s - a.d >= 10)]
    if len(a) < 4:
        return {"why": "fewer than four cuff readings"}
    t, y = a.t.values, a[["s", "d"]].values
    new = np.r_[False, (np.diff(y, axis=0) != 0).any(1) | (np.diff(t) > 60)]                                         # a value that is there from the start is old
    keep, prev = [], -1e9
    for j in np.flatnonzero(new):
        if t[j] - prev >= 60:
            keep.append(j); prev = t[j]
    if len(keep) < 4:
        return {"why": "fewer than four cuff readings"}
    tw, w = track(case, PPG)
    if len(w) < 3600 * FS or not np.isfinite(tw[0]):
        return {"why": "less than one hour of PPG"}
    wins, idx = [], []
    for r, j in enumerate(keep):
        i0 = int(round((t[j] - 120 - tw[0]) * FS))
        for c in range(3):
            g = w[i0 + c * 10 * FS:i0 + (c + 1) * 10 * FS] if i0 >= 0 else w[:0]
            if len(g) < 10 * FS or R.longest_gap(g) > R.GAP * R.RAW:
                continue
            g = np.interp(np.arange(len(g)), np.flatnonzero(np.isfinite(g)), g[np.isfinite(g)])
            if not R.alike(g, FS) >= R.GOOD:
                continue
            v = ss.resample_poly(g, up=1, down=4, padtype="edge")
            q = R.filt(v, 125, .5, 8.)
            q = q - q.mean()
            if q.std() > 1e-6 * (1 + np.abs(v).max()):
                wins.append(np.clip(q / q.std(), -8, 8).astype(np.float32)); idx.append(r)
    m = np.full((len(keep), 3, 2), np.nan)
    if wins:
        with lock:
            P, _ = R.look(models, np.stack(wins))
        for r in set(idx):
            m[r] = P[np.array(idx) == r].mean(0)
    return {"t": t[keep] / 60, "y": y[keep], "m": m, "art": np.full((len(keep), 2), np.nan)}


if __name__ == "__main__":
    print(RULES + "\n", flush=True)
    clin, trks = pd.read_csv(find("cache/vitaldb_cases.csv")), pd.read_csv(find("cache/vitaldb_trks.csv"))
    used = json.loads(Path(find("splits/split_c6a9016f.json")).read_text())["patients"]
    if WHO == "locked":
        Z.unlocked("Seoul, never-used people")
    has = lambda n: set(trks.loc[trks.tname == n, "caseid"].astype(int))
    clin["person"], clin["hours"] = "vitaldb:" + clin.subjectid.astype(int).astype(str), (clin.caseend - clin.casestart) / 3600
    both = has(PPG) & has(CUFF[0]) & has(CUFF[1])
    pool = clin[clin.caseid.isin(both - has(LINE) if WHO == "locked" else both) & (clin.hours >= 1) & (~clin.person.isin(used) if WHO == "locked" else clin.person.isin(used))]
    pool = pool.sort_values(["person", "hours", "caseid"], ascending=[True, False, True]).drop_duplicates("person")
    cases = [int(pool.caseid.values[i]) for i in np.random.default_rng(20261230).permutation(len(pool))]
    if WHO != "locked":
        cases = cases[:int(os.environ.get("EXP2_N", 60))]
    names = trks[trks.tname.isin([PPG, *CUFF])].drop_duplicates(["caseid", "tname"])
    tid = {(int(c), n): v for c, n, v in zip(names.caseid, names.tname, names.tid)}                                  # a plain dictionary: a pandas index that several threads ask for the first time is not safe
    if WHO == "locked" and os.environ.get("EXP2_ORDER_SHA", "") != mark(cases):
        raise SystemExit(f"the drawn order {mark(cases)} is not that of the registration (EXP2_ORDER_SHA); nothing was opened")
    models = [X.load(s, os.environ.get("EXP2_MODELS", ROOT)) for s in range(3)]
    X.torch.set_num_threads(max(1, os.cpu_count() or 2))
    print(f"{WHO}: {len(pool)} people, {len(cases)} asked for; sha256 of the drawn order {mark(cases)}", flush=True)
    P, why, place = [], {}, []
    with ThreadPoolExecutor(4) as ex:
        for k, d in enumerate(ex.map(one, cases), 1):
            if "why" in d:
                why[d["why"]] = why.get(d["why"], 0) + 1
            else:
                P.append(d); place.append(k - 1)
            if k % 100 == 0:
                print(f"  {k} people asked for, {len(P)} count, {time.time() - T0:.0f} s", flush=True)
    if "time over" in why:
        raise SystemExit("the time was too short; nothing is saved")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "people_1_of_1.npz", drawn=np.array(place), n=np.array([len(d["t"]) for d in P]), **{k: np.concatenate([d[k] for d in P]) for k in ("t", "y", "m", "art")})
    n, gap = np.array([len(d["t"]) for d in P]), np.concatenate([np.diff(d["t"]) for d in P])
    print(f"\n{len(P)} people count, {n.sum()} readings; left out: {why}\nreadings per person, 10/25/50/75/90%: {np.percentile(n, [10, 25, 50, 75, 90]).tolist()}; minutes between readings: {np.percentile(gap, [10, 50, 90]).round(1).tolist()}; "
          f"readings with a usable pulse just before: {np.mean(np.concatenate([np.isfinite(d['m'][:, 0, 0]) for d in P])):.0%}")
    if WHO != "locked":                                               # does the time axis of the pulse fit that of the cuff? The network follows the readings best at the right moment
        r = [np.corrcoef(d["m"][:, :, 0].mean(1)[k], d["y"][k, 0])[0, 1] for d in P for k in [np.isfinite(d["m"][:, 0, 0])] if k.sum() >= 6 and d["y"][k, 0].std() > 0]
        print(f"used patients only: the network's value and the cuff reading inside a person, average correlation {np.nanmean(r):.2f} ({len(r)} people)")
    print(f"DONE {time.time() - T0:.0f} s")
