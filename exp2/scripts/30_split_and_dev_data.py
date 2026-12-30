"""Experiment 2, first step after the approval of 30 December 2026: the split of the 24-hour group of Aurora-BP by person, and the data of the development people.

RULE OF THE DRAW, written down before the run. The coded numbers of the 548 people are sorted and put into random order once, with numpy's default_rng(20261230). The first 200 are
for development. The other 348 are LOCKED: nothing of them is opened before the plan is frozen and registered, and only after a second yes. In the locked run the first 50 of the
200, in the drawn order, teach the device. The draw uses only the names of the files that experiment 1 saved, and no file is opened before it.

After the draw only the 200 are read: their lines of the measurement table, their pulse windows, and their answers. Every valid cuff reading is kept, also those without a readable
pulse. For each reading: the frozen network of experiment 1 (PPG alone, three training runs), its inner features, and the pulse rate. The output holds the 200 only, so no later
notebook can open the 348 by mistake. It stays private on Kaggle (data use agreement). The table with the answers is one file for all people of the dataset and holds no blood
pressure; the lines of everybody else are dropped unread.
Printed are only counts and averages over groups; counts under 10 people are printed as 'fewer than 10'."""
import glob
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2lib as X  # noqa: E402
import exp2method as M  # noqa: E402

torch, T0, FS = X.torch, time.time(), 125
N, DEV, TEACH = map(int, os.environ.get("EXP2_SMALL", "548,200,50").split(","))
OUT = Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_worn"))
OUT.mkdir(parents=True, exist_ok=True)
small = lambda n: "none" if n == 0 else "fewer than 10" if n < 10 else str(int(n))
mark = lambda v: hashlib.sha256("\n".join(v).encode()).hexdigest()

# ------------------------------------------------------------------ the draw
files = {Path(f).stem: f for f in glob.glob((os.environ.get("EXP2_NPZ") or "/kaggle/input/**/ratta_work/aurora") + "/*.npz", recursive=True)}
pids = sorted(files)
if len(pids) != N or len(set(pids)) != N or not all(p[0] == "o" for p in pids):
    raise SystemExit(f"expected {N} people of the 24-hour group, found {len(pids)}")
order = [pids[i] for i in np.random.default_rng(20261230).permutation(N)]
dev, locked = order[:DEV], order[DEV:]
split = {"rule": "sorted numbers, numpy default_rng(20261230).permutation, first 200 development, of these the first 50 teach in the locked run, the others locked", "drawn": "2026-12-30",
         "development": dev, "teach": dev[:TEACH], "locked": locked, "sha256": {"all, sorted": mark(pids), "development, drawn order": mark(dev), "teach, drawn order": mark(dev[:TEACH]),
                                                                              "locked, drawn order": mark(locked), "development, sorted": mark(sorted(dev)), "locked, sorted": mark(sorted(locked))}}
(OUT / "split.json").write_text(json.dumps(split, indent=1))
print(f"SPLIT: {len(dev)} development ({TEACH} of them teach in the locked run), {len(locked)} locked; numpy {np.__version__}")
for k, v in split["sha256"].items():
    print(f"  sha256 of the list '{k}': {v}")
files = {p: files[p] for p in dev}                                   # from here on the script does not know where the files of the others are
del locked, pids, order

# ------------------------------------------------------------------ the measurement table, lines of the 200 only
tsv = os.environ.get("EXP2_TSV") or glob.glob("/kaggle/input/**/measurements_oscillometric.tsv", recursive=True)[0]
want = set(dev)
with open(tsv) as f:
    head = f.readline().rstrip("\n").split("\t")
    rows = [v for v in (line.rstrip("\n").split("\t") for line in f) if v[head.index("pid")] in want]
T = pd.DataFrame(rows, columns=head)
four = T.date_time.str.match(r"\d{4}-").all()
T["time"] = pd.to_datetime(T.date_time, format="%Y-%m-%d %H:%M:%S" if four else "%y-%m-%d %H:%M:%S")
for c in ("sbp", "dbp", "waveforms_generated"):
    T[c] = pd.to_numeric(T[c], errors="coerce")
T["wave"] = T.waveforms_generated.eq(1) & ~T.waveform_file_path.fillna("").str.lower().isin(["", "nan", "na", "none"])
all_rows = len(T)
T = T[M.valid(T[["sbp", "dbp"]].fillna(-1).values)].sort_values(["pid", "time", "measurement"], kind="stable").reset_index(drop=True)
T["measurement"] = T.measurement.str.replace("_", " ")
print(f"table: {T.pid.nunique()} people, {all_rows} lines, {len(T)} with a valid cuff reading, {T.wave.sum()} of these with a pulse recording")

# ------------------------------------------------------------------ the pulse: frozen network, features, pulse rate
models = [X.load(s, os.environ["EXP2_MODELS"]) if "EXP2_MODELS" in os.environ else X.load(s) for s in (0, 1, 2)]


def pulse_rate(x):
    """Beats per minute from the steepest points of the pulses in one window; NaN with fewer than five."""
    d = np.gradient(x.astype(float))
    up, _ = find_peaks(d, distance=int(.3 * FS), height=.3 * np.percentile(d, 98))
    return 60 * FS / np.median(np.diff(up)) if len(up) >= 5 else np.nan


def look(x):
    """Network output (windows, runs, 2) and features (windows, 3 x latent) from the PPG alone."""
    x = x.astype(np.float32).copy()
    x[:, 0] = 0
    with torch.no_grad():
        Z = [torch.cat([e(torch.from_numpy(x[i:i + 1024])) for i in range(0, len(x), 1024)]) for e, *_ in models]
        return np.stack([h(z).numpy() * sd + mu for z, (_, h, mu, sd) in zip(Z, models)], 1), np.concatenate([z.numpy() for z in Z], 1)


R = {k: [] for k in ("person", "t", "clock", "phase", "name", "y", "wave", "windows", "net", "feature", "rate")}
for i, pid in enumerate(dev):
    G = T[T.pid == pid]
    d = np.load(files[pid])
    w = np.flatnonzero(G.wave.values)
    if not (len(d["y"]) == len(w) and np.allclose(d["y"], G[["sbp", "dbp"]].values[w], atol=.01) and (d["phase"].astype(str) == G.phase.values[w]).all()):
        raise SystemExit("the table and the saved windows of a person do not fit together")
    n, good = len(G), d["level_ppg"] >= 1
    net, feat, rate, many = np.full((n, 3, 2), np.nan, np.float32), None, np.full(n, np.nan, np.float32), np.zeros(n, int)
    if good.any():
        o, z = look(d["x"][good])
        hr, rec = np.array([pulse_rate(v) for v in d["x"][good][:, 1]]), w[d["rec"][good]]
        feat = np.full((n, z.shape[1]), np.nan, np.float32)
        for r in np.unique(rec):
            k = rec == r
            net[r], feat[r], many[r] = o[k].mean(0), z[k].mean(0), k.sum()
            rate[r] = np.nanmean(hr[k]) if np.isfinite(hr[k]).any() else np.nan
    if feat is None:
        feat = np.full((n, 3 * models[0][1].in_features), np.nan, np.float32)
    t = G.time
    for k, v in (("person", np.full(n, i)), ("t", (t - t.iloc[0]).dt.total_seconds().values / 60), ("clock", (t.dt.hour + t.dt.minute / 60 + t.dt.second / 3600).values), ("phase", G.phase.values.astype("U10")),
                 ("name", G.measurement.values.astype("U24")), ("y", G[["sbp", "dbp"]].values), ("wave", G.wave.values), ("windows", many), ("net", net), ("feature", feat), ("rate", rate)):
        R[k].append(v)
R = {k: np.concatenate(v) for k, v in R.items()}
print(f"pulse: {(R['windows'] > 0).sum()} of {len(R['y'])} readings have a readable pulse; pulse rate found in {np.isfinite(R['rate']).sum()}, between 40 and 150 in {np.nanmean((R['rate'][R['windows'] > 0] > 40) & (R['rate'][R['windows'] > 0] < 150)):.1%}, {time.time() - T0:.0f} s", flush=True)

# ------------------------------------------------------------------ the answers
if "EXP2_ANSWERS" in os.environ:
    raw = Path(os.environ["EXP2_ANSWERS"]).read_bytes()
else:
    get = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "research notebook (experiment 2)"}), timeout=120).read()
    entry = [f for f in json.loads(get("https://zenodo.org/api/records/19099166"))["files"] if f["key"] == "participants.tsv"][0]
    raw = get("https://zenodo.org/records/19099166/files/participants.tsv?download=1")
    if "md5:" + hashlib.md5(raw).hexdigest() != entry["checksum"]:
        raise SystemExit("participants.tsv does not have the checksum of the record")
    print(f"answers: participants.tsv, {len(raw)} bytes, checksum as in the record ({entry['checksum']})")
lines = raw.decode().splitlines()
head, keep = lines[0].split("\t"), {v[0]: v for v in (s.split("\t") for s in lines[1:]) if v[0] in want}
del raw, lines
num = lambda p, c: pd.to_numeric(pd.Series([keep[p][head.index(c)]]), errors="coerce").iloc[0] if p in keep else np.nan
text = lambda p, c: keep[p][head.index(c)].strip() if p in keep else ""
A = []
for p in dev:
    kg, m, told = num(p, "weight") * .45359237, num(p, "height") * .0254, text(p, "self_report_htn")
    high = np.nan if np.isnan(num(p, "high_blood_pressure")) and not told else float(num(p, "high_blood_pressure") == 1 or told in ("managed", "unmanaged"))
    A.append([num(p, "age"), {"F": 1., "M": 0.}.get(text(p, "gender"), np.nan), kg / m ** 2 if m > 1 else np.nan, high, num(p, "cvd_meds"),
              np.nan if not told else float(told == "unmanaged"), num(p, "fitzpatrick_scale"), 100 * m, kg])
A = np.array(A, float)
A[(A[:, 2] < 12) | (A[:, 2] > 80), 2] = np.nan
MORE = [*M.ASKED, "says high pressure is not treated", "skin tone (1 to 7)", "height in cm", "weight in kg"]
np.savez_compressed(OUT / "dev.npz", **R, answers=A, answer_names=np.array(MORE), pid=np.array(dev))

# ------------------------------------------------------------------ counts, for the plan
print(f"\nThe {DEV} development people\n| answer | known for | average |\n|---|---|---|")
for c, a in zip(MORE, A.T):
    print(f"| {c} | {np.isfinite(a).sum()} | {np.nanmean(a):.2f} |")
P = [np.flatnonzero(R["person"] == i) for i in range(DEV)]
life = [k[R["phase"][k] == "ambulatory"] for k in P]
n = np.array([len(k) for k in life])
print(f"\nvalid readings: first visit {(R['phase'] == 'initial').sum()}, daily life {n.sum()} (per person: median {np.median(n):.0f}, a quarter has at most {np.percentile(n, 25):.0f}, a quarter at least {np.percentile(n, 75):.0f}), return visit {(R['phase'] == 'return').sum()}")
print(f"people with at least 8 valid readings in daily life (they are judged): {(n >= 8).sum()}; without a single one: {small((n == 0).sum())}")
one = [next((c for c in M.FIRST if ((R["phase"][k] == "initial") & (R["name"][k] == c)).any()), "none of the three") for k in P]
print("first own reading: " + ", ".join(f"{c} {small(one.count(c))}" for c in (*M.FIRST, "none of the three")))
print(f"daily-life readings with a pulse recording {R['wave'][np.concatenate(life)].mean():.1%}, with a readable pulse {(R['windows'][np.concatenate(life)] > 0).mean():.1%}")
Y = [R["y"][k] for k in life if len(k) >= 8]
for j, bp in enumerate(("SBP", "DBP")):
    print(f"{bp} in daily life: average {np.mean([y[:, j].mean() for y in Y]):.1f}, between people SD {np.std([y[:, j].mean() for y in Y]):.1f}, inside a person SD {np.sqrt(np.mean([y[:, j].var(ddof=1) for y in Y])):.1f} mmHg")
hour = R["clock"][np.concatenate(life)].astype(int)
print("daily-life readings by hour of the day: " + ", ".join(f"{h}h {np.sum(hour == h)}" for h in range(24)))
tail = [str(v) for v in pd.Series(R["name"][R["phase"] == "initial"]).value_counts().head(14).index]
print("names in the first visit: " + ", ".join(tail))
print(f"saved: {sorted(p.name for p in OUT.iterdir())}, {sum(p.stat().st_size for p in OUT.iterdir()) / 1e6:.0f} MB\nDONE {time.time() - T0:.0f} s")
