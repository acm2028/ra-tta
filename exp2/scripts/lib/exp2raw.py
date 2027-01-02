"""Experiment 2: from the files of Aurora-BP to the numbers that the method needs, by the same steps for development and for locked people.

The 24-hour group comes from the pulse windows that experiment 1 saved, the two-visit group from the recordings themselves (500 Hz). Both end in the format of dev.npz and more.npz
(30_split_and_dev_data.py, 38_motion_and_windows.py), so everything behind this file is the same code for all groups. The signal check is that of experiment 1 (ratta/signal, configs/fasttrack.yaml),
written here for the PPG alone; 60_rehearse_the_raw_data.py shows that it gives the saved windows again. Nothing is printed here."""
import hashlib
import io
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal as ss

import exp2lib as X
import exp2method as M

torch = X.torch
RAW, SEC, STEP = 500, 10, 5                                           # samples a second in the files; length of a window; least distance of two windows (seconds)
GAP, GOOD, CLEAN, BEATS = .004, .8, .9, 5                             # longest gap in seconds, limits of the signal check, fewest pulses
REST = lambda names: ~pd.Series(names).str.startswith("Exercise").values                                             # two-visit group: every reading but those after the exercise bike
VISIT = {"initial": 0, "return": 1}


# ------------------------------------------------------------------ one recording: up to two windows, as in 24_build_aurora.py of experiment 1
def filt(x, fs, lo, hi, order=2):
    return ss.sosfiltfilt(ss.butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band", output="sos"), x, padtype="even", padlen=min(len(x) - 1, int(fs)))


def longest_gap(x):
    b = np.flatnonzero(np.diff(np.r_[0, ~np.isfinite(x), 0]))
    return int((b[1::2] - b[::2]).max()) if len(b) else 0


def feet(y, fs):
    """Where each complete pulse of the filtered signal begins, in seconds (tangents that meet)."""
    d = np.gradient(y) * fs
    if not (d > 0).any():
        return np.array([])
    up, _ = ss.find_peaks(d, distance=int(.3 * fs), height=.3 * np.percentile(d, 98))
    out = []
    for i, u in enumerate(up):
        lo, hi = up[i - 1] if i else 0, up[i + 1] if i + 1 < len(up) else len(y) - 1
        m = lo + int(np.argmin(y[lo:u + 1]))
        if m == 0 or m >= u:
            continue
        top = ss.argrelmax(y[u:hi + 1])[0]
        if len(top) and y[u + int(top[0])] - y[m] > 0:
            out.append(u / fs - (y[u] - y[m]) / d[u])
    return np.array(out)


def alike(x, fs):
    """How much the pulses of a window look like their average: median correlation, NaN with too few pulses."""
    if np.ptp(x) == 0:
        return np.nan
    y = filt(x, fs, .5, 8.)
    f = feet(y, fs)
    if len(f) < BEATS + 1:
        return np.nan
    f = np.round(f * fs).astype(int)
    ln = np.diff(f)
    ok = (np.abs(ln - np.median(ln)) <= .2 * np.median(ln)) & (f[:-1] >= 0)
    if ok.sum() < BEATS:
        return np.nan
    grid = np.linspace(0, 1, 100)
    P = np.array([np.interp(grid, np.linspace(0, 1, n), y[s:s + n]) for s, n in zip(f[:-1][ok], ln[ok])])
    P -= P.mean(1, keepdims=True)
    sd, T = np.linalg.norm(P, axis=1), P.mean(0)
    return np.nan if (sd == 0).any() or np.linalg.norm(T) == 0 else float(np.median(P @ T / (sd * np.linalg.norm(T))))


def windows(ecg, ppg, sign=1):
    """The readable 10-second windows of one recording at 500 Hz: (windows, 1250) at 125 Hz in units of their own spread, and 1 = readable or 2 = clean. The ECG is only looked at for gaps."""
    n, L, x, level = len(ppg), SEC * RAW, [], []
    if n < L:
        return np.zeros((0, 1250), np.float16), np.zeros(0, np.int32)
    k = min(2, 1 + (n - L) // (STEP * RAW))
    for s in np.round(np.linspace(0, n - L, k)).astype(int) if k > 1 else [(n - L) // 2]:
        e, g = ecg[s:s + L], sign * ppg[s:s + L]
        if max(longest_gap(e), longest_gap(g)) > GAP * RAW:
            continue
        g = np.interp(np.arange(L), np.flatnonzero(np.isfinite(g)), g[np.isfinite(g)])
        q = alike(g, RAW)
        if not q >= GOOD:
            continue
        v = ss.resample_poly(g, up=1, down=4, padtype="edge")
        w = filt(v, 125, .5, 8.)
        w = w - w.mean()
        if w.std() > 1e-6 * (1 + np.abs(v).max()):
            x.append(np.clip(w / w.std(), -8, 8).astype(np.float32).astype(np.float16)); level.append(2 if q >= CLEAN else 1)
    return np.array(x, np.float16).reshape(-1, 1250), np.array(level, np.int32)


_open, ALIAS = {}, {}                                                 # ALIAS, for the rehearsal: a pretended archive -> (real archive, {its file: file of the real archive})


def recording(archive, name):
    """ECG and PPG of one file of the archive (a .zip or a folder); None if it is not there or has another time step."""
    name = str(name).replace("\\", "/").rsplit("/", 1)[-1]
    if archive in ALIAS:
        archive, names = ALIAS[archive]
        name = names.get(name)
    key = os.getpid(), str(archive)                                   # every process opens the archive itself: with a shared file position the parts of a .zip get mixed up
    if key not in _open:
        z = zipfile.ZipFile(archive) if str(archive).endswith(".zip") else None
        files = z.namelist() if z else map(str, Path(archive).rglob("*.tsv"))
        _open[key] = z, {f.rsplit("/", 1)[-1]: f for f in files if f.endswith(".tsv")}
    z, at = _open[key]
    f = at.get(name)
    if f is None:
        return None
    T = pd.read_csv(io.BytesIO(z.read(f)) if z else f, sep="\t", usecols=["t", "ekg", "optical"], dtype=np.float64)
    if len(T) < 2 or abs(np.median(np.diff(T.t.values)) * RAW - 1) > .01:
        return None
    return T.ekg.values, T.optical.values


def cut(job):
    """For a pool of processes: (reading, archive, file, sign) to (reading, windows, level)."""
    r, archive, name, sign = job
    d = recording(archive, name)
    return (r, *(windows(*d, sign) if d else (np.zeros((0, 1250), np.float16), np.zeros(0, np.int32))))


# ------------------------------------------------------------------ the table of the readings
def table(tsv, want):
    """The valid cuff readings of the people in `want`, in the order of time. Lines of all others are dropped unread."""
    want = set(want)
    with open(tsv) as f:
        head = f.readline().rstrip("\n").split("\t")
        rows = [v for v in (line.rstrip("\n").split("\t") for line in f) if v[head.index("pid")] in want]
    T = pd.DataFrame(rows, columns=head)
    four = T.date_time.str.match(r"\d{4}-").all()
    T["time"] = pd.to_datetime(T.date_time, format="%Y-%m-%d %H:%M:%S" if four else "%y-%m-%d %H:%M:%S")
    for c in ("sbp", "dbp", "waveforms_generated"):
        T[c] = pd.to_numeric(T[c], errors="coerce")
    T["wave"] = T.waveforms_generated.eq(1) & ~T.waveform_file_path.fillna("").str.lower().isin(["", "nan", "na", "none"])
    T = T[M.valid(T[["sbp", "dbp"]].fillna(-1).values)].sort_values(["pid", "time", "measurement"], kind="stable").reset_index(drop=True)
    T["measurement"] = T.measurement.str.replace("_", " ")
    return T


def names_of(tsv):
    """The coded numbers of everybody in a table; nothing else of a line is looked at."""
    with open(tsv) as f:
        k = f.readline().rstrip("\n").split("\t").index("pid")
        return sorted({line.split("\t", k + 1)[k] for line in f})


def person_marks(tsv):
    """One fingerprint for each person of a table, from the names and values of the readings and not from the number of the person. With it the people of the public sample are found again."""
    lines = {}
    with open(tsv) as f:
        head = f.readline().rstrip("\n").split("\t")
        k = [head.index(c) for c in ("pid", "phase", "measurement", "sbp", "dbp")]
        for line in f:
            v = line.rstrip("\n").split("\t")
            p, phase, name, s, d = (v[i] for i in k)
            if s and d:
                lines.setdefault(p, []).append(f"{phase}|{name.replace('_', ' ')}|{float(s):.1f}|{float(d):.1f}")
    return {p: hashlib.sha256("\n".join(sorted(v)).encode()).hexdigest() for p, v in lines.items()}


def disguise(T, people, tsv, archive):
    """For the rehearsal: the study visits of development people, written in the format of the closed two-visit group (other numbers of people, other names of readings). Returns the new number
    of each person and the name of the pretended archive."""
    call, count, rows, at = {p: f"a{9000 - i}" for i, p in enumerate(people)}, {}, [], {}
    for v in T[T.phase.isin(["initial", "return"]) & T.pid.isin(set(people))].itertuples():
        name = {"Sitting arm down": "Seated calibration", "Sitting arm lap": "Calibration start", "Sitting arm up": "Static challenge start", "Supine 1": "Static seated challenge", "Supine 2": "Temporal challenge start"}.get(v.measurement, "Exercise challenge start")
        k = count[v.pid, v.phase, name] = count.get((v.pid, v.phase, name), 0) + 1
        file = f"{call[v.pid]}.{v.phase}.{name.replace(' ', '_')}_{k}.tsv"
        rows.append([call[v.pid], v.phase, f"{name} {k}", v.time.strftime("%Y-%m-%d %H:%M:%S"), v.sbp, v.dbp, 18.5, 1., 1., f"measurements_auscultatory/{call[v.pid]}/{file}", int(v.wave), v.sbp - 2, v.dbp - 2, v.sbp + 2, v.dbp + 2, 4., 4.])
        at[file] = str(v.waveform_file_path).replace("\\", "/").rsplit("/", 1)[-1]
    head = "pid phase measurement date_time sbp dbp duration pressure_quality optical_quality waveform_file_path waveforms_generated primary_systolic primary_diastolic secondary_systolic secondary_diastolic consensus_systolic_error consensus_diastolic_error"
    Path(tsv).write_text("\n".join(["\t".join(head.split()), *("\t".join(map(str, r)) for r in rows)]) + "\n")
    ALIAS["two visits"] = archive, at
    return call, "two visits"


# ------------------------------------------------------------------ what the frozen networks say
def pulse_rate(x):
    """Beats per minute from the steepest points of the pulses in one window; NaN with fewer than five."""
    d = np.gradient(x.astype(float))
    up, _ = ss.find_peaks(d, distance=int(.3 * 125), height=.3 * np.percentile(d, 98))
    return 60 * 125 / np.median(np.diff(up)) if len(up) >= 5 else np.nan


def look(models, x):
    """Output (windows, runs, 2) and inner features (windows, runs x latent) of the surgery networks, from the PPG alone."""
    x = np.stack([np.zeros_like(x), x], 1).astype(np.float32)
    with torch.no_grad():
        Z = [torch.cat([e(torch.from_numpy(x[i:i + 1024])) for i in range(0, len(x), 1024)]) for e, *_ in models]
        return np.stack([h(z).numpy() * sd + mu for z, (_, h, mu, sd) in zip(Z, models)], 1), np.concatenate([z.numpy() for z in Z], 1)


def assemble(pids, T, pulses, models):
    """pulses: person -> (windows, reading of this person that each belongs to, level). Returns the two sets of arrays, as dev.npz and more.npz hold them."""
    size = 3 * models[0][1].in_features
    R, W, base = {k: [] for k in ("person", "t", "clock", "phase", "name", "y", "wave", "windows", "net", "feature", "rate")}, {"x": [], "reading": [], "level": []}, 0
    for i, pid in enumerate(pids):
        G = T[T.pid == pid]
        n, (x, rec, level) = len(G), pulses[pid]
        net, feat, rate, many = np.full((n, 3, 2), np.nan, np.float32), np.full((n, size), np.nan, np.float32), np.full(n, np.nan, np.float32), np.zeros(n, int)
        if len(x):
            o, z = look(models, x)
            hr = np.array([pulse_rate(v) for v in x])
            for r in np.unique(rec):
                k = rec == r
                net[r], feat[r], many[r] = o[k].mean(0), z[k].mean(0), k.sum()
                rate[r] = np.nanmean(hr[k]) if np.isfinite(hr[k]).any() else np.nan
        t = G.time
        for k, v in (("person", np.full(n, i)), ("t", (t - t.iloc[0]).dt.total_seconds().values / 60 if n else np.zeros(0)), ("clock", (t.dt.hour + t.dt.minute / 60 + t.dt.second / 3600).values),
                     ("phase", np.array(G.phase.tolist(), "U10")), ("name", np.array(G.measurement.tolist(), "U24")), ("y", G[["sbp", "dbp"]].values), ("wave", G.wave.values.astype(bool)), ("windows", many), ("net", net),
                     ("feature", feat), ("rate", rate)):
            R[k].append(v)
        W["x"].append(np.asarray(x, np.float16)); W["reading"].append(np.asarray(rec, np.int32) + base); W["level"].append(np.asarray(level, np.int32))
        base += n
    return {k: np.concatenate(v) for k, v in R.items()}, {k: np.concatenate(v) for k, v in W.items()}


def saved_windows(pid, T, file):
    """The 24-hour group: the windows that experiment 1 saved for one person, with the readings of the table that they belong to."""
    G, d = T[T.pid == pid], np.load(file)
    w, good = np.flatnonzero(G.wave.values), d["level_ppg"] >= 1
    if not (len(d["y"]) == len(w) and np.allclose(d["y"], G[["sbp", "dbp"]].values[w], atol=.01) and (d["phase"].astype(str) == np.array(G.phase.tolist(), str)[w]).all()):
        raise SystemExit("the table and the saved windows of a person do not fit together")
    return d["x"][good][:, 1], w[d["rec"][good]], d["level_ppg"][good]


def raw_windows(pids, T, archive, sign, pool):
    """From the recordings themselves: person -> (windows, reading of this person, level)."""
    first = {p: int(np.flatnonzero((T.pid == p).values)[0]) for p in pids if (T.pid == p).any()}
    jobs, out = [(r, archive, T.waveform_file_path[r], sign) for r in np.flatnonzero((T.wave & T.pid.isin(set(pids))).values)], {p: ([], [], []) for p in pids}
    for r, x, level in pool.imap(cut, jobs, chunksize=20):
        if len(x):
            p = T.pid[r]
            out[p][0].append(x); out[p][1].append(np.full(len(x), r - first[p])); out[p][2].append(level)
    return {p: tuple(np.concatenate(v) if v else e for v, e in zip(d, (np.zeros((0, 1250), np.float16), np.zeros(0, int), np.zeros(0, np.int32)))) for p, d in out.items()}


# ------------------------------------------------------------------ the answers to the few questions
def answers(raw, pids):
    """From the text of participants.tsv: age, woman, body mass index, known high pressure, medicine; then three more that only describe groups of people, height and weight. Lines of all
    others are dropped unread."""
    want = set(pids)
    lines = raw.decode().splitlines()
    head, keep = lines[0].split("\t"), {v[0]: v for v in (s.split("\t") for s in lines[1:]) if v[0] in want}
    num = lambda p, c: pd.to_numeric(pd.Series([keep[p][head.index(c)]]), errors="coerce").iloc[0] if p in keep else np.nan
    text = lambda p, c: keep[p][head.index(c)].strip() if p in keep else ""
    A = []
    for p in pids:
        kg, m, told = num(p, "weight") * .45359237, num(p, "height") * .0254, text(p, "self_report_htn")
        high = np.nan if np.isnan(num(p, "high_blood_pressure")) and not told else float(num(p, "high_blood_pressure") == 1 or told in ("managed", "unmanaged"))
        A.append([num(p, "age"), {"F": 1., "M": 0.}.get(text(p, "gender"), np.nan), kg / m ** 2 if m > 1 else np.nan, high, num(p, "cvd_meds"),
                  np.nan if not told else float(told == "unmanaged"), num(p, "fitzpatrick_scale"), 100 * m, kg])
    A = np.array(A, float)
    A[(A[:, 2] < 12) | (A[:, 2] > 80), 2] = np.nan
    return A


MORE = [*M.ASKED, "says high pressure is not treated", "skin tone (1 to 7)", "height in cm", "weight in kg"]


def visits(R, A):
    """The two-visit group as the method sees it: one dict per person with the readings at rest in the order of time, from the arrays of assemble() and the answers."""
    out = []
    for i in range(len(A)):
        k = np.flatnonzero((R["person"] == i) & REST(R["name"]))
        k = k[np.argsort(R["t"][k], kind="stable")]
        out.append({"id": i, "row": k, "t": R["t"][k], "clock": R["clock"][k], "home": np.zeros(len(k), bool), "y": R["y"][k].astype(float), "answers": A[i, :len(M.ASKED)], "F": R["feature"][k].astype(float),
                    "rate": R["rate"][k].astype(float)[:, None], "visit": np.array([VISIT.get(str(v), -1) for v in R["phase"][k]])})
    return out
