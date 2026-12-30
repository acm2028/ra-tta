"""Experiment 2, data of the 200 development people of Aurora-BP, third part: arm position and steps in daily life.

38_motion_and_windows.py showed that the daily-life files hold the motion sensor only with its average taken out, so the direction of gravity is lost there. The authors of the
dataset give arm angle, movement and the steps of the last 5 and 30 minutes in one table (features.tsv) for everybody, also for the 672 people of the two visits, who must not be opened
yet. So the table is not downloaded. It is read piece by piece over the network, only as far as the 200 people reach, and the reading stops before the lines of the 672. Of every line
only the number of the person is looked at; lines of other people are dropped unread. Private output, only averages over groups are printed."""
import glob
import json
import os
import time
import urllib.request
from pathlib import Path

import numpy as np

T0 = time.time()
one = lambda env, pat: os.environ.get(env) or glob.glob(pat, recursive=True)[0]
D = {k: v for k, v in np.load(one("EXP2_DEV", "/kaggle/input/**/exp2_worn/dev.npz")).items() if k != "feature"}
dev = json.loads(Path(one("EXP2_SPLIT", "/kaggle/input/**/exp2_worn/split.json")).read_text())["development"]
assert list(D["pid"]) == dev
OUT = Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_worn_steps"))
OUT.mkdir(parents=True, exist_ok=True)
URL = os.environ.get("EXP2_URL", "https://zenodo.org/records/19099166/files/features.tsv?download=1")
HEAD = 904                                                            # length of the first line, known from the public sample of the dataset
KEEP = ["arm_angle", "motion_level", "steps_last_five_mins", "steps_last_thirty_mins", "hr_optical", "sbp", "dbp"]
asked, waited = [0, 0], [0]


def piece(a, b):
    """Bytes a to b (both included) of the table; and its full length. Zenodo allows guests 60 requests a minute."""
    quick = "EXP2_URL" in os.environ
    time.sleep(0 if quick else 1.1)
    for wait in (15, 30, 60, 120, 240, 240, 240, None):               # a busy server (first run: "504 Gateway Time-out" after 2.5 minutes) is asked again later
        try:
            r = urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "research notebook (experiment 2)", "Range": f"bytes={a}-{b}"}), timeout=120)
            if r.status != 206:
                r.close()
                raise SystemExit("the server does not send parts of the table; nothing was read")
            x = r.read()
            if len(x) != b - a + 1:
                raise OSError("piece cut short")
            break
        except OSError as e:                                          # urllib's own errors are OSErrors too
            if wait is None or getattr(e, "code", 500) in (400, 401, 403, 404, 410, 416):
                raise
            waited[0] += 1
            time.sleep(.01 if quick else wait)
    asked[0] += 1; asked[1] += len(x)
    return x, int(r.headers["Content-Range"].rsplit("/", 1)[1])


head, size = piece(0, HEAD - 1)
if not head.endswith(b"\n") or head.count(b"\n") != 1:
    raise SystemExit("the first line does not have the length of the public sample; stopped")
names = head.decode().rstrip("\r\n").split("\t")
col, want, rows = {c: names.index(c) for c in ("pid", "phase", "measurement", *KEEP)}, set(dev), {}
first = piece(HEAD, HEAD)[0].decode()
low, high = min(dev), max(dev)
print(f"table of {size / 1e6:.0f} MB; its first person belongs to the {'24-hour group' if first == 'o' else 'other group'}")


def take(line):
    p = line.split(b"\t", 1)[0].decode()
    if p in want:
        v = line.decode().rstrip("\r\n").split("\t")
        rows[p, v[col["phase"]], v[col["measurement"]].replace("_", " ")] = [float(v[col[c]] or "nan") for c in KEEP]
    return p


STEP = int(os.environ.get("EXP2_STEP", 400000))
if first == "o":                                                      # the 24-hour group comes first: read forward and stop behind the last of the 200
    at, rest, seen = HEAD, b"", ""
    while at < size and seen <= high and not seen.startswith("a"):
        near = STEP if seen < high[:-2] else 4000 if seen < high else 800      # small steps towards the end, about one line at a time inside the last person
        x, _ = piece(at, min(at + near, size) - 1)
        at += len(x)
        lines = (rest + x).split(b"\n")
        rest = lines.pop()
        for line in lines:
            seen = take(line)
            if seen > high or seen.startswith("a"):
                break
else:                                                                 # it comes last: read backwards and stop before the first of the 200
    end, rest, seen = size, b"", "z"
    while end > HEAD and seen >= low and seen > "b":
        near = STEP if seen > low[:-2] + "~" else 4000 if seen > low else 800
        a = max(end - near, HEAD)
        x, _ = piece(a, end - 1)
        end = a
        lines = (x + rest).split(b"\n")
        rest = lines.pop(0) if a > HEAD else b""
        for line in reversed([v for v in lines if v]):
            seen = take(line)
            if seen < low or seen.startswith("a"):
                break
print(f"read {asked[1] / 1e6:.1f} of {size / 1e6:.0f} MB in {asked[0]} pieces, {waited[0]} times asked again; the last person looked at: {'inside the 24-hour group' if seen.startswith('o') else 'the first of the other group, dropped unread'}; {len(rows)} lines of {len({k[0] for k in rows})} development people")

A = np.full((len(D["t"]), 5), np.nan, np.float32)
fits = []
for r in range(len(A)):
    v = rows.get((dev[D["person"][r]], str(D["phase"][r]), str(D["name"][r])))
    if v:
        A[r] = v[:5]
        fits.append(abs(v[5] - D["y"][r, 0]) + abs(v[6] - D["y"][r, 1]))
if np.mean(np.array(fits) < .02) < .999:
    raise SystemExit("the pressures of the two tables do not agree")
np.savez_compressed(OUT / "steps.npz", steps=A, names=np.array(KEEP[:5]))
life = D["phase"] == "ambulatory"
print(f"matched {len(fits)} of {len(A)} readings, pressures the same in both tables. Daily life: arm angle {np.isfinite(A[life, 0]).mean():.0%}, movement {np.isfinite(A[life, 1]).mean():.0%}, steps {np.isfinite(A[life, 2]).mean():.0%} of {life.sum()} readings; "
      f"people with steps in at least 8 readings: {sum((np.isfinite(A[:, 2]) & life & (D['person'] == i)).sum() >= 8 for i in range(len(dev)))}")
ok = np.isfinite(A[:, 4]) & np.isfinite(D["rate"])
print(f"our pulse rate against that of the authors: median difference {np.median(D['rate'][ok] - A[ok, 4]):+.1f} beats a minute, within 5 beats in {np.mean(np.abs(D['rate'][ok] - A[ok, 4]) <= 5):.0%} of {ok.sum()} readings")
print("\nDaily life, averages over readings, SBP and DBP as distance from the person's own average\n| group | readings | people | SBP | DBP |\n|---|---|---|---|---|")
own = np.array([D["y"][life & (D["person"] == i)].mean(0) if (life & (D["person"] == i)).any() else [np.nan] * 2 for i in range(len(dev))])
d = D["y"] - own[D["person"]]
five, half, arm, move = A[:, 2], A[:, 3], A[:, 0], A[:, 1]
q = np.nanpercentile(move[life], [33, 67])
for name, i in (("no step in 5 minutes", five == 0), ("1 to 50 steps", (five > 0) & (five <= 50)), ("51 to 150", (five > 50) & (five <= 150)), ("more than 150", five > 150), ("no step in 30 minutes", half == 0), ("more than 600 steps in 30 minutes", half > 600),
                ("arm angle under 60 degrees", arm < 60), ("60 to 120", (arm >= 60) & (arm <= 120)), ("over 120", arm > 120), ("least movement (lowest third)", move <= q[0]), ("most movement (highest third)", move > q[1])):
    i = i & life
    if len(np.unique(D["person"][i])) >= 10:
        print(f"| {name} | {i.sum()} | {len(np.unique(D['person'][i]))} | {d[i, 0].mean():+.1f} | {d[i, 1].mean():+.1f} |")
print(f"DONE {time.time() - T0:.0f} s")
