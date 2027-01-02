"""Experiment 2, after the answer of main question 2 is known and stored: arm position, movement and steps of the same locked people, for the comparison 'a step counter in place of the pulse'
(45_comparison_again.py with EXP2_GIVEN=1). For information only. The table of the authors is read piece by piece as in 38b_arm_and_steps.py: only as far as these people reach, and never the
lines of the two-visit group. Of every line only the number of the person is looked at; lines of other people are dropped unread.

EXP2_WHO=development (the default) is the rehearsal: the script must find exactly the numbers of 38b_arm_and_steps.py again. EXP2_WHO=locked needs the registration and the second yes."""
import glob
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2final as Z  # noqa: E402

T0, WHO, OUT = time.time(), os.environ.get("EXP2_WHO", "development"), Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_worn_steps"))
one = lambda env, pat: os.environ.get(env) or next(iter(glob.glob(pat, recursive=True)), "")
URL = os.environ.get("EXP2_URL", "https://zenodo.org/records/19099166/files/features.tsv?download=1")
HEAD, STEP, KEEP = 904, int(os.environ.get("EXP2_STEP", 400000)), ["arm_angle", "motion_level", "steps_last_five_mins", "steps_last_thirty_mins", "hr_optical", "sbp", "dbp"]
asked = [0, 0, 0]


def piece(a, b):
    """Bytes a to b (both included) of the table, and its full length. Zenodo allows guests 60 requests a minute."""
    quick = "EXP2_URL" in os.environ
    time.sleep(0 if quick else 1.1)
    for wait in (15, 30, 60, 120, 240, 240, 240, None):
        try:
            r = urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "research notebook (experiment 2)", "Range": f"bytes={a}-{b}"}), timeout=120)
            if r.status != 206:
                r.close()
                raise SystemExit("the server does not send parts of the table; nothing was read")
            x = r.read()
            if len(x) != b - a + 1:
                raise OSError("piece cut short")
            break
        except OSError as e:
            if wait is None or getattr(e, "code", 500) in (400, 401, 403, 404, 410, 416):
                raise
            asked[2] += 1
            time.sleep(.01 if quick else wait)
    asked[0] += 1; asked[1] += len(x)
    return x, int(r.headers["Content-Range"].rsplit("/", 1)[1])


def table(who):
    """(person, phase, name) -> the seven columns, for these people only."""
    head, size = piece(0, HEAD - 1)
    if not head.endswith(b"\n") or head.count(b"\n") != 1:
        raise SystemExit("the first line does not have the known length; stopped")
    names, rows = head.decode().rstrip("\r\n").split("\t"), {}
    col, want, low, high = {c: names.index(c) for c in ("pid", "phase", "measurement", *KEEP)}, set(who), min(who), max(who)

    def take(line):
        p = line.split(b"\t", 1)[0].decode()
        if p in want:
            v = line.decode().rstrip("\r\n").split("\t")
            rows[p, v[col["phase"]], v[col["measurement"]].replace("_", " ")] = [float(v[col[c]] or "nan") for c in KEEP]
        return p

    if piece(HEAD, HEAD)[0] == b"o":                                  # the 24-hour group comes first: read forward and stop behind the last of these people
        at, rest, seen = HEAD, b"", ""
        while at < size and seen <= high and not seen.startswith("a"):
            x, _ = piece(at, min(at + (STEP if seen < high[:-2] else 4000 if seen < high else 800), size) - 1)
            at += len(x)
            lines = (rest + x).split(b"\n")
            rest = lines.pop()
            for line in lines:
                seen = take(line)
                if seen > high or seen.startswith("a"):
                    break
    else:                                                             # it comes last: read backwards and stop before the first of these people
        end, rest, seen = size, b"", "z"
        while end > HEAD and seen >= low and seen > "b":
            a = max(end - (STEP if seen > low[:-2] + "~" else 4000 if seen > low else 800), HEAD)
            x, _ = piece(a, end - 1)
            end = a
            lines = (x + rest).split(b"\n")
            rest = lines.pop(0) if a > HEAD else b""
            for line in reversed([v for v in lines if v]):
                seen = take(line)
                if seen < low or seen.startswith("a"):
                    break
    return rows


if __name__ == "__main__":
    if WHO == "locked":
        Z.unlocked("Aurora-BP, 24 hours, arm position and steps")
    OUT.mkdir(parents=True, exist_ok=True)
    who = json.loads(Path(one("EXP2_SPLIT", "/kaggle/input/**/exp2_worn/split.json")).read_text())[WHO]
    old = np.load(one("EXP2_STEPS", "/kaggle/input/**/exp2_worn_steps/steps.npz"))
    D = {k: v for k, v in np.load(one("EXP2_DEV", "/kaggle/input/**/exp2_worn/dev.npz") if WHO == "development" else one("EXP2_TESTED", "/kaggle/input/**/exp2_24_hours/people.npz")).items() if k in ("t", "person", "phase", "name", "y", "pid")}
    if [str(p) for p in D["pid"]] != who:
        raise SystemExit("the people of the file are not those of the list")
    rows, A, fits = table(who), np.full((len(D["t"]), 5), np.nan, np.float32), []
    for r in range(len(A)):
        v = rows.get((who[D["person"][r]], str(D["phase"][r]), str(D["name"][r])))
        if v:
            A[r] = v[:5]
            fits.append(abs(v[5] - D["y"][r, 0]) + abs(v[6] - D["y"][r, 1]))
    if np.mean(np.array(fits) < .02) < .999:
        raise SystemExit("the pressures of the two tables do not agree")
    print(f"read {asked[1] / 1e6:.1f} MB in {asked[0]} pieces, {asked[2]} times asked again; matched {len(fits)} of {len(A)} readings, pressures the same in both tables")
    if WHO == "development":
        same = np.array_equal(A, old["steps"], equal_nan=True)
        print(f"THE REHEARSAL {'PASSES: exactly' if same else 'FAILS: not'} the numbers of 38b_arm_and_steps.py")
    np.savez_compressed(OUT / "steps.npz", steps=np.concatenate([old["steps"], A]), names=np.array(KEEP[:5]))         # development people first, as in the file of 65
    life = D["phase"] == "ambulatory"
    print(f"daily life: arm angle {np.isfinite(A[life, 0]).mean():.0%}, movement {np.isfinite(A[life, 1]).mean():.0%}, steps {np.isfinite(A[life, 2]).mean():.0%} of {life.sum()} readings\nDONE {time.time() - T0:.0f} s")
