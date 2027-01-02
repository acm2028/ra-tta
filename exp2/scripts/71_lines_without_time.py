"""Experiment 2, after the technical stop of 61_locked_24_hours.py on 1 January 2027, before any estimate: how many lines of the measurement table of the 24-hour group have no time stamp, and
does any of them hold a valid cuff reading? Printed are counts only, no pressure and no error."""
import glob
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2method as M  # noqa: E402

split = json.loads(Path(os.environ.get("EXP2_SPLIT") or glob.glob("/kaggle/input/**/exp2_worn/split.json", recursive=True)[0]).read_text())
tsv = os.environ.get("EXP2_TSV") or glob.glob("/kaggle/input/**/measurements_oscillometric.tsv", recursive=True)[0]
few = lambda n: "none" if n == 0 else "fewer than 10" if n < 10 else str(n)
with open(tsv) as f:
    head = f.readline().rstrip("\n").split("\t")
    lines = [line.rstrip("\n").split("\t") for line in f]
for name in ("development", "locked"):
    want = set(split[name])
    T = pd.DataFrame([v for v in lines if v[head.index("pid")] in want], columns=head)
    known = T.date_time.str.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d")
    empty = T.date_time.str.strip().str.lower().isin(["", "nan", "na", "nat", "none", "null"])
    valid = M.valid(T[["sbp", "dbp"]].apply(pd.to_numeric, errors="coerce").fillna(-1).values)
    wave = pd.to_numeric(T.waveforms_generated, errors="coerce").eq(1)
    print(f"{name}: {T.pid.nunique()} people, {len(T)} lines; time in the known form {known.sum()}, without a time {few(empty.sum())}, in another form {few((~known & ~empty).sum())}")
    odd = ~known
    print(f"  lines without a time or with another form: with a valid cuff reading {few((odd & valid).sum())}, with a pulse recording {few((odd & wave).sum())}, people {few(T.pid[odd].nunique())}")
print("DONE")
