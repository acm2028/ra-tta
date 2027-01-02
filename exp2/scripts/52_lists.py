"""Experiment 2, for the public registration: the fingerprints of the two drawn orders of never-used people in Boston and Seoul. Only names of records, coded numbers and the length of an
operation are read; no recording, no reading, no answer of anybody is opened. 63_boston_data.py and 66_seoul_data.py must find the same orders, or they stop."""
import glob
import hashlib
import json
import os
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

mark = lambda v: hashlib.sha256("\n".join(map(str, v)).encode()).hexdigest()
find = lambda rel: sorted(glob.glob(f"{os.environ.get('EXP2_ROOT', '/kaggle/input')}/**/{rel}", recursive=True))[0]
draw = lambda v: [v[i] for i in np.random.default_rng(20261230).permutation(len(v))]
split = json.loads(Path(find("split_c6a9016f.json")).read_text())["patients"]

# Boston: everybody with waveforms who was not used in experiment 1
names = urllib.request.urlopen(os.environ.get("EXP2_BASE", "https://physionet.org/files/mimic3wdb-matched/1.0/") + "RECORDS-waveforms", timeout=120).read().decode().split()
people, used = {w.split("/")[-2] for w in names}, {k[6:] for k in split if k.startswith("mimic:")}
never = sorted(people - used)
print(f"Boston: {len(people)} people with waveforms, {len(people & used)} of them used, {len(never)} never used\nsha256 of the drawn order: {mark(draw(never))}\n")

# Seoul: PPG and arm cuff, no arterial line, at least one hour, never used; of several operations the longest
clin, trks = pd.read_csv(find("ratta_work/cache/vitaldb_cases.csv"), usecols=["caseid", "subjectid", "casestart", "caseend"]), pd.read_csv(find("ratta_work/cache/vitaldb_trks.csv"))
has = lambda n: set(trks.loc[trks.tname == n, "caseid"].astype(int))
clin["person"], clin["hours"] = "vitaldb:" + clin.subjectid.astype(int).astype(str), (clin.caseend - clin.casestart) / 3600
pool = clin[clin.caseid.isin((has("SNUADC/PLETH") & has("Solar8000/NIBP_SBP") & has("Solar8000/NIBP_DBP")) - has("SNUADC/ART")) & (clin.hours >= 1) & ~clin.person.isin(split)]
pool = pool.sort_values(["person", "hours", "caseid"], ascending=[True, False, True]).drop_duplicates("person")
print(f"Seoul: {len(pool)} never-used people without an arterial line and with at least one hour\nsha256 of the drawn order: {mark(draw([int(c) for c in pool.caseid]))}")
