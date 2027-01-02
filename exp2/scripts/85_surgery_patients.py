"""Experiment 2, after the answers: age, sex, body mass index and known high blood pressure of the surgery patients, for the tables of the paper. Totals only, no error is calculated, nothing is compared.

Reads the open clinical table of VitalDB (a copy is kept by experiment 1) and the stored file of the locked run 66. The people who were judged are those of 64_judge_boston.py: the first 50 of the drawn
order who count teach. The patients of experiment 1 (training of the network, start of the 14 numbers) are described from its list of patients."""
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

IN = os.environ.get("EXP2_IN", "/kaggle/input")
find = lambda pat: sorted(glob.glob(f"{IN}/**/{pat}", recursive=True))[0]
PPG, CUFF, LINE = "SNUADC/PLETH", ("Solar8000/NIBP_SBP", "Solar8000/NIBP_DBP"), "SNUADC/ART"
ms = lambda v, k=0: f"{v.mean():.{k}f} ({v.std(ddof=1):.{k}f}), known for {v.notna().sum()}"


def describe(name, d):
    if len(d) < 10:
        return print(f"\n{name}: fewer than 10 people")
    age, sex = pd.to_numeric(d.age.astype(str).str.strip("> "), errors="coerce"), d.sex.astype(str).str.upper().str[0]
    print(f"\n{name}: {len(d)} people\n  age, mean (SD): {ms(age)}\n  women: {(sex == 'F').sum() / sex.isin(['F', 'M']).sum():.0%}\n  body mass index, mean (SD): {ms(pd.to_numeric(d.bmi, errors='coerce'), 1)}\n"
          f"  known high blood pressure: {pd.to_numeric(d.preop_htn, errors='coerce').mean():.0%}\n  emergency operation: {pd.to_numeric(d.emop, errors='coerce').mean():.0%}\n  hours of recording, median: {d.hours.median():.1f}", flush=True)


if __name__ == "__main__":
    clin, trks = pd.read_csv(find("cache/vitaldb_cases.csv")), pd.read_csv(find("cache/vitaldb_trks.csv"))
    split = json.loads(Path(find("splits/split_c6a9016f.json")).read_text())["patients"]
    clin["person"], clin["hours"] = "vitaldb:" + clin.subjectid.astype(int).astype(str), (clin.caseend - clin.casestart) / 3600
    print("Surgery patients (VitalDB, Seoul), described after the answers were known. Totals only.")
    has = lambda n: set(trks.loc[trks.tname == n, "caseid"].astype(int))
    both = has(PPG) & has(CUFF[0]) & has(CUFF[1])
    pool = clin[clin.caseid.isin(both - has(LINE)) & (clin.hours >= 1) & ~clin.person.isin(split)].sort_values(["person", "hours", "caseid"], ascending=[True, False, True]).drop_duplicates("person")
    order = np.random.default_rng(20261230).permutation(len(pool))    # the drawn order of 66_seoul_data.py
    drawn = np.sort(np.load(find("exp2_seoul/people_1_of_1.npz"))["drawn"].astype(int))
    print(f"{len(pool)} people in the draw (2,351 expected), {len(drawn)} count (2,337 expected)")
    assert len(pool) == 2351 and len(drawn) == 2337
    describe("Judged", pool.iloc[order[drawn[50:]]])
    first = clin.sort_values(["person", "hours", "caseid"], ascending=[True, False, True]).drop_duplicates("person")       # one row for each patient: the longest operation
    groups = pd.Series({k: v for k, v in split.items() if k.startswith("vitaldb:")})
    for g in sorted(groups.unique()):
        describe(f"Experiment 1, patients of the group '{g}'", first[first.person.isin(groups.index[groups == g])])
    print("DONE")
