"""Experiment 2, step 1: how many people were never used in experiment 1?

Reads two saved outputs of experiment 1 and changes nothing in them:
  - VitalDB's case table and track index (cache/), as downloaded on 22 December 2026
  - the last patient split of experiment 1 (split_c6a9016f.json): who is in training, development or test
For people who were never used, only recordings, hours and the NUMBER of cuff readings are counted.
Their blood pressure values are not printed, summarised or saved.
"""
import glob
import gzip
import io
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ECG, PPG, ART = "SNUADC/ECG_II", "SNUADC/PLETH", "SNUADC/ART"
CUFF = ("Solar8000/NIBP_SBP", "Solar8000/NIBP_DBP")
SPLIT = "split_c6a9016f.json"
API = "https://api.vitaldb.net"
OUT = Path("/kaggle/working/exp2_count")
OUT.mkdir(parents=True, exist_ok=True)


def find(rel):
    hits = sorted(glob.glob(f"/kaggle/input/**/ratta_work/{rel}", recursive=True))
    if not hits:
        raise SystemExit(f"no attached output holds {rel}")
    print("input:", hits[0], f"({len(hits)} copies)" if len(hits) > 1 else "")
    return hits[0]


clin = pd.read_csv(find("cache/vitaldb_cases.csv"))
trks = pd.read_csv(find("cache/vitaldb_trks.csv"))
split = json.loads(Path(find(f"splits/{SPLIT}")).read_text())
used, case_patient = split["patients"], split["case_patient"]
print("split sha1", split["sha1"][:8], "| groups", split["counts"], "| VitalDB cases", clin.caseid.nunique(), "patients", clin.subjectid.nunique())
who = pd.Series(used)
print("people in the split by source and group:", pd.crosstab(who.index.str.split(":").str[0], who.values).to_dict("index"))

clin["person"] = "vitaldb:" + clin.subjectid.astype(int).astype(str)
clin["hours"] = (clin.caseend - clin.casestart) / 3600
clin["is_used"] = clin.person.isin(used)
has = {n: set(trks.loc[trks.tname == n, "caseid"].astype(int)) for n in (ECG, PPG, ART, *CUFF)}
print("cases with each track:", {n: len(v) for n, v in has.items()})
names = trks.tname.value_counts()
print("track names with NIBP, ART, PLETH or ECG:", names[names.index.str.contains("NIBP|ART|PLETH|ECG", regex=True)].to_dict())

both = has[ECG] & has[PPG]
cuff = has[CUFF[0]] & has[CUFF[1]]
SETS = {
    "arterial line (ECG + PPG + arterial pressure)": both & has[ART],
    "real cuff (ECG + PPG + cuff readings), any": both & cuff,
    "real cuff, no arterial line": (both & cuff) - has[ART],
    "arterial line and real cuff": both & cuff & has[ART],
    "arterial line or real cuff": both & (cuff | has[ART]),
}
rows = []
for name, cases in SETS.items():
    for h in (1, 2, 3, 4):
        c = clin[clin.caseid.isin(cases) & (clin.hours >= h)]
        n = c[~c.is_used]
        rows.append({"set": name, "at_least_h": h, "people_all": c.person.nunique(), "people_used": c[c.is_used].person.nunique(),
                     "people_NEVER_used": n.person.nunique(), "cases_never_used": len(n), "median_h": round(n.hours.median(), 2)})
T = pd.DataFrame(rows)
T.to_csv(OUT / "never_used_counts.csv", index=False)
print("\nPEOPLE NEVER USED (a person counts once, however many operations)\n" + T.to_string(index=False))

# the 144 people of PulseDB's own test file: in the test group, but without a raw case of test A
pulse = [p for p, g in used.items() if g == "test" and p.startswith("vitaldb:") and p not in set(case_patient.values())]
c = clin[clin.person.isin(pulse) & (clin.hours >= 1)]
print(f"\nPulseDB test file, no model ever run on them: {len(pulse)} people; with a raw case of at least 1 h and ECG + PPG + arterial pressure: "
      f"{c[c.caseid.isin(both & has[ART])].person.nunique()}; with ECG + PPG + real cuff: {c[c.caseid.isin(both & cuff)].person.nunique()}")

# number of real cuff readings per person: from the time stamps only
tid = trks[trks.tname.isin(CUFF)].drop_duplicates(["caseid", "tname"]).set_index(["caseid", "tname"]).tid


def track(case, name):
    for k in range(4):
        try:
            with urllib.request.urlopen(f"{API}/{tid[(case, name)]}", timeout=60) as r:
                raw = r.read()
            if raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
            d = pd.read_csv(io.BytesIO(raw))
            d.columns = ["t", "v"][: len(d.columns)]
            return d.dropna()
        except Exception as e:
            err = e
            time.sleep(2 * (k + 1))
    raise err


# format check on people who are already used (test A), values may be shown for them
u = clin[clin.is_used & clin.caseid.isin(both & cuff & has[ART]) & (clin.hours >= 2)].caseid.astype(int).tolist()
for case in u[:3]:
    d = track(case, CUFF[0])
    print(f"\nformat, used case {case}: {len(d)} rows; first rows", d.head(12).values.round(1).tolist())
    print("  seconds between rows, quantiles 5/50/95:", np.quantile(np.diff(d.t), [.05, .5, .95]).round(1).tolist() if len(d) > 1 else None)


def readings(case):
    """How many cuff readings, and how far apart. A new reading: SBP or DBP changes, or more than 60 s without a row."""
    try:
        a, b = track(case, CUFF[0]), track(case, CUFF[1])
        d = a.merge(b, on="t", how="inner", suffixes=("_s", "_d")).sort_values("t")
        if len(d) < 2:
            return {"caseid": case, "rows": len(d), "readings": len(d)}
        new = np.r_[True, (np.diff(d.v_s) != 0) | (np.diff(d.v_d) != 0) | (np.diff(d.t) > 60)]
        g = np.diff(d.t.values[new]) / 60
        return {"caseid": case, "rows": len(d), "row_gap_s": float(np.median(np.diff(d.t))), "readings": int(new.sum()),
                "gap_min_median": float(np.median(g)) if len(g) else np.nan, "gap_min_p90": float(np.quantile(g, .9)) if len(g) else np.nan,
                "span_h": float((d.t.values[new][-1] - d.t.values[new][0]) / 3600)}
    except Exception as e:
        return {"caseid": case, "error": repr(e)[:80]}


def summary(label, cases):
    t0 = time.time()
    with ThreadPoolExecutor(6) as ex:
        R = pd.DataFrame(list(ex.map(readings, cases)))
    R = R.merge(clin[["caseid", "person", "hours"]], on="caseid")
    bad = int(R.error.notna().sum()) if "error" in R else 0
    q = lambda k: [round(float(v), 2) for v in R[k].quantile([.1, .25, .5, .75, .9])]
    print(f"\n{label}: {len(R)} cases, {R.person.nunique()} people, {bad} not readable ({time.time() - t0:.0f} s)")
    print("  seconds between rows (median of cases):", round(float(R.row_gap_s.median()), 1))
    print("  readings per case, 10/25/50/75/90%:", q("readings"), "| minutes between readings (median per case):", q("gap_min_median"), "| hours covered:", q("span_h"))
    best = R.sort_values("readings", ascending=False).drop_duplicates("person")
    print("  people with at least n readings:", {n: int((best.readings >= n).sum()) for n in (5, 10, 15, 20, 30, 40, 60)})
    return R


rng = np.random.default_rng(20261228)
only = clin[clin.caseid.isin(SETS["real cuff, no arterial line"]) & (clin.hours >= 1)]
A = summary("USED people with arterial line and cuff", [int(x) for x in rng.permutation(u)[:120]])
B = summary("NEVER USED, real cuff, no arterial line, at least 1 h", only[~only.is_used].caseid.astype(int).tolist())
art = clin[clin.caseid.isin(SETS["arterial line and real cuff"]) & (clin.hours >= 1) & ~clin.is_used]
C = summary("NEVER USED, arterial line and real cuff, at least 1 h", art.caseid.astype(int).tolist())
pd.concat([B.assign(set="cuff_only"), C.assign(set="line_and_cuff")])[["caseid", "set", "readings", "gap_min_median", "span_h", "hours"]].to_csv(OUT / "never_used_cuff_counts.csv", index=False)

n = clin[clin.caseid.isin(SETS["arterial line or real cuff"]) & (clin.hours >= 1) & ~clin.is_used].drop_duplicates("person")
print("\nwho they are (never used, one row per person):", len(n), "| age quartiles", pd.to_numeric(n.age.astype(str).str.replace(">", ""), errors="coerce").quantile([.25, .5, .75]).tolist(),
      "| sex", n.sex.value_counts().to_dict(), "| anaesthesia" , n.ane_type.value_counts().to_dict() if "ane_type" in n else "", "| department", n.department.value_counts().to_dict() if "department" in n else "")
print("\nDONE")
