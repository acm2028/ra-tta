"""PulseDB-VitalDB subject id -> VitalDB caseid -> VitalDB patient (plan 6.1).

The correspondence is a hypothesis tested against demographics in the VitalDB
clinical table (age, sex, height, weight); it is accepted only if agreement is
at least `min_demographic_agreement`. Two hypotheses are tested: the digits of
the PulseDB id are the caseid, or they are the VitalDB subjectid.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd


def id_digits(s) -> int | None:
    if isinstance(s, (int, np.integer)):
        return int(s)
    if isinstance(s, float) and np.isfinite(s):
        return int(s)
    # Real ids look like 'p000001_1': letters, the number, then an optional '_<n>'
    # suffix. The number is the FIRST digit run; the suffix is not part of it.
    m = re.fullmatch(r"[A-Za-z]*0*(\d+)(?:_\d+)?", str(s).strip())
    return int(m.group(1)) if m else None


def per_subject_demographics(subject: list, age, gender, height, weight) -> pd.DataFrame:
    df = pd.DataFrame({"pulsedb_id": [str(s) for s in subject],
                       "age": age, "gender": gender, "height": height, "weight": weight})
    agg = df.groupby("pulsedb_id", sort=False).agg(
        age=("age", "first"), gender=("gender", "first"), height=("height", "first"),
        weight=("weight", "first"), n_segments=("age", "size"),
        age_consistent=("age", lambda x: x.nunique(dropna=False) == 1))
    return agg.reset_index()


def _sex(v) -> str | None:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v).strip().upper()
    if s in ("M", "MALE", "1"):
        return "M"
    if s in ("F", "FEMALE", "0", "2"):
        return "F"
    return s[:1] or None


def test_hypothesis(subj: pd.DataFrame, clin: pd.DataFrame, key: str, tol) -> pd.DataFrame:
    """Join PulseDB subjects to clinical rows where id_digits == clin[key]."""
    s = subj.copy()
    s["num"] = s.pulsedb_id.map(id_digits)
    c = clin.copy()
    if key == "subjectid":  # a patient may have several cases: keep first for demographics
        c = c.sort_values("caseid").drop_duplicates("subjectid")
    m = s.merge(c, left_on="num", right_on=key, how="left", suffixes=("", "_clin"))
    found = m[key].notna()
    age_ok = (m.age - m.age_clin).abs() <= tol["age_tol_years"]
    sex_ok = m.gender.map(_sex) == m.sex.map(_sex)

    def close(a, b, t):
        both = a.notna() & b.notna()
        return (~both) | ((a - b).abs() <= t)

    h_ok = close(m.height, m.height_clin, tol["height_tol_cm"])
    w_ok = close(m.weight, m.weight_clin, tol["weight_tol_kg"])
    m["found"] = found
    m["age_ok"], m["sex_ok"], m["height_ok"], m["weight_ok"] = age_ok, sex_ok, h_ok, w_ok
    m["agree"] = found & age_ok & sex_ok & h_ok & w_ok
    return m


def map_pulsedb_vitaldb(subj: pd.DataFrame, clin: pd.DataFrame, cfg_map) -> tuple[pd.DataFrame, dict]:
    clin = clin.rename(columns={c: c.lower() for c in clin.columns})
    for col in ("age", "sex", "height", "weight"):
        if col not in clin.columns:
            raise KeyError(f"clinical table lacks '{col}'")
    clin = clin.rename(columns={"age": "age_clin", "height": "height_clin", "weight": "weight_clin"})
    nums = subj.pulsedb_id.map(id_digits)
    if nums.isna().any():
        raise ValueError(f"unparsed PulseDB ids: {subj.pulsedb_id[nums.isna()].head(5).tolist()}")
    if nums.nunique() != subj.pulsedb_id.nunique():
        raise ValueError(f"id parsing is not one-to-one: {subj.pulsedb_id.nunique()} PulseDB ids -> "
                         f"{nums.nunique()} numbers; check id_digits")
    results = {}
    tables = {}
    for key in ("caseid", "subjectid"):
        m = test_hypothesis(subj, clin, key, cfg_map)
        tables[key] = m
        results[key] = {"n_subjects": int(len(m)), "found": float(m.found.mean()),
                        "agreement": float(m.agree.mean()),
                        "agreement_by_field": {k: float((m.found & m[f"{k}_ok"]).mean())
                                               for k in ("age", "sex", "height", "weight")}}
    best = max(results, key=lambda k: results[k]["agreement"])
    accepted = results[best]["agreement"] >= cfg_map["min_demographic_agreement"]
    report = {"hypotheses": results, "best": best, "accepted": bool(accepted),
              "threshold": cfg_map["min_demographic_agreement"]}
    m = tables[best]
    cols = ["pulsedb_id", "num", "age", "age_clin", "gender", "sex", "height", "height_clin",
            "weight", "weight_clin"]
    report["disagreeing_rows"] = m.loc[~m.agree, cols].head(8).astype(str).to_dict("records")
    if best == "caseid":
        out = m[["pulsedb_id", "num", "subjectid", "agree"]].rename(columns={"num": "caseid"})
    else:
        out = m[["pulsedb_id", "num", "caseid", "agree"]].rename(columns={"num": "subjectid"})
    out = out.rename(columns={"subjectid": "vitaldb_patient"})
    report["disagreeing_examples"] = out.loc[~out.agree, "pulsedb_id"].head(20).tolist()
    return out, report
