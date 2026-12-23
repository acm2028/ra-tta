"""Patient-level, versioned split with a zero-overlap assertion (plan 6.1).

Patient keys are namespaced: 'vitaldb:<subjectid>' and 'mimic:<subject>'.
Every case of a patient goes to the patient's group, in PulseDB and raw VitalDB.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

GROUPS = ("train", "dev", "test")


class SplitError(RuntimeError):
    pass


def assign(groups: dict[str, set[str]]) -> dict[str, str]:
    """{group: patients} -> {patient: group}; raises if a patient is in two groups."""
    out: dict[str, str] = {}
    for g, pats in groups.items():
        for p in pats:
            if p in out and out[p] != g:
                raise SplitError(f"patient {p} in both {out[p]} and {g}")
            out[p] = g
    return out


def _case_order(clin: pd.DataFrame, eligible_cases: set[int], min_hours: float, seed: int, one_per_patient: bool) -> pd.DataFrame:
    """Eligible cases in the one fixed random order every raw-case choice uses."""
    c = clin[clin.caseid.isin(eligible_cases)].copy()
    if {"casestart", "caseend"} <= set(c.columns):
        c = c[(c.caseend - c.casestart) >= min_hours * 3600]
    c["pkey"] = "vitaldb:" + c.subjectid.astype(int).astype(str)
    c = c.iloc[np.random.default_rng(seed).permutation(len(c))]
    return c.drop_duplicates("pkey") if one_per_patient else c


def select_raw_cases(clin: pd.DataFrame, eligible_cases: set[int], taken: dict[str, str],
                     n_dev: int, n_test: int, min_hours: float, seed: int,
                     one_per_patient: bool = True) -> tuple[list[int], list[int]]:
    """Pick raw VitalDB dev and test cases from patients not in training.
    Dev patients must be new (in no group); test patients may already be test
    (e.g. PulseDB calibration-free test patients) but never train or dev.
    Selection uses no BP information."""
    c = _case_order(clin, eligible_cases, min_hours, seed, one_per_patient)
    fresh = c[~c.pkey.isin(taken)]
    dev = fresh.head(n_dev)
    rest = c[~c.pkey.isin(dev.pkey) & c.pkey.map(lambda p: taken.get(p, "test") == "test")]
    # prefer patients not already used elsewhere, then fall back to test-group patients
    rest = pd.concat([rest[~rest.pkey.isin(taken)], rest[rest.pkey.isin(taken)]])
    test = rest.head(n_test)
    if len(dev) < n_dev or len(test) < n_test:
        raise SplitError(f"not enough eligible cases: dev {len(dev)}/{n_dev}, test {len(test)}/{n_test}")
    return dev.caseid.astype(int).tolist(), test.caseid.astype(int).tolist()


def split_mimic(subjects: list[str], n_train: int, n_dev: int, seed: int) -> dict[str, set[str]]:
    subs = sorted(set(subjects))
    rng = np.random.default_rng(seed + 1)
    subs = [subs[i] for i in rng.permutation(len(subs))]
    if len(subs) < n_train + n_dev:
        raise SplitError(f"only {len(subs)} MIMIC subjects for {n_train}+{n_dev}")
    return {"train": {f"mimic:{s}" for s in subs[:n_train]},
            "dev": {f"mimic:{s}" for s in subs[n_train:n_train + n_dev]}}


def build_split_doc(patient_group: dict[str, str], cases: dict[str, list[int]],
                    case_patient: dict[int, str], meta: dict) -> dict:
    doc = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "meta": meta,
        "patients": dict(sorted(patient_group.items())),
        "raw_vitaldb_cases": {k: sorted(v) for k, v in cases.items()},
        "case_patient": {str(k): v for k, v in sorted(case_patient.items())},
    }
    doc["counts"] = {g: sum(1 for v in patient_group.values() if v == g) for g in GROUPS}
    body = json.dumps({k: doc[k] for k in ("patients", "raw_vitaldb_cases", "case_patient")}, sort_keys=True)
    doc["sha1"] = hashlib.sha1(body.encode()).hexdigest()
    assert_no_overlap(doc)
    return doc


def assert_no_overlap(doc: dict) -> None:
    pg = doc["patients"]
    bad = [p for p, g in pg.items() if g not in GROUPS]
    if bad:
        raise SplitError(f"unknown groups for {bad[:5]}")
    for grp, cases in doc["raw_vitaldb_cases"].items():
        for c in cases:
            p = doc["case_patient"].get(str(c))
            if p is None:
                raise SplitError(f"case {c} has no patient")
            if pg.get(p) != grp:
                raise SplitError(f"case {c} (patient {p}) listed as {grp} but patient is {pg.get(p)}")
    seen = {}
    for grp, cases in doc["raw_vitaldb_cases"].items():
        for c in cases:
            if c in seen:
                raise SplitError(f"case {c} in {seen[c]} and {grp}")
            seen[c] = grp


def save_split(doc: dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = path.with_name(f"{path.stem}_{doc['sha1'][:8]}{path.suffix}")
    out.write_text(json.dumps(doc, indent=1))
    (path.parent / "split_latest.txt").write_text(out.name)
    return out


def load_split(work_dir: Path) -> dict:
    work_dir = Path(work_dir)
    latest = work_dir / "splits" / "split_latest.txt"
    if not latest.exists():
        raise FileNotFoundError(
            f"no saved split in {latest.parent}: run scripts/02_build_split.py first and check that it "
            "finished (it stops without a split if the ID mapping is not verified; see "
            "reports/split_report.json)")
    name = latest.read_text().strip()
    doc = json.loads((work_dir / "splits" / name).read_text())
    assert_no_overlap(doc)
    return doc


def extend_with_mimic(doc: dict, subjects: list[str], n_train: int, n_dev: int, seed: int) -> dict:
    """Add MIMIC patients to an existing split; VitalDB patients keep their groups."""
    if any(p.startswith("mimic:") for p in doc["patients"]):
        raise SplitError("split already holds MIMIC patients")
    pg = dict(doc["patients"])
    pg.update(assign(split_mimic(subjects, n_train, n_dev, seed)))
    cp = {int(k): v for k, v in doc["case_patient"].items()}
    return build_split_doc(pg, doc["raw_vitaldb_cases"], cp, meta={**doc["meta"], "extends": doc["sha1"]})


def add_patients(doc: dict, groups: dict[str, list[str]]) -> dict:
    """Add new patients; nobody already in the split changes group."""
    new = assign({g: set(v) for g, v in groups.items()})
    known = set(new) & set(doc["patients"])
    if known:
        raise SplitError(f"already in the split: {sorted(known)[:3]}")
    cp = {int(k): v for k, v in doc["case_patient"].items()}
    return build_split_doc({**doc["patients"], **new}, doc["raw_vitaldb_cases"], cp,
                           meta={**doc["meta"], "extends": doc["sha1"]})


def add_test_cases(doc: dict, clin: pd.DataFrame, eligible_cases: set[int], n_total: int,
                   min_hours: float, seed: int) -> dict:
    """Bring the raw VitalDB test cases to n_total with patients who are in no group yet: the
    next ones in the random order phase 1 used. Nobody changes group; no BP information is used."""
    c = _case_order(clin, eligible_cases, min_hours, seed, True)
    old = doc["raw_vitaldb_cases"]["test"]
    new = c[~c.pkey.isin(doc["patients"])].head(max(0, n_total - len(old)))
    if len(old) + len(new) < n_total:
        raise SplitError(f"only {len(new)} new patients for {n_total - len(old)} more test cases")
    cp = {int(k): v for k, v in doc["case_patient"].items()} | {int(r.caseid): r.pkey for r in new.itertuples()}
    return build_split_doc({**doc["patients"], **{p: "test" for p in new.pkey}},
                           {**doc["raw_vitaldb_cases"], "test": old + new.caseid.astype(int).tolist()}, cp,
                           meta={**doc["meta"], "extends": doc["sha1"]})
