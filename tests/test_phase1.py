import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from synth import synth_record, write_fake_subset  # noqa: E402

from ratta.config import load_config  # noqa: E402
from ratta.data.mapping import id_digits, map_pulsedb_vitaldb, per_subject_demographics  # noqa: E402
from ratta.data.split import (add_test_cases, SplitError, assert_no_overlap, assign, build_split_doc,  # noqa: E402
                              select_raw_cases, split_mimic)
from ratta.io.pulsedb import PulseDBSubset, guess_fields, identify_channels  # noqa: E402
from ratta.signal.abp import detect_abp_beats, window_targets  # noqa: E402
from ratta.signal.ecg import alignment_check, ecg_to_art_lags, r_peaks  # noqa: E402
from ratta.signal.filters import windows  # noqa: E402

CFG = load_config(ROOT / "configs" / "fasttrack.yaml")


# ---------------- config ----------------
def test_config_roundtrip_pickle():
    c2 = pickle.loads(pickle.dumps(CFG))
    assert c2.targets.min_valid_beats == 5 and c2.paths.work_dir == CFG.paths.work_dir


# ---------------- PulseDB reader ----------------
@pytest.mark.parametrize("char_gender", [False, True])
def test_pulsedb_reader(tmp_path, char_gender):
    subjects = ["p000101", "p000102", "p000203"]
    subj, sig = write_fake_subset(tmp_path / "s.mat", subjects, segs_per_subject=4, char_gender=char_gender)
    with PulseDBSubset(tmp_path / "s.mat") as s:
        assert s.n == 12
        roles = guess_fields(s.fields())
        assert roles["subject"] == "Subject" and roles["signals"] == "Signals" and roles["gender"] == "Gender"
        assert s.read_vector("Subject") == subj
        assert s.read_vector("Gender")[:2] == ["M", "M"]
        assert s.signal_shape("Signals") == (12, 3, 1250)
        x = s.read_signals("Signals", [7, 2, 5])
        assert x.shape == (3, 3, 1250)
        np.testing.assert_allclose(x[0, 2], sig[:, 2, 7])       # unsorted indices keep order
        np.testing.assert_allclose(x[1, 0], sig[:, 0, 2])
        blocks = list(s.iter_signal_blocks("Signals", block=5))
        assert [b[1].shape[0] for b in blocks] == [5, 5, 2]
        ch = identify_channels(s.read_signals("Signals", slice(0, 12)))
        assert ch["guess"] == {"abp": 2, "ecg": 0, "ppg": 1}


# ---------------- mapping ----------------
def _clin(ids, ages, shift_case=0):
    return pd.DataFrame({"caseid": [i + shift_case for i in ids], "subjectid": [i * 10 for i in ids],
                         "age": ages, "sex": ["M" if k % 2 == 0 else "F" for k in range(len(ids))],
                         "height": 170.0, "weight": 65.0, "casestart": 0, "caseend": 4 * 3600})


def test_mapping_caseid_verified():
    subj = ["p000101"] * 2 + ["p000102"] * 2 + ["p000203"] * 2
    ages = [40 + 101 % 30] * 2 + [40 + 102 % 30] * 2 + [40 + 203 % 30] * 2
    gender = ["M", "M", "F", "F", "M", "M"]
    st = per_subject_demographics(subj, ages, gender, [170.0] * 6, [65.0] * 6)
    clin = _clin([101, 102, 203], [40 + 101 % 30, 40 + 102 % 30, 40 + 203 % 30])
    m, rep = map_pulsedb_vitaldb(st, clin, CFG.mapping)
    assert rep["best"] == "caseid" and rep["accepted"]
    assert m.set_index("pulsedb_id").loc["p000203", "vitaldb_patient"] == 2030


def test_mapping_rejected_when_demographics_disagree():
    subj = ["p000101", "p000102", "p000203"]
    st = per_subject_demographics(subj, [41, 42, 43], ["M", "F", "M"], [170.0] * 3, [65.0] * 3)
    clin = _clin([101, 102, 203], [70, 71, 72])
    _, rep = map_pulsedb_vitaldb(st, clin, CFG.mapping)
    assert not rep["accepted"]


def test_id_digits_real_format():
    assert id_digits("p000001_1") == 1 and id_digits("p000203_1") == 203     # suffix is not the id
    assert id_digits("p000101") == 101 and id_digits(12.0) == 12 and id_digits("??") is None


def test_mapping_with_suffixed_ids():
    st = per_subject_demographics(["p000101_1", "p000102_1", "p000203_1"], [41, 42, 43],
                                  ["M", "F", "M"], [170.0] * 3, [65.0] * 3)
    m, rep = map_pulsedb_vitaldb(st, _clin([101, 102, 203], [41, 42, 43]), CFG.mapping)
    assert rep["accepted"] and rep["hypotheses"]["caseid"]["agreement"] == 1.0
    assert m.vitaldb_patient.tolist() == [1010, 1020, 2030]


def test_mapping_stops_on_id_collision():
    st = per_subject_demographics(["p000101_1", "p000101_2"], [41, 42], ["M", "F"], [170.0] * 2, [65.0] * 2)
    with pytest.raises(ValueError):
        map_pulsedb_vitaldb(st, _clin([101, 102], [41, 42]), CFG.mapping)


# ---------------- split ----------------
def test_split_overlap_detected():
    with pytest.raises(SplitError):
        assign({"train": {"vitaldb:1"}, "test": {"vitaldb:1"}})


def test_raw_case_selection_and_doc():
    clin = pd.DataFrame({"caseid": range(1, 401), "subjectid": [i // 2 for i in range(1, 401)],
                         "casestart": 0, "caseend": [7200] * 400})
    taken = assign({"train": {f"vitaldb:{i}" for i in range(0, 50)},
                    "test": {f"vitaldb:{i}" for i in range(50, 60)}})
    dev, test = select_raw_cases(clin, set(range(1, 401)), taken, 20, 40, 1.0, seed=1)
    cp = {int(r.caseid): f"vitaldb:{r.subjectid}" for r in clin.itertuples()}
    groups = {"train": {p for p, g in taken.items() if g == "train"},
              "test": {p for p, g in taken.items() if g == "test"} | {cp[c] for c in test},
              "dev": {cp[c] for c in dev}}
    pg = assign(groups)
    assert all(pg[cp[c]] == "dev" for c in dev) and not any(taken.get(cp[c]) for c in dev)
    assert not any(pg[cp[c]] == "train" for c in test)
    assert len({cp[c] for c in dev + test}) == 60          # one case per patient
    doc = build_split_doc(pg, {"dev": dev, "test": test}, {c: cp[c] for c in dev + test}, meta={})
    bad = json.loads(json.dumps(doc))
    bad["patients"][cp[dev[0]]] = "train"
    with pytest.raises(SplitError):
        assert_no_overlap(bad)


def test_added_test_cases_are_the_next_in_the_same_order():
    clin = pd.DataFrame({"caseid": range(1, 401), "subjectid": [i // 2 for i in range(1, 401)],
                         "casestart": 0, "caseend": [7200] * 400})
    cp = {int(r.caseid): f"vitaldb:{r.subjectid}" for r in clin.itertuples()}
    base = {"train": {f"vitaldb:{i}" for i in range(50)}, "test": {f"vitaldb:{i}" for i in range(50, 60)}}
    pick = lambda n: select_raw_cases(clin, set(range(1, 401)), assign(base), 20, n, 1.0, seed=1)
    dev, test = pick(40)
    pg = assign({"train": base["train"], "dev": {cp[c] for c in dev}, "test": base["test"] | {cp[c] for c in test}})
    old = build_split_doc(pg, {"dev": dev, "test": test}, {c: cp[c] for c in dev + test}, meta={})
    new = add_test_cases(old, clin, set(range(1, 401)), 90, 1.0, seed=1)
    assert set(new["raw_vitaldb_cases"]["test"]) == set(pick(90)[1]) and new["raw_vitaldb_cases"]["dev"] == sorted(dev)
    assert all(new["patients"][p] == g for p, g in old["patients"].items())
    assert new["counts"]["test"] == old["counts"]["test"] + 50 and new["counts"]["train"] == 50
    with pytest.raises(SplitError):
        add_test_cases(old, clin, set(range(1, 401)), 300, 1.0, seed=1)


def test_mimic_split():
    g = split_mimic([str(i) for i in range(700)], 600, 60, seed=0)
    assert len(g["train"]) == 600 and len(g["dev"]) == 60 and not (g["train"] & g["dev"])


# ---------------- targets ----------------
def test_targets_match_truth():
    r = synth_record(dur_s=120, sbp=130, dbp=80, seed=3)
    fs = r["fs"]
    starts = windows(len(r["art"]), fs, 10)
    rows = window_targets(r["art"], fs, starts, 10 * fs, CFG.targets)
    ok = [x for x in rows if x["reject"] is None]
    assert len(ok) >= 10
    assert abs(np.median([x["sbp"] for x in ok]) - 130) < 2
    assert abs(np.median([x["dbp"] for x in ok]) - 80) < 3   # synthetic beats overlap slightly (timing jitter)


def test_targets_track_trend():
    r = synth_record(dur_s=300, sbp=110, dbp=70, sbp_trend=4.0, seed=4)
    fs = r["fs"]
    rows = window_targets(r["art"], fs, windows(len(r["art"]), fs, 10), 10 * fs, CFG.targets)
    sb = np.array([x["sbp"] for x in rows])
    assert np.nanmax(sb) - np.nanmin(sb) > 15            # ~20 mmHg rise over 5 min


def test_targets_reject_flush_and_range():
    r = synth_record(dur_s=60, seed=5)
    fs = r["fs"]
    art = r["art"].copy()
    art[10 * fs:20 * fs] = 300.0 + np.random.default_rng(0).normal(0, .2, 10 * fs)   # flush/saturation
    art[30 * fs:40 * fs] = 15.0                                                      # zeroing
    rows = window_targets(art, fs, windows(len(art), fs, 10), 10 * fs, CFG.targets)
    assert rows[1]["reject"] in ("saturation", "flat_or_flush")
    assert rows[3]["reject"] is not None
    assert rows[0]["reject"] is None


# ---------------- ECG and alignment ----------------
def test_rpeaks_and_alignment():
    r = synth_record(dur_s=400, lag_s=0.21, seed=6)
    fs = r["fs"]
    rpk = r_peaks(r["ecg"], fs)
    assert abs(len(rpk) - len(r["beats"])) <= 3
    beats = detect_abp_beats(r["art"], fs)
    lags = ecg_to_art_lags(rpk, beats["upstroke"], fs)
    al = alignment_check(rpk, lags, fs, CFG.alignment)
    assert al["pass"], al
    assert 0.2 < al["median_lag_s"] < 0.33                # upstroke sits a little after the foot


def test_alignment_fails_for_implausible_lag():
    r = synth_record(dur_s=400, lag_s=0.65, seed=7)        # PPG-like delay on the arterial line
    fs = r["fs"]
    rpk = r_peaks(r["ecg"], fs)
    beats = detect_abp_beats(r["art"], fs)
    al = alignment_check(rpk, ecg_to_art_lags(rpk, beats["upstroke"], fs), fs, CFG.alignment)
    assert not al["pass"]
