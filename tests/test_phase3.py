import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ratta.config import load_config  # noqa: E402
from ratta.witness import bootstrap_median, combine, concordance, prepare, weights  # noqa: E402

W = load_config(ROOT / "configs" / "fasttrack.yaml").witness


def minutes(seed, pat_gain=-0.6, hr_gain=0.0, n=170, noise=2.0):
    """SBP random walk; PAT moves by pat_gain ms per mmHg plus noise."""
    rng = np.random.default_rng(seed)
    s = 120 + np.cumsum(rng.normal(0, 3, n)) * 0.7
    M = pd.DataFrame({"caseid": seed, "minute": np.arange(n), "sbp": s, "dbp": s - 50})
    for k, off in (("foot", .655), ("upstroke", .715)):
        M[f"pat_{k}"] = off + (pat_gain * (s - 120) + rng.normal(0, noise, n)) / 1e3
        M[f"art_{k}"] = .2 + (pat_gain * (s - 120) + rng.normal(0, .5, n)) / 1e3
        M[f"n_{k}"] = 60
    M["rt"], M["pw50"] = .2 + rng.normal(0, .005, n), .3 + rng.normal(0, .01, n)
    M["hr"] = 70 + hr_gain * (s - 120) + rng.normal(0, 1.5, n)
    M["timing_flag"] = False
    return M


def run(tmp_path, frames):
    for d in ("minutes", "splits", "reports"):
        (tmp_path / d).mkdir()
    ids = [int(f.caseid.iloc[0]) for f in frames]
    for i, f in zip(ids, frames):
        f.to_parquet(tmp_path / "minutes" / f"{i}.parquet")
    pt = {str(i): f"vitaldb:{i}" for i in ids}
    (tmp_path / "splits" / "split_x.json").write_text(json.dumps(
        {"patients": {v: "dev" for v in pt.values()}, "raw_vitaldb_cases": {"dev": ids}, "case_patient": pt}))
    (tmp_path / "splits" / "split_latest.txt").write_text("split_x.json")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "07_checkpoint3.py")], capture_output=True, text=True,
                       env={**os.environ, "RATTA_WORK_DIR": str(tmp_path)})
    assert r.returncode == 0, r.stderr[-3000:]
    d = json.loads((tmp_path / "reports" / "checkpoint3.json").read_text())
    return d, {v["variant"]: v for v in d["variants"]}


def test_passes_when_pat_tracks_sbp(tmp_path):
    d, v = run(tmp_path, [minutes(i, hr_gain=.8) for i in range(1, 37)])
    assert d["checkpoint3"] == "PASS" and v["1 PAT only"]["pass"] and v["1 PAT only"]["median_rho"] > .3
    assert d["beta_all_development"]["pat"] < 0 < d["beta_all_development"]["hr"]
    assert v["3 combined"]["median_rho"] > v["1 PAT only"]["median_rho"]      # second informative feature helps
    assert "rt" not in d["beta_all_development"]                              # pure noise is dropped


def test_fails_when_unrelated_or_often_reversed(tmp_path):
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    d, v = run(tmp_path / "a", [minutes(i, pat_gain=0) for i in range(1, 37)])
    assert d["checkpoint3"].startswith("FAIL") and abs(v["1 PAT only"]["median_rho"]) < .1
    assert v["2 PPG morphology"]["patients"] == 0                             # nothing kept, so no witness is formed
    d, v = run(tmp_path / "b", [minutes(i, pat_gain=.6 if i % 3 == 0 else -.6) for i in range(1, 37)])
    c = v["1 PAT only"]["conditions"]
    assert not c["d_reversed"] and not v["1 PAT only"]["pass"]


def test_fails_with_too_few_patients(tmp_path):
    d, v = run(tmp_path, [minutes(i) for i in range(1, 21)])
    assert not v["1 PAT only"]["conditions"]["a_patients"] and d["checkpoint3"].startswith("FAIL")


def test_concordance_rules():
    M = minutes(1)
    assert concordance(M.minute, -M.pat_foot, M.sbp, W)[0] > .3
    assert np.isnan(concordance(M.minute[:20], M.pat_foot[:20], M.sbp[:20], W)[0])     # too few pairs
    assert np.isnan(concordance(M.minute, M.pat_foot, M.sbp * 0 + 120, W)[0])          # flat SBP is missing, not zero
    assert concordance(M.minute * 2, M.pat_foot, M.sbp, W)[1] == 0                     # gaps are not minute pairs


def test_calibration_flags_and_weights():
    M = minutes(2)
    M.loc[30, "timing_flag"] = True
    P = prepare(M, W)
    assert P.calibration.sum() == 15 and P.online.sum() == len(M) - 15 and np.isnan(P.pat[30])
    assert prepare(M.head(8), W) is None
    R = pd.DataFrame({"a": [.3] * 35, "b": [.3] * 15 + [-.3] * 20, "c": [.05] * 35, "d": [.3] * 20 + [np.nan] * 15})
    assert set(weights(R, W)) == {"a"}
    Z = pd.DataFrame({"a": [1., np.nan, 1.], "b": [1., 1., np.nan]})
    w = combine(Z, {"a": .4, "b": -.1})
    assert w[0] == pytest.approx(.6) and np.isnan(w[1]) and w[2] == pytest.approx(1)
    lo, hi = bootstrap_median(np.linspace(.2, .4, 40), 2000, 0)
    assert .2 < lo < .3 < hi < .4
