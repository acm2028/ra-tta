import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from ratta.verify import auroc, compare_auroc, paired_changes, witness_scores  # noqa: E402


def test_auroc_matches_sklearn():
    rng = np.random.default_rng(0)
    y, s = rng.random(300) < .2, np.round(rng.normal(size=300), 1)
    assert auroc(s, y) == pytest.approx(roc_auc_score(y, s))


def test_witness_scores_point_the_right_way():
    rng = np.random.default_rng(1)
    m = np.arange(1, 61, 2)
    w = np.cumsum(rng.normal(size=30))
    follows, other = 120 + 5 * w + rng.normal(size=30), 120 + rng.normal(size=30) * 5
    s = witness_scores(m, other, follows, w, .2, "pat")                 # the candidate stops following the witness
    assert s["pat_rank"] > .4 and s["pat_direction"] > .2 and s["pat_rank_absolute"] > -.5
    g = witness_scores(m, follows, other, w, .2, "pat")
    assert g["pat_rank"] == pytest.approx(-s["pat_rank"]) and g["amplitude"] == pytest.approx(s["amplitude"])
    assert witness_scores(m, follows + 30, follows, w, .2, "pat")["pat_rank"] == pytest.approx(0)      # a level shift is invisible to it
    assert len(paired_changes([1, 3, 7, 9], [0, 1, 2, 4])[0]) == 2     # a skipped minute gives no change


def test_bootstrap_resamples_patients():
    rng = np.random.default_rng(2)
    U = pd.DataFrame({"caseid": np.repeat(np.arange(20), 10)})
    U["bad"] = rng.random(200) < .3
    U["good_score"], U["noise"] = U.bad + rng.normal(size=200) * .5, rng.normal(size=200)
    T = compare_auroc(U, ("good_score", "noise"), "bad", "good_score", 0, 300).set_index("score")
    assert T.auroc["good_score"] > .8 and T.ci["noise"][0] < .5 < T.ci["noise"][1] and T.difference_ci["noise"][0] > 0
    assert T.primary_minus_this["good_score"] == 0


def test_phase6_end_to_end(tmp_path):
    import yaml
    from test_phase5 import M
    from ratta.model import BPModel, source_statistics
    c = yaml.safe_load((ROOT / "configs" / "fasttrack.yaml").read_text())
    c["model"].update(M); c["verification"].update(min_events=3, dropout_passes=3); c["harm"].update(m_mmhg=.02, h_mmhg=.02)
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(c))
    for d in ("splits", "streams", "models", "reports", "minutes"):
        (tmp_path / d).mkdir()
    ids = list(range(1, 9))
    doc = {"patients": {f"vitaldb:{i}": "dev" for i in ids}, "raw_vitaldb_cases": {"dev": ids}, "sha1": "s" * 40,
           "case_patient": {str(i): f"vitaldb:{i}" for i in ids}}
    (tmp_path / "splits" / "split_x.json").write_text(json.dumps(doc)); (tmp_path / "splits" / "split_latest.txt").write_text("split_x.json")
    rng = np.random.default_rng(0)
    for i in ids:
        n = 660
        y = np.stack([110 + 4 * i + 10 * np.sin(np.arange(n) / 30), 70 + 5 * np.sin(np.arange(n) / 30)], 1).astype("f4")
        np.savez(tmp_path / "streams" / f"{i}.npz", x=(rng.normal(size=(n, 2, 1250)) * (1 + .1 * i)).astype(np.float16), y=y, level=np.full(n, 2, np.int8), minute=np.arange(n) // 6)
        k = n // 6
        s = y[::6, 0]
        pd.DataFrame({"caseid": i, "minute": np.arange(k), "pat_foot": .65 - .001 * (s - 110) + rng.normal(0, .002, k), "pat_upstroke": .7, "art_foot": .2, "art_upstroke": .2,
                      "n_foot": 60, "n_upstroke": 60, "hr": 70 + rng.normal(0, 1, k), "rt": .2, "pw50": .3, "timing_flag": False, "sbp": s, "dbp": y[::6, 1]}).to_parquet(
            tmp_path / "minutes" / f"{i}.parquet", index=False)
    torch.manual_seed(1)
    m = BPModel(M, (120., 70.), (15., 10.)).eval()
    torch.save({"state": m.state_dict(), "model_cfg": M, "ssa": source_statistics(m, [torch.randn(500, 2, 1250)]), "reference": np.array([120., 70.]),
                "split": "s" * 40, "y_mean": np.array([120., 70.])}, tmp_path / "models" / "mimic_reg_seed0.pt")
    best = lambda **k: {"best": {"setting": {"lr": .003, "steps": 5, "var_frac": .95, **k}}}
    (tmp_path / "reports" / "phase5_seed0.json").write_text(json.dumps({"mimic": {"model": "mimic_reg_seed0", "methods": {q: best() for q in ("ssa_b", "ssa_a", "ssl")}}}))
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "15_verify_updates.py"), "--config", str(tmp_path / "c.yaml")],
                       capture_output=True, text=True, env={**os.environ, "RATTA_WORK_DIR": str(tmp_path)})
    assert r.returncode == 0, r.stderr[-3000:]
    U = pd.read_csv(tmp_path / "reports" / "verify_mimic_ssa_a_seed0.csv")
    assert set(U.pair) == {"step", "total"} and U.pat_rank.notna().mean() > .5 and U.dropout_variance.notna().all()
    first = U.sort_values("t").groupby(["caseid", "pair"]).first().reset_index()
    a, b = (first[first.pair == p].set_index("caseid").sbp_raw for p in ("step", "total"))
    np.testing.assert_allclose(a, b, atol=1e-4)                          # the first candidate replaces the frozen model
    d = json.loads((tmp_path / "reports" / "phase6_seed0.json").read_text())["mimic"]
    assert any("table" in q for o in d.values() for q in o["auroc"].values()), r.stdout[-3000:]
    assert (tmp_path / "reports" / "phase6.png").exists() and "8 with a calibrated PAT witness" in r.stdout
    S = pd.read_csv(tmp_path / "reports" / "verify_mimic_ssa_b_seed0_patients.csv").set_index("caseid")
    y = np.load(tmp_path / "streams" / "3.npz")["y"]
    assert abs(S.true_mean[3] - y[90:, 0].mean()) < .01


def test_cross_source_diagnostic(tmp_path):
    from test_phase5 import M
    from ratta.model import BPModel, source_statistics
    import yaml
    c = yaml.safe_load((ROOT / "configs" / "fasttrack.yaml").read_text()); c["model"].update(M); c["train"]["vitaldb_internal_val_patients"] = 5
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(c))
    for d in ("splits", "streams", "models", "reports", "train"):
        (tmp_path / d).mkdir()
    rng = np.random.default_rng(0)
    subj = np.repeat([f"vitaldb:{i}" for i in range(10, 22)], 40)
    x, y = rng.normal(size=(480, 2, 1250)).astype(np.float16), rng.normal([120, 70], 10, (480, 2)).astype("f4")
    np.savez(tmp_path / "train" / "vitaldb.npz", x=x, y=y, subject=subj)
    np.savez(tmp_path / "streams" / "1.npz", x=x[:100], y=y[:100], level=np.full(100, 2, np.int8), minute=np.arange(100) // 6)
    doc = {"patients": {**{q: "train" for q in subj}, "vitaldb:1": "dev"}, "raw_vitaldb_cases": {"dev": [1]}, "sha1": "s" * 40, "case_patient": {"1": "vitaldb:1"}}
    (tmp_path / "splits" / "split_x.json").write_text(json.dumps(doc)); (tmp_path / "splits" / "split_latest.txt").write_text("split_x.json")
    m = BPModel(M, (120., 70.), (15., 10.)).eval()
    for n in ("mimic_reg_small", "mimic_base", "vitaldb_reg", "vitaldb_base"):
        torch.save({"state": m.state_dict(), "model_cfg": M, "ssa": {}, "reference": np.array([120., 70.]), "split": "s" * 40}, tmp_path / "models" / f"{n}_seed0.pt")
    (tmp_path / "reports" / "settings.json").write_text(json.dumps({"mimic": {"chosen": "reg_small"}, "vitaldb": {"chosen": "reg"}}))
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "16_cross_source.py"), "--config", str(tmp_path / "c.yaml")],
                       capture_output=True, text=True, env={**os.environ, "RATTA_WORK_DIR": str(tmp_path)})
    assert r.returncode == 0, r.stderr[-3000:]
    d = {q["model"]: q for q in json.loads((tmp_path / "reports" / "cross_source_seed0.json").read_text())}
    assert set(d) == {"mimic_base_seed0", "mimic_reg_small_seed0", "vitaldb_reg_seed0"} and abs(d["mimic_base_seed0"]["pulsedb_vitaldb_sbp"]["reference"] - 8) < 1.5
