import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from ratta.config import load_config  # noqa: E402
from ratta.model import BPModel, source_statistics  # noqa: E402
from ratta.tta import segment_schedule  # noqa: E402
from test_phase5 import M  # noqa: E402

CFG = load_config(ROOT / "configs" / "fasttrack.yaml")


def script(name):
    from importlib import util
    s = util.spec_from_file_location("t" + name[:2], ROOT / "scripts" / name)
    m = util.module_from_spec(s); s.loader.exec_module(m)
    return m


def test_segment_schedule_is_causal():
    u = segment_schedule(300, 64, 30)
    assert [q["t"] for q in u] == list(range(64, 300, 30))
    assert all(len(q["buffer"]) == 64 and q["buffer"].max() == q["t"] - 1 for q in u)
    assert segment_schedule(64, 64, 30) == []


@pytest.mark.parametrize("up", [True, False])
def test_harm_is_found_at_the_right_end(up):
    P = script("14_unconditional_tta.py")
    rng = np.random.default_rng(0)
    b, D, F, A = np.linspace(90, 150, 60), {}, {}, {}
    for c, t in enumerate(b):                                       # the frozen model reads 110 or 130 for all, the update moves everybody by 10
        y = np.stack([t + rng.normal(size=100), 70 + rng.normal(size=100)], 1)
        f = 110 if up else 130
        D[c] = {"y": y, "ok": np.ones(100, bool), "minute": 2 * np.arange(100), "sch": {"updates": [1]}, "first": 0}
        F[c], A[c] = np.full((100, 2), [f, 70.]), np.full((100, 2), [f + (10 if up else -10), 70.])
    S = P.compare(D, A, F, np.array([120., 70.]))
    r = P.pull(D, F, A, S, "sbp", 120., CFG)
    assert r["supported"] and r["auroc"] > .95 and r["share_moved_toward_source_mean"] == 1 and (r["mean_shift"] > 0) == up
    q = [x["harmed"] for x in r["by_true_mean_quarter"]]
    assert sum(q) == r["harmed"] and (q[0] > q[3]) == up and sum(x["patients"] for x in r["by_true_mean_quarter"]) == 60
    assert (r["true_mean_harmed_median"] < r["true_mean_others_median"]) == up
    assert "auroc" not in P.pull(D, F, A, S, "dbp", 70., CFG)       # nobody harmed: no test, and no crash


def test_opposite_and_summary_end_to_end(tmp_path):
    import yaml
    c = yaml.safe_load((ROOT / "configs" / "fasttrack.yaml").read_text())
    c["model"].update(M); c["harm"].update(h_mmhg=.02, m_mmhg=.02); c["direction"].update(min_harmed=1)
    for g in c["tta"]["grid"].values():
        g.update(lr=[.001], steps=[1, 3], var_frac=[.95])
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(c))
    for d in ("splits", "models", "reports", "train"):
        (tmp_path / d).mkdir()
    pat = {f"mimic:p{i:06d}": ("dev" if i < 6 else "train") for i in range(8)}
    doc = {"patients": pat, "raw_vitaldb_cases": {"dev": []}, "sha1": "s" * 40, "case_patient": {}}
    (tmp_path / "splits" / "split_x.json").write_text(json.dumps(doc)); (tmp_path / "splits" / "split_latest.txt").write_text("split_x.json")
    rng, n = np.random.default_rng(0), 150
    sub = np.repeat([k.split(":")[1] for k in pat], n)
    seg = np.tile(np.arange(n) * 3, 8)
    o = rng.permutation(len(sub))                                   # stored order must not matter
    y = np.stack([100 + 6 * np.repeat(np.arange(8), n) + rng.normal(size=8 * n), 70 + rng.normal(size=8 * n)], 1).astype("f4")
    np.savez(tmp_path / "train" / "mimic.npz", x=rng.normal(size=(8 * n, 2, 1250)).astype(np.float16)[o], own=y[o], pulsedb=y[o], t_s=(seg * 10.)[o], segment=seg[o], subject=sub[o],
             group=np.array([pat[f"mimic:{s}"] for s in sub])[o])
    torch.manual_seed(1)
    m = BPModel(M, (120., 70.), (15., 10.)).eval()
    best = {q: {"best": {"setting": {"lr": .003, "steps": 2, "var_frac": .95}}} for q in ("ssa_b", "ssa_a", "ssl")}
    (tmp_path / "reports" / "settings.json").write_text(json.dumps({"vitaldb": {"chosen": "reg", "usable": True}, "mimic": {"chosen": "reg", "usable": False}}))
    env = {**os.environ, "RATTA_WORK_DIR": str(tmp_path)}
    for s in (0, 1):
        torch.save({"state": m.state_dict(), "model_cfg": M, "ssa": source_statistics(m, [torch.randn(500, 2, 1250)]), "reference": np.array([120., 70.]), "source": "vitaldb",
                    "y_mean": np.array([118., 71.]), "split": "s" * 40}, tmp_path / "models" / f"vitaldb_reg_seed{s}.pt")
        (tmp_path / "reports" / f"phase5_seed{s}.json").write_text(json.dumps({"mimic": {"methods": best}}))
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "17_opposite_direction.py"), "--config", str(tmp_path / "c.yaml"), "--seed", str(s)], capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stderr[-3000:]
    d = json.loads((tmp_path / "reports" / "opposite_seed0.json").read_text())
    b = d["methods"]["ssa_b"]
    assert d["frozen"]["subjects"] == 6 and b["best"]["updates"] == 6 * len(range(64, n, 30)) and b["s1a"]["setting"] == best["ssa_b"]["best"]["setting"]
    assert d["time"]["share_of_steps_forward_in_time"] == [1, 1, 1] and d["time"]["seconds_between_kept_segments"] == [30, 30, 30] and d["time"]["file_segments_per_kept_segment"] == [3, 3, 3]
    z = np.load(tmp_path / "tta" / "predictions_opposite_seed0.npz")
    S = pd.read_csv(tmp_path / "reports" / "tta_opposite_ssa_b_best_seed0.csv").set_index("caseid")
    w = z["subject"] == "p000002"
    want = np.abs(z["ssa_b_best"][w, 0] - z["y"][w, 0]).mean() - np.abs(z["frozen"][w, 0] - z["y"][w, 0]).mean()
    assert S.sbp_change["p000002"] == pytest.approx(want, abs=1e-3) and abs(z["y"][w, 0].mean() - 112) < 1
    np.testing.assert_allclose(z["ssa_b_best"][w][:64], z["frozen"][w][:64], atol=1e-3)      # nothing changes before the first update
    assert "GRID" in r.stdout and "PATIENTS" in r.stdout and (tmp_path / "reports" / "opposite_seed0.png").exists()
    for s in (0, 1):
        (tmp_path / "reports" / f"phase5_seed{s}.json").unlink()                              # only a stand-in above
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "18_seed_summary.py"), "--config", str(tmp_path / "c.yaml")], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    q = json.loads((tmp_path / "reports" / "seeds.json").read_text())
    q = q["S1b: surgery model on ICU patients"]["methods"]["ssa_b"]
    assert len(q["harmed_per_seed"]) == 2 and q["harmed_in_every_seed"] <= q["harmed_in_any_seed"] <= 6
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "19_who_is_harmed.py"), "--config", str(tmp_path / "c.yaml")], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    q = json.loads((tmp_path / "reports" / "who_is_harmed.json").read_text())
    assert {k.split("/")[2] for k in q} == {f"{m}_{t}" for m in ("ssa_b", "ssa_a", "ssl") for t in ("best", "s1a")} and q["opposite/1/ssa_b_best/sbp"]["patients"] == 6


def test_harm_at_both_ends_is_found_by_distance_not_by_direction():
    W = script("19_who_is_harmed.py")
    b = np.linspace(100, 140, 80)
    P = []
    for t in b:                                                     # a model that reads each patient half right; the update puts everybody at 120
        y = np.full((50, 2), [t, 70.])
        P.append((y, {"frozen": np.full((50, 2), [120 + .5 * (t - 120), 70.]), "ssa_b_best": np.full((50, 2), [120.2, 70.])}))
    r = W.analyse(P, "ssa_b_best", 0, 120., CFG)
    assert r["auroc"]["distance"][0] > .95 and .35 < r["auroc"]["direction"][0] < .65
    assert min(r["harmed_low_high"]) > 20 and r["harmed_otherwise"].startswith("0/") and r["sd_adapted"] < 1 < r["sd_frozen"]
