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
from ratta.tta import Adapter, run_stream, schedule, ssa_loss  # noqa: E402
from test_opposite import script  # noqa: E402
from test_phase5 import M, net  # noqa: E402, F401

CFG = load_config(ROOT / "configs" / "fasttrack.yaml")


@pytest.mark.parametrize("method", ["ssa_b", "ssa_a"])
def test_probe_is_the_model_in_force(net, method):
    m, ssa = net
    x = torch.randn(500, 2, 1250) * 1.3 + .2
    s, probe = schedule(np.full(500, 2, np.int8), CFG.tta), torch.tensor([80, 81, 82])
    P, L, R = run_stream(m, ssa, x, s, method, 3e-3, 3, .95, probe=probe)
    np.testing.assert_allclose(P, run_stream(m, ssa, x, s, method, 3e-3, 3, .95)[0])
    t = s["updates"][0]["t"]
    with torch.no_grad():
        f = m(x[probe]).numpy().mean(0)
    np.testing.assert_allclose(R[: t], np.tile(f, (t, 1)), atol=1e-3)
    assert np.abs(R[t] - f).max() > 1e-4 and len(np.unique(R[:, 0].round(4))) == len(s["updates"]) + 1


def test_hospital_update_fixes_a_shared_shift_and_keeps_patients_apart(net):
    m, ssa = net
    d = ssa["eigvals"][0].sqrt() * ssa["eigvecs"][:, 0]
    torch.manual_seed(3)
    z = m.encoder(torch.randn(1500, 2, 1250)).detach()
    own = torch.linspace(-1, 1, 15).repeat_interleave(100)[:, None] * d              # what is particular to each of 15 patients
    zt = z + own + 2 * d                                                              # plus a shift that all share
    A = Adapter(m, ssa, "ssa_b", 1e-2, 0)
    before = float(ssa_loss(zt, A.S))
    A.update_cohort(None, zt, 300, 64, 0)
    with torch.no_grad():
        a = A.m.adapter(zt)
    assert float(ssa_loss(a, A.S)) < .3 * before
    p = lambda q: ((q @ ssa["eigvecs"][:, 0]).reshape(15, 100)).mean(1).detach().numpy()
    assert np.corrcoef(p(a), p(zt))[0, 1] > .95 and np.ptp(p(a)) > .4 * np.ptp(p(zt))  # patients stay in order and apart


def test_remedy_end_to_end(tmp_path):
    import yaml
    c = yaml.safe_load((ROOT / "configs" / "fasttrack.yaml").read_text())
    c["model"].update(M)
    c["remedy"]["hospital"]["ssa_b"]["steps"], c["remedy"]["hospital"]["ssa_a"]["steps"] = [2, 5], [2]
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(c))
    for d in ("splits", "models", "reports", "train", "streams"):
        (tmp_path / d).mkdir()
    surg, icu = [1, 2, 3, 4, 5, 6], [f"p{i:06d}" for i in range(6)]
    doc = {"patients": {**{f"vitaldb:{i}": "dev" for i in surg}, **{f"mimic:{i}": "dev" for i in icu}}, "raw_vitaldb_cases": {"dev": surg}, "sha1": "s" * 40,
           "case_patient": {str(i): f"vitaldb:{i}" for i in surg}}
    (tmp_path / "splits" / "split_x.json").write_text(json.dumps(doc)); (tmp_path / "splits" / "split_latest.txt").write_text("split_x.json")
    rng = np.random.default_rng(0)
    for i in surg:
        n = 60 if i == 6 else 400                                                     # case 6 is too short
        y = np.stack([100 + 5 * i + 6 * np.sin(np.arange(n) / 30), 70 + 3 * np.sin(np.arange(n) / 30)], 1).astype("f4"); y[:4] = np.nan
        np.savez(tmp_path / "streams" / f"{i}.npz", x=rng.normal(size=(n, 2, 1250)).astype(np.float16), y=y, level=np.full(n, 2, np.int8), minute=np.arange(n) // 6)
    n = 150
    np.savez(tmp_path / "train" / "mimic.npz", x=rng.normal(size=(6 * n, 2, 1250)).astype(np.float16), own=np.zeros((6 * n, 2)), segment=np.tile(np.arange(n), 6), t_s=np.tile(np.arange(n) * 10., 6),
             pulsedb=np.stack([100 + 5 * np.repeat(np.arange(6), n) + rng.normal(size=6 * n), 60 + rng.normal(size=6 * n)], 1).astype("f4"), subject=np.repeat(icu, n))
    torch.manual_seed(1)
    for src in ("mimic", "vitaldb"):
        for s in (0, 1):
            m = BPModel(M, (120., 70.), (15., 10.)).eval()
            torch.save({"state": m.state_dict(), "model_cfg": M, "ssa": source_statistics(m, [torch.randn(500, 2, 1250)]), "reference": np.array([120., 70.]), "source": src,
                        "y_mean": np.array([120., 70.]), "split": "s" * 40}, tmp_path / "models" / f"{src}_reg_seed{s}.pt")
    (tmp_path / "reports" / "settings.json").write_text(json.dumps({q: {"chosen": "reg", "usable": True} for q in ("mimic", "vitaldb")}))
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "20_remedy.py"), "--config", str(tmp_path / "c.yaml"), "--seeds", "0", "1"], capture_output=True, text=True,
                       env={**os.environ, "RATTA_WORK_DIR": str(tmp_path)})
    assert r.returncode == 0, r.stderr[-3000:]
    J = json.loads((tmp_path / "reports" / "remedy.json").read_text())
    assert J["s1a"]["patients"] == 5 and J["s1b"]["patients"] == 6 and J["same"]["patients"] == 5
    q = J["s1b"]["methods"]
    assert q["frozen"]["harmed"] == q["frozen"]["improved"] == 0 and abs(q["frozen"]["sbp"]["change"]) < 1e-9
    assert q["cuff_hold"]["sbp"]["mae"] < 2 < q["frozen"]["sbp"]["mae"] and q["cuff_hold"]["harmed"] == 0          # BP is flat here, so the reading wins
    assert abs(q["cuff_frozen"]["sbp"]["tracking"] - q["frozen"]["sbp"]["tracking"]) < 1e-4                          # the reading moves only the level
    assert abs(q["hospital_mean"]["sbp"]["tracking"] - q["frozen"]["sbp"]["tracking"]) < 1e-4
    assert J["s1a"]["chosen"]["hospital_b"] in ("hospital_b@2", "hospital_b@5") and "| Rule |" in r.stdout
    T = pd.read_csv(tmp_path / "reports" / "remedy_s1a.csv")
    assert set(T.seed) == {0, 1} and set(T.patient) == {1, 2, 3, 4, 5}
    k = J["s1b"]["rules"]["one reading (cuff_frozen against frozen)"]
    assert k["works"] and k["error_difference"] < 0


def test_the_reading_comes_before_the_first_update():
    S = script("20_remedy.py")
    D = {i: {"ok": np.ones(100, bool), "first": 64, "y": np.zeros((100, 2)), "x": None} for i in range(3)}
    D[3] = {"ok": np.r_[np.zeros(63, bool), np.ones(37, bool)], "first": 64, "y": np.zeros((100, 2))}                # one early window only: no reading possible
    U = S.usable_patients(D, 3)
    assert set(U) == {0, 1, 2} and U[0]["ref"].tolist() == [61, 62, 63] and U[0]["eval"][0] == 64
