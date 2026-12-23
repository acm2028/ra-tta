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
from ratta.tta import Adapter, run_stream, schedule, ssa_loss, subspace  # noqa: E402

M = {"widths": [8, 16, 16, 32, 32], "kernel": 7, "latent": 16, "adapter_hidden": 8, "dropout": .3}
CFG = load_config(ROOT / "configs" / "fasttrack.yaml")


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    m = BPModel(M, (120., 70.), (15., 10.))
    m.train()
    for _ in range(20):
        m.encoder(torch.randn(64, 2, 1250))
    m.eval()
    return m, source_statistics(m, [torch.randn(2000, 2, 1250)])


def test_ssa_loss_is_the_symmetric_kl(net):
    m, ssa = net
    S = subspace(ssa, m.head, .95)
    f = torch.randn(500, 16) @ torch.randn(16, 16) + 1
    p = ((f - S["mean"]) @ S["V"]).detach()
    N = torch.distributions.Normal
    a, b = N(p.mean(0), p.var(0).sqrt()), N(torch.zeros(S["k"]), S["lam"].sqrt())
    kl = torch.distributions.kl_divergence
    assert ssa_loss(f, S).item() == pytest.approx(((kl(a, b) + kl(b, a)) * S["w"]).sum().item(), rel=1e-3)
    assert (S["w"] >= 1).all() and 1 <= S["k"] <= subspace(ssa, m.head, .99)["k"] <= 16


def test_schedule_keeps_buffers_apart_and_causal():
    lev = np.full(1200, 2, np.int8)
    lev[::7] = 1
    lev[600:640] = 0
    s = schedule(lev, CFG.tta)
    assert len(s["calibration"]) == 90 and 0 <= s["start"] - s["calibration"][-1] - 1 < 6 and s["start"] % 6 == 0 and len(s["updates"]) > 5
    assert not (s["role"][: s["start"]]).any() and (lev[s["role"] > 0] == 2).all()
    for u in s["updates"]:
        b = u["buffer"]
        assert len(b) == 64 and b.max() < u["t"] and (s["role"][b] == 1).all() and (((b - s["start"]) // 6) % 2 == 0).all()
    assert schedule(lev[:80], CFG.tta)["updates"] == []


@pytest.mark.parametrize("method", ["ssa_b", "ssa_a", "ssl"])
def test_only_allowed_parameters_move_and_future_is_not_used(net, method):
    m, ssa = net
    before = {k: v.clone() for k, v in m.state_dict().items()}
    x = torch.randn(800, 2, 1250) * 1.4 + .2
    s = schedule(np.full(800, 2, np.int8), CFG.tta)
    P, L = run_stream(m, ssa, x, s, method, 3e-3, 5, .95, horizon=180)
    assert all(torch.equal(v, before[k]) for k, v in m.state_dict().items())            # the shared model is untouched
    t = [u["t"] for u in s["updates"]]
    with torch.no_grad():
        F = m(x).numpy()
    np.testing.assert_allclose(P[: t[0]], F[: t[0]], atol=1e-3)
    assert np.abs(P[t[0]:] - F[t[0]:]).max() > 1e-3
    np.testing.assert_allclose(L[1]["current"][: 5], L[0]["candidate"][t[1] - t[0]: t[1] - t[0] + 5], atol=1e-3)
    y = x.clone(); y[t[1]:] = torch.randn_like(y[t[1]:])                                # another future
    np.testing.assert_allclose(run_stream(m, ssa, y, s, method, 3e-3, 5, .95)[0][: t[1]], P[: t[1]], atol=1e-3)
    A = Adapter(m, ssa, method, 3e-3, 5); A.update(x[:64], m.encoder(x[:64]).detach())
    moved = {k for k, v in A.m.state_dict().items() if not torch.equal(v, before[k])}
    ok = (lambda k: k.startswith("adapter.")) if method != "ssa_a" else (lambda k: k.startswith("encoder.") and k.split(".")[-1] in
          ("weight", "bias", "running_mean", "running_var", "num_batches_tracked") and before[k].ndim <= 1)
    assert moved and all(ok(k) for k in moved), moved


def test_adaptation_undoes_a_feature_shift(net):
    m, ssa = net
    z = m.encoder(torch.randn(256, 2, 1250)).detach()
    A = Adapter(m, ssa, "ssa_b", 1e-2, 300)
    zs = z + 2 * ssa["eigvals"][0].sqrt() * ssa["eigvecs"][:, 0]
    first, last = A.update(None, zs)
    assert last < .2 * first
    g = lambda q: A.m.head(q)
    assert (g(A.m.adapter(zs)) - g(z)).abs().mean() < .6 * (g(zs) - g(z)).abs().mean()


def test_phase5_end_to_end(tmp_path):
    import yaml
    c = yaml.safe_load((ROOT / "configs" / "fasttrack.yaml").read_text())
    c["model"].update(M)
    for g in c["tta"]["grid"].values():
        g.update(lr=[.001], steps=[1, 3], var_frac=[.95])
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(c))
    for d in ("splits", "streams", "models", "reports"):
        (tmp_path / d).mkdir()
    ids = [1, 2, 3]
    doc = {"patients": {f"vitaldb:{i}": "dev" for i in ids}, "raw_vitaldb_cases": {"dev": ids}, "sha1": "s" * 40,
           "case_patient": {str(i): f"vitaldb:{i}" for i in ids}}
    (tmp_path / "splits" / "split_x.json").write_text(json.dumps(doc)); (tmp_path / "splits" / "split_latest.txt").write_text("split_x.json")
    rng = np.random.default_rng(0)
    for i in ids:
        n = 80 if i == 3 else 500                                                       # case 3 is too short to adapt
        y = np.stack([120 + 10 * np.sin(np.arange(n) / 30), 70 + 5 * np.sin(np.arange(n) / 30)], 1).astype("f4"); y[:4] = np.nan
        np.savez(tmp_path / "streams" / f"{i}.npz", x=rng.normal(size=(n, 2, 1250)).astype(np.float16), y=y, level=np.full(n, 2, np.int8), minute=np.arange(n) // 6)
    torch.manual_seed(1)
    m = BPModel(M, (120., 70.), (15., 10.)).eval()
    torch.save({"state": m.state_dict(), "model_cfg": M, "ssa": source_statistics(m, [torch.randn(500, 2, 1250)]), "reference": np.array([120., 70.]),
                "split": "s" * 40}, tmp_path / "models" / "vitaldb_reg_seed0.pt")
    (tmp_path / "reports" / "settings.json").write_text(json.dumps({"vitaldb": {"chosen": "reg", "usable": True}}))
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "14_unconditional_tta.py"), "--config", str(tmp_path / "c.yaml")],
                       capture_output=True, text=True, env={**os.environ, "RATTA_WORK_DIR": str(tmp_path)})
    assert r.returncode == 0, r.stderr[-3000:]
    d = json.loads((tmp_path / "reports" / "phase5_seed0.json").read_text())["vitaldb"]
    S = pd.read_csv(tmp_path / "reports" / "tta_vitaldb_ssa_b_best_seed0.csv").set_index("caseid")
    assert S.updates[3] == 0 and S.sbp_change[3] == 0 and S.updates[1] > 0
    p = np.load(tmp_path / "tta" / "predictions_vitaldb_seed0_1.npz"); y = np.load(tmp_path / "streams" / "1.npz")["y"]
    want = np.nanmean(np.abs(p["ssa_b_best"][:, 0] - y[:, 0])) - np.nanmean(np.abs(p["frozen"][:, 0] - y[:, 0]))
    assert S.sbp_change[1] == pytest.approx(want, abs=1e-3)
    b = d["methods"]["ssa_b"]["best"]
    assert b["either"]["harmed_n"] == int((S[["sbp_change", "dbp_change"]] > 2).any(axis=1).sum()) and b["patients"] == 3
    assert (tmp_path / "reports" / "phase5.png").exists() and "Checkpoint 5" in r.stdout
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "18_seed_summary.py"), "--config", str(tmp_path / "c.yaml")],
                       capture_output=True, text=True, env={**os.environ, "RATTA_WORK_DIR": str(tmp_path)})
    assert r.returncode == 0, r.stderr[-3000:]
    assert "Same source" in r.stdout and "no results here" in r.stdout
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "19_who_is_harmed.py"), "--config", str(tmp_path / "c.yaml")],
                       capture_output=True, text=True, env={**os.environ, "RATTA_WORK_DIR": str(tmp_path)})
    assert r.returncode == 0, r.stderr[-3000:]
    q = json.loads((tmp_path / "reports" / "who_is_harmed.json").read_text())["vitaldb/0/ssa_b_best/sbp"]
    assert q["patients"] == 3 and q["harmed"] == int((S.sbp_change > 2).sum())
