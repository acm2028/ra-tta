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
from ratta.tta import Adapter, run_stream, schedule  # noqa: E402
from test_opposite import script  # noqa: E402
from test_phase5 import M  # noqa: E402

CFG = load_config(ROOT / "configs" / "fasttrack.yaml")
INC = {**M, "backbone": "inception", "inception_filters": 4, "inception_kernels": [9, 5, 3]}


@pytest.fixture(scope="module", params=["resnet", "inception"])
def net2(request):
    torch.manual_seed(0)
    m = BPModel(M if request.param == "resnet" else INC, (120., 70.), (15., 10.))
    m.train()
    for _ in range(20):
        m.encoder(torch.randn(64, 2, 1250))
    m.eval()
    return m, source_statistics(m, [torch.randn(1000, 2, 1250)])


def test_statistics_only_update(net2):
    m, ssa = net2
    x = torch.randn(64, 2, 1250) * 1.5 + .3
    before = {k: v.clone() for k, v in m.state_dict().items()}
    A = Adapter(m, ssa, "bn", 1.0, 1); A.update(x)
    B = Adapter(m, ssa, "bn", 1.0, 1)
    B.m.train()
    for q in B.m.modules():
        if isinstance(q, torch.nn.Dropout):
            q.eval()
    with torch.no_grad():
        want = (B.m.head(B.m.adapter(B.m.encoder(x))) * m.y_sd + m.y_mean).numpy()          # normalized with the batch's own statistics
    np.testing.assert_allclose(A.predict(x), want, atol=.05)
    first = A.predict(x); A.update(x * 3); A.update(x)
    np.testing.assert_allclose(A.predict(x), first, atol=1e-3)                                # nothing is carried over between updates
    Z = Adapter(m, ssa, "bn", 0.0, 1); Z.update(x)
    with torch.no_grad():
        np.testing.assert_allclose(Z.predict(x), m(x).numpy(), atol=1e-3)
    moved = {k for k, v in A.m.state_dict().items() if not torch.equal(v, before[k])}
    assert moved and all(k.startswith("encoder.") and k.split(".")[-1] in ("running_mean", "running_var") for k in moved)


@pytest.mark.parametrize("method", ["ssa_b", "ssa_a", "ssl", "bn"])
def test_every_method_runs_on_both_networks_and_reads_the_right_reading(net2, method):
    m, ssa = net2
    x = torch.randn(420, 2, 1250) * 1.3
    s = schedule(np.full(420, 2, np.int8), CFG.tta)
    K = len(s["updates"])
    refs = [torch.arange(u["t"] - 3, u["t"]) for u in s["updates"]]
    P, _, R = run_stream(m, ssa, x, s, method, .5 if method == "bn" else 3e-3, 2, .95, probe={"0": [refs[0]] * (K + 1), "1": [refs[0]] + refs})
    t = [u["t"] for u in s["updates"]]
    assert np.abs(P[t[0]:] - run_stream(m, ssa, x, {**s, "updates": []}, method, 1e-3, 1, .95)[0][t[0]:]).max() > 1e-3
    A = Adapter(m, ssa, method, .5 if method == "bn" else 3e-3, 2)                            # the first update alone
    b = torch.as_tensor(s["updates"][0]["buffer"])
    z = m.encoder(x).detach()
    A.update(x[b], z[b])
    if method != "ssl":
        np.testing.assert_allclose(R["1"][t[0]], A.predict(x[refs[0]], z[refs[0]]).mean(0), atol=1e-2)
    np.testing.assert_allclose(R["1"][t[0]], R["0"][t[0]]); assert not np.allclose(R["1"][t[1]], R["0"][t[1]])


def test_the_check_blocks_updates_that_move_away_from_the_reading():
    F = script("21_final_test.py")

    class Net(torch.nn.Module):                                      # reads a constant; the update adds 10 to both outputs
        def __init__(s):
            super().__init__(); s.y_mean, s.y_sd = torch.zeros(2), torch.ones(2)
            s.encoder, s.adapter, s.head = (lambda x: x[:, 0, :2]), (lambda z: z), (lambda z: z)
    n, up = 200, 10.
    x = torch.zeros(n, 2, 4); x[:, 0, 0], x[:, 0, 1] = 110., 70.
    sch = {"updates": [{"t": 60, "buffer": np.arange(60)}, {"t": 120, "buffer": np.arange(60)}]}

    def fake(model, ssa, x, sch, m, lr, steps, vf, mask=None, seed=0, z=None, probe=None):
        P = z.numpy().copy(); P[60:] += up
        R = {k: np.repeat(z.numpy()[:1], n, 0) + np.r_[np.zeros(60), np.full(n - 60, up)][:, None] for k in probe}
        return P, [], R
    F.run_stream = fake
    y = np.tile([118., 66.], (n, 1)); y[100:] = [100., 90.]           # first reading: SBP says yes, DBP says no; the second one turns both round
    D = F.with_readings({1: {"x": x, "y": y, "ok": np.ones(n, bool), "sch": sch}}, 3)
    o = F.one_patient(Net(), {"ssa": None}, D[1], {"ssa_b": CFG.final.updates.s1a.ssa_b}, CFG, 0, np.zeros(2))
    np.testing.assert_allclose(o["ssa_b+gate0/0"][[70, 150]], [[120, 70], [120, 70]])
    np.testing.assert_allclose(o["ssa_b+gate0/1"][[70, 150]], [[120, 70], [110, 80]])
    np.testing.assert_allclose(o["ssa_b+gate5/0"][70], [120, 70]); np.testing.assert_allclose(o["hold/1"][[70, 150]], [[118, 66], [100, 90]])
    np.testing.assert_allclose(o["recal/1"][150], [100, 90]); np.testing.assert_allclose(o["ssa_b"][30], [110, 70])


def test_final_test_end_to_end(tmp_path):
    import yaml
    c = yaml.safe_load((ROOT / "configs" / "fasttrack.yaml").read_text())
    c["model"].update(M); c["direction"].update(min_harmed=1); c["harm"].update(h_mmhg=.05)
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(c))
    for d in ("splits", "models", "train", "streams"):
        (tmp_path / d).mkdir()
    cases = {"dev": [1, 2, 3], "test": [11, 12, 13, 14]}
    icu = {f"p{i:06d}": ("dev" if i < 3 else "train") for i in range(8)}
    doc = {"patients": {**{f"vitaldb:{i}": g for g, v in cases.items() for i in v}, **{f"mimic:{i}": g for i, g in icu.items()}}, "raw_vitaldb_cases": cases, "sha1": "t" * 40,
           "meta": {"extends": "s" * 40}, "case_patient": {str(i): f"vitaldb:{i}" for v in cases.values() for i in v}}
    (tmp_path / "splits" / "split_x.json").write_text(json.dumps(doc)); (tmp_path / "splits" / "split_latest.txt").write_text("split_x.json")
    rng = np.random.default_rng(0)
    for i in cases["dev"] + cases["test"]:
        n = 60 if i == 14 else 360
        y = np.stack([80 + 4 * i + 8 * np.sin(np.arange(n) / 30), 70 + 3 * np.sin(np.arange(n) / 30)], 1).astype("f4")
        np.savez(tmp_path / "streams" / f"{i}.npz", x=rng.normal(size=(n, 2, 1250)).astype(np.float16), y=y, level=np.full(n, 2, np.int8), minute=np.arange(n) // 6)
    n = 130
    np.savez(tmp_path / "train" / "mimic.npz", x=rng.normal(size=(8 * n, 2, 1250)).astype(np.float16), own=np.zeros((8 * n, 2)), segment=np.tile(np.arange(n), 8), t_s=np.tile(np.arange(n) * 10., 8),
             pulsedb=np.stack([100 + 5 * np.repeat(np.arange(8), n) + rng.normal(size=8 * n), 60 + rng.normal(size=8 * n)], 1).astype("f4"), subject=np.repeat(list(icu), n))
    torch.manual_seed(1)
    for src, name in (("mimic", "reg_small"), ("vitaldb", "reg_mixup")):
        for s in (0, 1):
            m = BPModel(M, (120., 70.), (15., 10.)).eval()
            torch.save({"state": m.state_dict(), "model_cfg": M, "ssa": source_statistics(m, [torch.randn(300, 2, 1250)]), "reference": np.array([120., 70.]), "source": src,
                        "y_mean": np.array([120., 70.]), "split": "s" * 40}, tmp_path / "models" / f"{src}_{name}_seed{s}.pt")

    def go(group, cfg):
        return subprocess.run([sys.executable, str(ROOT / "scripts" / "21_final_test.py"), "--config", str(cfg), "--group", group, "--net", "resnet", "--seeds", "0", "1"], capture_output=True, text=True,
                              env={**os.environ, "RATTA_WORK_DIR": str(tmp_path)})
    r = go("dev", tmp_path / "c.yaml")
    assert r.returncode == 0, r.stderr[-3000:]
    J = json.loads((tmp_path / "reports" / "dev_resnet_s1a.json").read_text())
    assert J["patients"] == 3 and {"bn@0.1", "bn@1", "ssa_b+gate0/0", "hold/3", "recal_noisy/0"} <= set(J["methods"]) and len(J["per_seed_harmed"]["ssa_b"]) == 2
    c["final"]["updates"]["s1a"]["bn"]["lr"] = None
    (tmp_path / "open.yaml").write_text(yaml.safe_dump(c))
    r = go("final", tmp_path / "open.yaml")
    assert r.returncode != 0 and "not locked" in r.stderr                                    # the final test refuses to run with open rules
    for s in ("s1a", "s1b"):
        c["final"]["updates"][s]["bn"]["lr"] = .3
    (tmp_path / "locked.yaml").write_text(yaml.safe_dump(c))
    r = go("final", tmp_path / "locked.yaml")
    assert r.returncode == 0, r.stderr[-3000:]
    T = pd.read_parquet(tmp_path / "reports" / "final_resnet_s1a.parquet")
    assert set(T.patient) == {11, 12, 13} and "s1a resnet: 3 of 4 patients" in r.stdout       # case 14 is too short
    assert set(pd.read_parquet(tmp_path / "reports" / "final_resnet_s1b.parquet").patient) == {k for k, g in icu.items() if g == "train"}
    J = json.loads((tmp_path / "reports" / "final_resnet_s1a.json").read_text())
    q = T.groupby(["method", "patient"])[["sbp_mae", "dbp_mae"]].mean()
    bad = ((q.loc["ssa_b"] - q.loc["frozen"]) > .05).any(axis=1).sum()
    assert J["methods"]["ssa_b"]["harmed"] == bad and "bn" in J["methods"] and "# FINAL TEST" in r.stdout
    # test C: sessions, schedule for short recordings, one row per person
    for site in ("ear", "finger"):
        (tmp_path / "auricle" / site).mkdir(parents=True)
        for k, rec in enumerate(("NCC_1_1", "NCC_1_2", "NCC_2_1", "HFC_101_1", "HFC_102_1")):
            n = 50 if rec == "HFC_102_1" else 190                                             # too short for an update
            y = np.stack([100 + 6 * k + 8 * np.sin(np.arange(n) / 9), 70 + 3 * np.sin(np.arange(n) / 9)], 1).astype("f4"); y[:20] = np.nan
            np.savez(tmp_path / "auricle" / site / f"{rec}.npz", x=rng.normal(size=(n, 2, 1250)).astype(np.float16), y=y, level=np.full(n, 2, np.int8), minute=np.arange(n) // 6)
    more = lambda group, *sc: subprocess.run([sys.executable, str(ROOT / "scripts" / "21_final_test.py"), "--config", str(tmp_path / "locked.yaml"), "--group", group, "--net", "resnet", "--seeds", "0", "1",
                                              "--scenario", *sc], capture_output=True, text=True, env={**os.environ, "RATTA_WORK_DIR": str(tmp_path)})
    r = more("dev", "c_ear")
    assert r.returncode != 0 and "nothing is tuned" in r.stderr
    r = more("final", "c_ear", "c_ear_icu")
    assert r.returncode == 0, r.stderr[-3000:]
    S, T = (pd.read_parquet(tmp_path / "reports" / f"final_resnet_c_ear{e}.parquet") for e in ("_sessions", ""))
    assert set(S.patient) == {"NCC_1_1", "NCC_1_2", "NCC_2_1", "HFC_101_1"} and set(T.patient) == {"NCC_1", "NCC_2", "HFC_101"}
    q = S[(S.method == "ssa_a") & (S.seed == 1) & S.patient.str.startswith("NCC_1")].sbp_mae.mean()
    assert T[(T.method == "ssa_a") & (T.seed == 1) & (T.patient == "NCC_1")].sbp_mae.item() == pytest.approx(q)
    assert "3 of 4 patients scored" in r.stdout and "ssa_a **(primary)**" in r.stdout and "ssa_b **(primary)**" in r.stdout
    assert T.groupby(["patient", "seed", "method"]).size().max() == 1
    J2 = json.loads((tmp_path / "reports" / "final_resnet_s1a.json").read_text())
    assert J2 == J                                                                           # tests A and B are untouched by test C
