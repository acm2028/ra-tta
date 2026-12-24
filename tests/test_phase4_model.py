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
from ratta.metrics import subject_metrics, summarize  # noqa: E402
from ratta.model import BPModel, frozen_norm_stats, mask_patches, nig_loss, source_statistics  # noqa: E402

CFG = load_config(ROOT / "configs" / "fasttrack.yaml")


def test_adapter_is_identity_and_heads_are_separate():
    m = BPModel(CFG.model, (120., 70.), (15., 10.)).eval()
    x = torch.randn(4, 2, 1250)
    assert torch.equal(m.features(x), m.encoder(x)) and m(x).shape == (4, 2) and m.decoder(m.encoder(x)).shape == x.shape
    e = m.epistemic(x)
    assert (e > 0).all()
    torch.nn.init.normal_(m.adapter.w2.weight)
    assert not torch.allclose(m.features(x), m.encoder(x)) and torch.equal(m.epistemic(x), e)     # adaptation cannot change it


def test_nig_loss_prefers_the_right_mean():
    y, one = torch.zeros(5, 2), torch.ones(5, 2)
    assert nig_loss(y, 0 * y, one, 2 * one, one, .01) < nig_loss(y, y + 3, one, 2 * one, one, .01)


def test_mask_and_source_statistics():
    x = torch.ones(200, 2, 1250)
    xm, m = mask_patches(x, .3, 50)
    assert abs(m.float().mean() - .3) < .03 and (xm[m] == 0).all() and (xm[~m] == 1).all()
    model = BPModel(CFG.model).eval()
    b = [torch.randn(300, 2, 1250) for _ in range(2)]
    s = source_statistics(model, b)
    with torch.no_grad():
        z = torch.cat([model.features(i) for i in b])
    C = np.cov(z.numpy().T, bias=True)
    V, l = s["eigvecs"].numpy(), s["eigvals"].numpy()
    np.testing.assert_allclose(V @ np.diag(l) @ V.T, C, atol=1e-4 * np.abs(C).max() + 1e-6)
    assert np.all(np.diff(l) <= 1e-9)


def test_masked_pass_leaves_running_statistics_alone():
    m = BPModel(CFG.model).train()
    m.encoder(torch.randn(8, 2, 1250))
    a = {k: v.clone() for k, v in m.encoder.state_dict().items() if "running" in k}
    with frozen_norm_stats(m.encoder):
        m.encoder(torch.randn(8, 2, 1250) * 5)
    b = m.encoder.state_dict()
    assert a and all(torch.equal(v, b[k]) for k, v in a.items())
    m.encoder(torch.randn(8, 2, 1250) * 5)
    assert any(not torch.equal(v, m.encoder.state_dict()[k]) for k, v in a.items())


def test_vitaldb_loader(tmp_path):
    import importlib.util
    from synth import write_fake_subset
    spec = importlib.util.spec_from_file_location("t10", ROOT / "scripts" / "10_train_frozen.py")
    t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
    ids = [f"p{i:06d}_1" for i in (3, 5, 12, 700)]
    write_fake_subset(tmp_path / "VitalDB_Train_Subset.mat", ids, segs_per_subject=6)
    c = load_config(ROOT / "configs" / "fasttrack.yaml", {"paths": {"pulsedb_vitaldb_dir": str(tmp_path)},
                    "train": {"vitaldb_segments_per_subject": 4, "vitaldb_internal_val_patients": 1}})
    pt = {f"vitaldb:{i}": "train" for i in (3, 5, 12, 700)}
    (X, y, s), (Xv, yv, sv) = t.load_vitaldb(c, {"patients": pt})
    assert X.shape == (12, 2, 1250) and Xv.shape == (4, 2, 1250) and set(s) | set(sv) == set(pt) and not set(s) & set(sv)
    assert len(y) == 12 and X.dtype == np.float16
    with pytest.raises(RuntimeError):
        t.load_vitaldb(c, {"patients": {**pt, "vitaldb:12": "test"}})


def test_metrics_separate_offset_from_tracking():
    t = np.arange(600)
    y = np.stack([120 + 10 * np.sin(t / 40), 70 + 5 * np.sin(t / 40)], 1)
    r = subject_metrics(y, y + [8, 0], np.array([120., 70.]), t // 6)
    assert r["sbp_mae"] == pytest.approx(8) and r["sbp_offset"] == pytest.approx(8) and r["sbp_track_mae"] < 1e-9
    assert r["sbp_change_rho"] == pytest.approx(1)
    flat = subject_metrics(y, np.full_like(y, 120.), np.array([120., 70.]))
    assert flat["sbp_mae"] == pytest.approx(flat["sbp_ref_mae"]) and flat["sbp_track_mae"] == pytest.approx(flat["sbp_ref_track_mae"])
    s = summarize(pd.DataFrame([r, flat, r]))
    assert s["subjects"] == 3 and s["sbp"]["mae_ci"][0] <= s["sbp"]["mae"] <= s["sbp"]["mae_ci"][1]


def test_augment_mixes_labels_with_inputs():
    import importlib.util
    spec = importlib.util.spec_from_file_location("t10", ROOT / "scripts" / "10_train_frozen.py")
    t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)
    v = torch.arange(64.)
    x, y = v[:, None, None].expand(64, 2, 1250).clone(), torch.stack([v, 2 * v], 1)
    c = load_config(ROOT / "configs" / "fasttrack.yaml", {"train": {"mixup": .4}}).train
    xa, ya = t.augment(x, y, c)
    torch.testing.assert_close(xa[:, 0, 0], ya[:, 0]); torch.testing.assert_close(ya[:, 1], 2 * ya[:, 0])
    assert not torch.equal(xa, x)
    xa, ya = t.augment(x + 1, y, load_config(ROOT / "configs" / "fasttrack.yaml", {"train": {"ecg_drop": .5}}).train)
    assert torch.equal(ya, y) and torch.equal(xa[:, 1], x[:, 1] + 1) and 10 < (xa[:, 0, 0] == 0).sum() < 54
    xa, ya = t.augment(x, y, CFG.train)
    assert torch.equal(xa, x) and torch.equal(ya, y)                     # base setting changes nothing


def toy(n, rng):
    """Pulse width carries BP, so a working model must beat the median."""
    from test_phase2 import pulse_train
    s = rng.uniform(90, 160, n)
    x = np.zeros((n, 2, 1250), np.float32)
    for i in range(n):
        on = np.arange(rng.uniform(0, .8), 11, .8)
        x[i, 0] = pulse_train(on, 5000, rise=.01)[::4]
        x[i, 1] = pulse_train(on + .3, 5000, rise=.10 + (s[i] - 90) / 400)[::4]
    x = (x - x.mean(-1, keepdims=True)) / x.std(-1, keepdims=True)
    return x.astype(np.float16), np.stack([s, s * .5 + 10], 1).astype(np.float32)


def test_training_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    for d in ("splits", "train", "streams"):
        (tmp_path / d).mkdir()
    x, y = toy(1200, rng)
    subj = np.repeat([f"p{i:06d}" for i in range(30)], 40)
    grp = np.where(np.arange(1200) < 1000, "train", "dev")
    np.savez(tmp_path / "train" / "mimic.npz", x=x, pulsedb=y, own=y, subject=subj, group=grp)
    pt = {f"mimic:p{i:06d}": "train" if i < 25 else "dev" for i in range(30)} | {"vitaldb:9": "dev"}
    (tmp_path / "splits" / "split_x.json").write_text(json.dumps({"patients": pt, "raw_vitaldb_cases": {"dev": [9]}, "sha1": "x",
                                                                 "case_patient": {"9": "vitaldb:9"}, "meta": {}}))
    (tmp_path / "splits" / "split_latest.txt").write_text("split_x.json")
    xs, ys = toy(240, rng)
    lev = np.full(240, 2, np.int8); lev[:5] = 0; ys[5:9] = np.nan
    np.savez(tmp_path / "streams" / "9.npz", x=xs, y=ys, level=lev, minute=np.arange(240) // 6)
    import yaml
    c = yaml.safe_load((ROOT / "configs" / "fasttrack.yaml").read_text())
    c["model"].update(widths=[8, 16, 16, 32, 32], latent=16, adapter_hidden=4)
    c["train"].update(batch=64, lr=.004)
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(c))
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "10_train_frozen.py"), "--source", "mimic", "--epochs", "8", "--config",
                        str(tmp_path / "c.yaml")], capture_output=True, text=True, env={**os.environ, "RATTA_WORK_DIR": str(tmp_path)})
    assert r.returncode == 0, r.stderr[-3000:]
    d = json.loads((tmp_path / "reports" / "frozen_mimic_base_seed0.json").read_text())
    assert d["early_stopping_patients"]["subjects"] == 5 and d["early_stopping_patients"]["sbp"]["relative_mae"] < .6, r.stdout
    assert d["raw_vitaldb_development"]["windows"] == 231                     # abstained and unlabelled windows are not scored
    k = torch.load(tmp_path / "models" / "mimic_base_seed0.pt", weights_only=False)
    assert k["ssa"]["n"] == 1000 and not k["state"]["adapter.w2.weight"].any()
    c["settings"]["reg_mixup"] = {"train": {**c["settings"]["reg_mixup"]["train"], "ema": .9, "lr": .004}}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(c))
    env = {**os.environ, "RATTA_WORK_DIR": str(tmp_path)}
    cmd = lambda f, *a: subprocess.run([sys.executable, str(ROOT / "scripts" / f), "--config", str(tmp_path / "c.yaml"), *a],
                                       capture_output=True, text=True, env=env)
    r = cmd("10_train_frozen.py", "--source", "mimic", "--setting", "reg_mixup", "--epochs", "8")
    assert r.returncode == 0, r.stderr[-3000:]
    d2 = json.loads((tmp_path / "reports" / "frozen_mimic_reg_mixup_seed0.json").read_text())
    assert d2["early_stopping_patients"]["sbp"]["relative_mae"] < .9, r.stdout
    k = torch.load(tmp_path / "models" / "mimic_reg_mixup_seed0.pt", weights_only=False)
    m = BPModel(k["model_cfg"]).eval(); m.load_state_dict(k["state"])          # the saved weights are the scored ones
    p = m(torch.tensor(x[1000:].astype(np.float32))).detach().numpy()
    assert np.abs(p[:, 0] - y[1000:, 0]).mean() == pytest.approx(d2["early_stopping_patients"]["sbp"]["mae"], abs=.05)
    r = cmd("12_select_setting.py")
    assert r.returncode == 0, r.stderr[-3000:]
    o = json.loads((tmp_path / "reports" / "settings.json").read_text())["mimic"]
    tot = {s: j["early_stopping_patients"]["sbp"]["mae"] + j["early_stopping_patients"]["dbp"]["mae"] for s, j in (("base", d), ("reg_mixup", d2))}
    assert o["chosen"] == min(tot, key=tot.get) and o["missing"] == ["reg", "reg_small"]
    assert cmd("10_train_frozen.py", "--source", "mimic", "--setting", "nope").returncode != 0
    c["model"].update(inception_filters=8, inception_kernels=[19, 9, 5])
    c["settings"]["inception"]["train"].update(ema=.9, lr=.004)
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(c))
    r = cmd("10_train_frozen.py", "--source", "mimic", "--setting", "inception", "--epochs", "6")              # the second architecture learns the same task
    assert r.returncode == 0, r.stderr[-3000:]
    d3 = json.loads((tmp_path / "reports" / "frozen_mimic_inception_seed0.json").read_text())
    assert d3["early_stopping_patients"]["sbp"]["relative_mae"] < .9, r.stdout
    assert torch.load(tmp_path / "models" / "mimic_inception_seed0.pt", weights_only=False)["model_cfg"]["backbone"] == "inception"
