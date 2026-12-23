import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))

from test_phase2 import make_case, pulse_train  # noqa: E402
from test_remote_zip import split_zip  # noqa: E402,F401  (server pattern reused below)

from ratta.config import load_config  # noqa: E402
from ratta.data.split import SplitError, extend_with_mimic, load_split  # noqa: E402
from ratta.io.pulsedb_segments import even_order, read_subject, subject_id  # noqa: E402
from ratta.signal.filters import model_input, resample_500_to_125  # noqa: E402

CFG = load_config(ROOT / "configs" / "fasttrack.yaml")


def fake_subject(path, n, seed=0, bad=()):
    """PulseDB v2_0 layout: struct array -> group of 1 x n object references."""
    rng = np.random.default_rng(seed)
    ref = h5py.ref_dtype
    with h5py.File(path, "w") as f:
        g, R = f.create_group("Subj_Wins"), f.create_group("#refs#")
        cols = {k: [] for k in ("ECG_Raw", "PPG_Raw", "ABP_Raw", "SegSBP", "SegDBP", "T", "CaseID", "Age", "Gender", "IncludeFlag")}
        for i in range(n):
            on = np.arange(.2, 11, .8) + rng.uniform(0, .2)
            s, d = 110 + 20 * i / n, 60
            up = lambda r, a, b, o=0: pulse_train(on + o, 5000, rise=r, amp=a, base=b)[::4]
            abp = up(.12, s - d, d) if i not in bad else np.full(1250, 80.)
            put = lambda k, v: cols[k].append(R.create_dataset(f"{k}{i}", data=v).ref)
            put("ECG_Raw", (up(.01, 1, 0)[:, None] + rng.normal(0, .01, (1250, 1))).T); put("PPG_Raw", up(.15, .8, .1, .3)[None])
            put("ABP_Raw", abp[None]); put("SegSBP", [[s]]); put("SegDBP", [[float(d)]])
            put("T", (i * 10 + np.arange(1250) / 125)[None]); put("CaseID", np.array([[ord(c)] for c in "2188-01"], "u2"))
            put("Age", [[64.]]); put("Gender", np.array([[70]], "u2")); put("IncludeFlag", np.array([[1]], "u1"))
        for k, v in cols.items():
            g.create_dataset(k, data=np.array([v], dtype=ref))


def test_read_subject(tmp_path):
    fake_subject(tmp_path / "p000007.mat", 60, bad=(0, 1, 2, 30))
    r = read_subject(tmp_path / "p000007.mat", 40, CFG)
    assert r["x"].shape == (40, 2, 1250) and r["x"].dtype == np.float16
    assert not set(r["segment"]) & {0, 1, 2, 30} and np.all(np.diff(r["segment"]) > 0) and r["segment"][-1] == 59
    np.testing.assert_allclose(r["own"], r["pulsedb"], atol=2.5)
    np.testing.assert_allclose(r["t_s"], r["segment"] * 10.)
    assert r["gender"] == "F" and r["case"][0] == "2188-01" and subject_id("PulseDB_MIMIC/p000007.mat") == "p000007"
    assert read_subject(tmp_path / "p000007.mat", 57, CFG) is None        # only 56 valid


def test_even_order():
    assert list(even_order(3, 5)) == [0, 1, 2] and len(even_order(1000, 300)) == 300 and even_order(1000, 300)[-1] == 999


def test_model_input_ignores_units_and_flags_flat():
    ecg, ppg, _, _, _ = make_case(1)
    e, p = resample_500_to_125(ecg[:5000]), resample_500_to_125(ppg[:5000])
    a, ok = model_input(e, p, CFG)
    b, _ = model_input(e * 7 - 3, p * 60 + 40, CFG)
    assert ok and a.shape == (2, 1250)
    np.testing.assert_allclose(a, b, atol=1e-4)
    np.testing.assert_allclose(a.std(-1), 1, atol=.05)
    _, ok = model_input(np.stack([e, e, e * np.nan]), np.stack([p, p * 0 + 5, p]), CFG)
    assert list(ok) == [True, False, False]
    y = resample_500_to_125(np.full(5000, 50.))
    assert np.ptp(y) < 1e-6                                                # no edge dips on a signal with a mean


def test_split_extension_keeps_vitaldb_groups(tmp_path):
    doc = {"patients": {"vitaldb:1": "dev"}, "raw_vitaldb_cases": {"dev": [5]}, "case_patient": {"5": "vitaldb:1"},
           "meta": {"seed": 1}, "sha1": "abc"}
    d = extend_with_mimic(doc, [f"p{i:06d}" for i in range(10)], 8, 2, 0)
    assert d["patients"]["vitaldb:1"] == "dev" and d["counts"] == {"train": 8, "dev": 3, "test": 0} and d["meta"]["extends"] == "abc"
    with pytest.raises(SplitError):
        extend_with_mimic(d, ["p1"], 1, 0, 0)


def write_split(W, dev):
    pt = {str(i): f"vitaldb:{i}" for i in dev}
    (W / "splits").mkdir(parents=True, exist_ok=True)
    (W / "splits" / "split_x.json").write_text(json.dumps({"patients": {v: "dev" for v in pt.values()}, "meta": {}, "sha1": "x",
                                                           "raw_vitaldb_cases": {"dev": dev}, "case_patient": pt}))
    (W / "splits" / "split_latest.txt").write_text("split_x.json")


def test_mimic_build_end_to_end(tmp_path):
    import http.server, re, threading
    W = tmp_path / "w"; write_split(W, [1])
    for i in range(1, 9):
        fake_subject(tmp_path / f"p{i:06d}.mat", 6 if i == 3 else 30, seed=i, bad=range(25) if i == 4 else ())
    with zipfile.ZipFile(tmp_path / "a.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for i in range(1, 9):
            z.write(tmp_path / f"p{i:06d}.mat", f"PulseDB_MIMIC/p{i:06d}.mat")
    blob = (tmp_path / "a.zip").read_bytes(); cut = len(blob) // 3 + 1
    parts = [blob[k:k + cut] for k in range(0, len(blob), cut)]

    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a): pass
        def do_GET(self):
            p = parts[int(self.path[1:])]
            a, b = map(int, re.match(r"bytes=(\d+)-(\d+)", self.headers["Range"]).groups())
            d = p[a:b + 1]
            self.send_response(206); self.send_header("Content-Range", f"bytes {a}-{b}/{len(p)}")
            self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    import yaml
    c = yaml.safe_load((ROOT / "configs" / "fasttrack.yaml").read_text())
    c["split"].update(mimic_n_train=3, mimic_n_dev=1, mimic_extra_train=1, mimic_first_split=None, mimic_segments_per_subject=20)
    c["mimic"].update(bytes_per_segment=10_000, workers=2, n_candidates=22)
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(c))
    def build(W, **split):
        c["split"].update(split); (tmp_path / "c.yaml").write_text(yaml.safe_dump(c))
        return subprocess.run([sys.executable, str(ROOT / "scripts" / "08_build_mimic.py"), "--config", str(tmp_path / "c.yaml"), "--urls",
                               *[f"http://127.0.0.1:{srv.server_port}/{k}" for k in range(len(parts))]], capture_output=True, text=True,
                              env={**os.environ, "RATTA_WORK_DIR": str(W), "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"})
    F = tmp_path / "first"; write_split(F, [1])
    r = build(F, mimic_use_all=False)
    assert r.returncode == 0, r.stderr[-3000:]
    first = load_split(F)
    r = build(W, mimic_use_all=True, mimic_first_split=first["sha1"][:8])
    assert r.returncode == 0, r.stderr[-3000:]
    B = tmp_path / "bad"; write_split(B, [1])
    assert build(B, mimic_first_split="00000000").returncode != 0              # stops if the first groups would change
    srv.shutdown()
    assert first["patients"].items() <= load_split(W)["patients"].items()      # earlier patients keep their groups
    d, doc = np.load(W / "train" / "mimic.npz"), load_split(W)
    assert d["x"].shape == (120, 2, 1250) and not {"p000003", "p000004"} & set(d["subject"])
    assert (d["group"] == "train").sum() == 80 and doc["counts"] == {"train": 4, "dev": 3, "test": 0}
    for s, g in zip(d["subject"], d["group"]):
        assert doc["patients"][f"mimic:{s}"] == g


def test_streams_end_to_end(tmp_path):
    for s in ("raw_vitaldb", "targets", "reports"):
        (tmp_path / s).mkdir()
    write_split(tmp_path, [1])
    ecg, ppg, art, _, _ = make_case(6, seed=1)
    ppg[60 * 500:80 * 500] = np.nan
    np.savez(tmp_path / "raw_vitaldb" / "1.npz", ecg=ecg.astype("f4"), ppg=ppg.astype("f4") * 50 + 20, art=art.astype("f4"), t0_s=0.)
    n = 36
    pd.DataFrame({"start": np.arange(n) * 5000, "minute": np.arange(n) // 6, "sbp": 120., "dbp": 70.}).to_parquet(tmp_path / "targets" / "1.parquet")
    pd.DataFrame({"caseid": [1], "align_pass": [True]}).to_csv(tmp_path / "reports" / "targets_summary.csv", index=False)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "09_build_streams.py"), "--workers", "1"], capture_output=True, text=True,
                       env={**os.environ, "RATTA_WORK_DIR": str(tmp_path)})
    assert r.returncode == 0, r.stderr[-3000:]
    d = np.load(tmp_path / "streams" / "1.npz")
    assert d["x"].shape == (n, 2, 1250) and list(np.flatnonzero(d["level"] == 0)) == [6, 7] and (d["level"] == 2).sum() > 30
    assert not d["x"][6].any() and abs(d["x"][0].std() - 1) < .05
