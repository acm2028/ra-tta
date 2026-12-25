import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from ratta.config import load_config  # noqa: E402
from ratta.io.aurora import Waveforms, read_measurements, window_starts  # noqa: E402
from ratta.model import BPModel, source_statistics  # noqa: E402
from ratta.tta import recording_schedule  # noqa: E402
from synth import synth_record  # noqa: E402
from test_opposite import script  # noqa: E402
from test_phase5 import M  # noqa: E402

CFG = load_config(ROOT / "configs" / "fasttrack.yaml")


def test_schedule_waits_for_the_end_of_a_recording():
    rec = np.repeat(np.arange(20), 2); clean = np.ones(40, bool); clean[[0, 9]] = False
    u = recording_schedule(clean, rec, 8, 4)
    assert [q["t"] for q in u] == [10, 14, 18, 22, 26, 30, 34, 38]          # 8 clean windows after window 8, so from recording 5 on
    for q in u:
        assert len(q["buffer"]) == 8 and clean[q["buffer"]].all() and q["buffer"].max() < q["t"] and rec[q["t"]] > rec[q["t"] - 1]
    assert recording_schedule(clean, rec, 39, 4) == [] and recording_schedule(np.ones(8, bool), np.repeat(np.arange(4), 2), 8, 4) == []


def test_window_places():
    assert window_starts(4999, 5000, 2, 2500).tolist() == [] and window_starts(6000, 5000, 2, 2500).tolist() == [500]
    assert window_starts(7500, 5000, 2, 2500).tolist() == [0, 2500] and window_starts(30000, 5000, 2, 2500).tolist() == [0, 25000]


def test_recordings_are_averaged_and_the_last_reading_before_an_update_is_used():
    S = script("23_wearable_test.py")
    rec = np.repeat(np.arange(24), 2); ok = np.ones(48, bool); ok[[15, 40, 41]] = False
    y = np.stack([100. + np.arange(24), 60. + np.arange(24)], 1); y[6] = np.nan
    d = {"x": torch.zeros(48, 2, 4), "rec": rec, "clean": np.ones(48, bool), "ok": ok, "y": y}
    P = np.stack([np.arange(48.), 2 * np.arange(48.)], 1)
    R = S.by_recording(P, d)
    assert R[3].tolist() == [6.5, 13.] and R[7].tolist() == [14., 28.] and np.isnan(R[20]).all()
    q = S.prepare({"p": d}, 14, CFG.aurora)["p"]
    assert q["sch"]["updates"][0]["t"] == 14 and q["refs"][0].tolist() == [10, 11]                      # recording 6 has no reading, so 5 is the last one
    assert q["eval"].tolist() == [r for r in range(7, 24) if r != 20] and q["Y"][10].tolist() == [105., 65.]
    assert q["refs"][1].tolist() == [20, 21] and q["ends"][-1] == 48
    assert S.prepare({"p": d}, 40, CFG.aurora) == {}                                                       # fewer than ten scored recordings


def test_cut_down():
    S = script("23_wearable_test.py")
    n = 300
    d = {"x": torch.arange(n).float()[:, None, None].expand(n, 2, 4), "y": np.stack([np.arange(n), np.arange(n)], 1).astype(float), "ok": np.ones(n, bool), "clean": np.ones(n, bool)}
    d["ok"][:2] = False; d["ok"][298] = False
    q = S.cut_down(d, CFG.aurora)
    assert len(q["rec"]) == 98 and q["rec"].max() == 48 and q["x"][[0, 1, 96, 97], 0, 0].tolist() == [0, 1, 298, 299]
    assert np.isnan(q["y"][0]).all() and q["y"][48].tolist() == [299, 299] and np.allclose(q["y"][1], q["x"][2:4, 0, 0].mean())


def table(root, people, rng, short=()):
    """Aurora-BP as documented: one table, one TSV per measurement in a zip archive."""
    rows, z = [], zipfile.ZipFile(root / "measurements_oscillometric.zip", "w", zipfile.ZIP_DEFLATED)
    for p in range(people):
        pid = f"o{p:03d}"
        for k in range(12 if pid in short else 26):
            name, sbp = f"Ambulatory_{k}", 100 + 6 * p + 6 * np.sin(k)
            d = synth_record(dur_s=6 if k == 3 else 21, sbp=sbp, dbp=70, ppg_lag_s=.3, seed=100 * p + k)
            if p == 0 and 12 <= k < 24:                                                                    # no usable ECG for half a day
                d["ecg"] = .05 * np.sin(2 * np.pi * 1.2 * np.arange(len(d["ecg"])) / 500)
            T = pd.DataFrame({"t": np.arange(len(d["ecg"])) / 500, "ekg": d["ecg"], "optical": -900 * d["ppg"] + 5e4, "pressure": 0., "accel_x": 0., "accel_y": 0., "accel_z": 1.}).round(5)
            f = f"measurements_oscillometric/{pid}/{pid}.ambulatory.{name}.tsv"
            z.writestr(f, T.to_csv(sep="\t", index=False))
            rows.append({"pid": pid, "phase": "ambulatory", "measurement": name, "date_time": (pd.Timestamp("2001-01-01 09:00") + pd.Timedelta(minutes=30 * k)).strftime("%Y-%m-%d %H:%M:%S"),
                         "sbp": np.nan if k == 5 else round(sbp), "dbp": 70, "duration": len(T) / 500, "pressure_quality": .9, "optical_quality": .9, "waveform_file_path": f, "waveforms_generated": int(k != 7)})
    z.close()
    pd.DataFrame(rows).sample(frac=1, random_state=0).to_csv(root / "measurements_oscillometric.tsv", sep="\t", index=False)


def test_from_selection_to_the_locked_test(tmp_path):
    import yaml
    c = yaml.safe_load((ROOT / "configs" / "fasttrack.yaml").read_text())
    c["model"].update(M); c["direction"].update(min_harmed=1); c["harm"].update(h_mmhg=.02)
    c["aurora"].update(batch=[6, 12]); c["aurora"]["grid"]["ssa_a"]["steps"] = [1, 2]; c["aurora"]["grid"]["ssa_b"]["steps"] = [1, 3]; c["aurora"]["grid"]["ssl"]["steps"] = [2]
    c["aurora"]["locked"] = None
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(c))
    for d in ("splits", "models", "train", "streams", "in"):
        (tmp_path / d).mkdir()
    icu = {f"p{i:06d}": ("dev" if i < 3 else "train") for i in range(5)}
    doc = {"patients": {**{f"vitaldb:{i}": "dev" for i in (1, 2, 3)}, **{f"mimic:{i}": g for i, g in icu.items()}}, "raw_vitaldb_cases": {"dev": [1, 2, 3], "test": []}, "sha1": "t" * 40, "meta": {},
           "case_patient": {str(i): f"vitaldb:{i}" for i in (1, 2, 3)}}
    (tmp_path / "splits" / "split_x.json").write_text(json.dumps(doc)); (tmp_path / "splits" / "split_latest.txt").write_text("split_x.json")
    rng, n = np.random.default_rng(0), 130
    for i in (1, 2, 3):
        y = np.stack([80 + 9 * i + 8 * np.sin(np.arange(360) / 30), 70 + 3 * np.sin(np.arange(360) / 30)], 1).astype("f4")
        np.savez(tmp_path / "streams" / f"{i}.npz", x=rng.normal(size=(360, 2, 1250)).astype(np.float16), y=y, level=np.full(360, 2, np.int8), minute=np.arange(360) // 6)
    np.savez(tmp_path / "train" / "mimic.npz", x=rng.normal(size=(5 * n, 2, 1250)).astype(np.float16), own=np.zeros((5 * n, 2)), segment=np.tile(np.arange(n), 5), t_s=np.tile(np.arange(n) * 10., 5),
             pulsedb=np.stack([100 + 5 * np.repeat(np.arange(5), n) + rng.normal(size=5 * n), 60 + rng.normal(size=5 * n)], 1).astype("f4"), subject=np.repeat(list(icu), n))
    torch.manual_seed(1)
    for src, name in (("mimic", "reg_small"), ("vitaldb", "reg_mixup")):
        for s in (0, 1):
            m = BPModel(M, (120., 70.), (15., 10.)).eval()
            torch.save({"state": m.state_dict(), "model_cfg": M, "ssa": source_statistics(m, [torch.randn(300, 2, 1250)]), "reference": np.array([120., 70.]), "source": src,
                        "y_mean": np.array([120., 70.]), "split": "t" * 40}, tmp_path / "models" / f"{src}_{name}_seed{s}.pt")

    def go(name, cfg, *args):
        return subprocess.run([sys.executable, str(ROOT / "scripts" / name), "--config", str(tmp_path / cfg), *args], capture_output=True, text=True, env={**os.environ, "RATTA_WORK_DIR": str(tmp_path)})
    r = go("23_wearable_test.py", "c.yaml", "--group", "select", "--seeds", "0", "1")
    assert r.returncode == 0, r.stderr[-3000:]
    R = json.loads((tmp_path / "reports" / "wearable_choice.json").read_text())
    G = pd.read_csv(tmp_path / "reports" / "wearable_select_d.csv")
    assert len(G) == 1 + 2 * 7 and (G.patients == 3).all()
    q = G[G.method == "ssa_a"].sort_values("error").iloc[0]
    assert R["batch"] == q.batch and R["d"]["ssa_a"]["steps"] == q.steps                               # rule 1
    H = pd.read_csv(tmp_path / "reports" / "wearable_select_d_icu.csv")
    for g, scen in ((G, "d"), (H, "d_icu")):                                                             # rule 2
        for m, s in R[scen].items():
            b = g[(g.batch == R["batch"]) & (g.method == m)]
            assert b.set_index(["lr", "steps"]).error.idxmin() == (s["lr"], s["steps"])
    r = go("23_wearable_test.py", "c.yaml", "--group", "dev", "--seeds", "0", "1")
    assert r.returncode == 0, r.stderr[-3000:]
    J = json.loads((tmp_path / "reports" / "wearable_dev_resnet_d.json").read_text())
    assert J["patients"] == 3 and {"ssa_a+gate5/0", "hold/1", "bn"} <= set(J["methods"]) and not any("noisy" in m for m in J["methods"])
    assert J["methods"]["ssa_a"]["moved"] > 0 and J["methods"]["frozen"]["moved"] == 0
    # the change of the primary update agrees with the selection table when the batches are the same patients and recordings
    if R["batch"] == 12:
        assert J["methods"]["ssa_a"]["both_change"] == pytest.approx(q.change, abs=.02)
    # the same without the ECG: other statistics, and the ECG has no influence
    c["train"]["vitaldb_internal_val_patients"] = 1; (tmp_path / "c.yaml").write_text(yaml.safe_dump(c))
    np.savez(tmp_path / "train" / "vitaldb.npz", x=rng.normal(size=(90, 2, 1250)).astype(np.float16), y=np.tile([120., 70.], (90, 1)), subject=np.repeat([f"vitaldb:{i}" for i in (21, 22, 23)], 30))
    doc["patients"].update({f"vitaldb:{i}": "train" for i in (21, 22, 23)}); (tmp_path / "splits" / "split_x.json").write_text(json.dumps(doc))
    r = go("23_wearable_test.py", "c.yaml", "--group", "select", "--signals", "ppg", "--seeds", "0", "1")
    assert r.returncode == 0, r.stderr[-3000:]
    Rp = json.loads((tmp_path / "reports" / "wearable_choice_ppg.json").read_text())
    before = pd.read_csv(tmp_path / "reports" / "wearable_select_ppg_d.csv")
    with np.load(tmp_path / "train" / "mimic.npz") as f:
        q = dict(f)
    q["x"][:, 0] *= 3; np.savez(tmp_path / "train" / "mimic.npz", **q)
    r = go("23_wearable_test.py", "c.yaml", "--group", "select", "--signals", "ppg", "--seeds", "0", "1")
    pd.testing.assert_frame_equal(before, pd.read_csv(tmp_path / "reports" / "wearable_select_ppg_d.csv"))
    r = go("23_wearable_test.py", "c.yaml", "--group", "dev", "--signals", "ppg", "--seeds", "0", "1", "--scenario", "d")
    assert r.returncode == 0 and "PPG only" in r.stdout, r.stderr[-3000:]
    # Aurora-BP: nothing runs before the rules are locked
    r = go("23_wearable_test.py", "c.yaml", "--group", "final")
    assert r.returncode != 0 and "not locked" in r.stderr
    table(tmp_path / "in", 4, rng, short=("o002",))
    A = read_measurements(tmp_path / "in" / "measurements_oscillometric.tsv", CFG)
    assert A.attrs["counts"] == {"measurements": 90, "people": 4, "with_waveform": 86, "with_waveform_and_bp": 82} and A.groupby("pid").time.apply(lambda t: t.is_monotonic_increasing).all()
    two = pd.read_csv(tmp_path / "in" / "measurements_oscillometric.tsv", sep="\t").assign(date_time=lambda t: t.date_time.str[2:])
    two.to_csv(tmp_path / "two.tsv", sep="\t", index=False)
    pd.testing.assert_series_equal(read_measurements(tmp_path / "two.tsv", CFG).time, A.time)
    w = Waveforms(tmp_path / "in" / "measurements_oscillometric.zip").read(A.waveform_file_path[0])
    assert len(w["ecg"]) == 10500 and np.isfinite(w["ppg"]).all()
    zipfile.ZipFile(tmp_path / "in" / "measurements_oscillometric.zip").extractall(tmp_path / "unpacked")
    np.testing.assert_array_equal(Waveforms(tmp_path / "unpacked").read(A.waveform_file_path[0])["ecg"], w["ecg"])
    r = go("24_build_aurora.py", "c.yaml", "--data", str(tmp_path / "in"), "--workers", "2", "--look")
    assert r.returncode == 0 and "ambulatory: 78 recordings" in r.stdout and "o001" not in r.stdout and not (tmp_path / "aurora").exists(), r.stdout + r.stderr[-2000:]
    assert "ECG acceptable: 66;" in r.stdout and "ECG refused, PPG good: 12;" in r.stdout and "agree within 5/min in 100%" in r.stdout, r.stdout
    r = go("24_build_aurora.py", "c.yaml", "--data", str(tmp_path / "in"), "--workers", "2")
    assert r.returncode == 0, r.stderr[-3000:]
    assert "turned over: yes" in r.stdout and "o001" not in r.stdout                                     # written upside down; no person is named
    B = json.loads((tmp_path / "reports" / "aurora_streams.json").read_text())
    Q = B["signals"]
    assert B["people"] == 4 and B["recordings"] == 82 and B["windows"] == 2 * (82 - 4) and Q["both"]["clean"] > .8 and Q["both"]["by_batch"]["6"]["usable_people"] == 2 and Q["ppg"]["by_batch"]["6"]["usable_people"] == 3
    assert Q["ppg"]["readable"] > Q["both"]["readable"] and B["lost_windows_or_recordings"]["ecg"] == 24
    d = np.load(tmp_path / "aurora" / "o000.npz")
    assert d["rec"].max() == 23 and 3 not in d["rec"] and len(d["y"]) == 24 and d["hour"][1] == .5
    assert (d["level_ppg"] >= 1).sum() > (d["level"] >= 1).sum() and (d["level_ppg"] >= d["level"]).all()
    c["aurora"]["locked"] = {"both": R, "ppg": Rp}
    (tmp_path / "locked.yaml").write_text(yaml.safe_dump(c))
    r = go("23_wearable_test.py", "locked.yaml", "--group", "final", "--seeds", "0", "1")
    assert r.returncode == 0, r.stderr[-3000:]
    J = json.loads((tmp_path / "reports" / "wearable_final_resnet_d.json").read_text())
    assert J["patients"] == Q["both"]["by_batch"][str(R["batch"])]["usable_people"] and "# TEST D" in r.stdout and "o001" not in r.stdout
    r = go("23_wearable_test.py", "locked.yaml", "--group", "final", "--signals", "ppg", "--seeds", "0", "1", "--scenario", "d")
    assert r.returncode == 0, r.stderr[-3000:]
    J = json.loads((tmp_path / "reports" / "wearable_final_ppg_resnet_d.json").read_text())
    assert J["patients"] == Q["ppg"]["by_batch"][str(Rp["batch"])]["usable_people"]
    # updates only from a proper ECG, everything else read from the PPG
    S = script("23_wearable_test.py")
    A = {s: S.aurora(tmp_path, "cpu", s)["o000"] for s in ("both", "ppg", "mixed")}
    bad = (d["level"] == 0) & (d["level_ppg"] >= 1)
    assert bad.sum() >= 20 and (A["mixed"]["clean"] == A["both"]["clean"]).all() and (A["mixed"]["ok"] == A["ppg"]["ok"]).all() and not A["mixed"]["clean"][bad].any()
    assert not A["mixed"]["x"][bad, 0].any() and torch.equal(A["mixed"]["x"][~bad], A["both"]["x"][~bad]) and torch.equal(A["mixed"]["x"][:, 1], A["both"]["x"][:, 1]) and not A["ppg"]["x"][:, 0].any()
    r = go("23_wearable_test.py", "locked.yaml", "--group", "final", "--signals", "mixed", "--seeds", "0", "1", "--scenario", "d")
    assert r.returncode == 0 and "only where it is proper" in r.stdout, r.stderr[-3000:]
    J = json.loads((tmp_path / "reports" / "wearable_final_mixed_resnet_d.json").read_text())
    assert J["patients"] == 3                                                                              # o000 can be scored again: its recordings without an ECG count too
    r = go("23_wearable_test.py", "locked.yaml", "--group", "dev", "--signals", "mixed")
    assert r.returncode != 0 and "only for Aurora-BP" in r.stderr
