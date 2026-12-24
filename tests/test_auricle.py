import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from ratta.io.auricle import read_record  # noqa: E402
from ratta.tta import clean_schedule  # noqa: E402
from test_phase2 import pulse_train  # noqa: E402

NAMES = ["Accelerometer_X", "CNAP_Annotations", "Diastolic_BP", "ECG", "NIBP", "PPG_Ear", "PPG_Finger", "Systolic_BP"]


def write(folder, rec, sig, order):
    """A record in the format of the dataset: int32, own gain and baseline per channel."""
    d = folder / "data" / rec
    d.mkdir(parents=True)
    n, cols, lines = len(sig["ECG"]), [], []
    for k in order:
        v = np.asarray(sig[k], float)
        lo, hi = np.nanmin(v), np.nanmax(v) if np.nanmax(v) > np.nanmin(v) else np.nanmin(v) + 1
        gain, base = 4.0e9 / (hi - lo), int(-2.0e9 - lo * 4.0e9 / (hi - lo))
        cols.append(np.where(np.isnan(v), -2 ** 31, np.round(np.nan_to_num(v) * gain + base)).astype("<i4"))
        lines.append(f"{rec}.dat 32 {gain}({base})/mV 32 0 {cols[-1][0]} 1 0 {k}")
    np.stack(cols, 1).tofile(d / f"{rec}.dat")
    (d / f"{rec}.hea").write_text(f"{rec} {len(order)} 1000 {n}\n" + "\n".join(lines) + "\n")
    return d / f"{rec}.hea"


def session(minutes, rng, sbp, bad_mask=0):
    n = minutes * 60000
    on = np.arange(.3, minutes * 60 - 1, .8)
    up = lambda delay, rise: np.repeat(pulse_train(on + delay, n // 2, rise=rise), 2)
    bp = 70 + (sbp - 70) * up(.2, .12) / up(.2, .12).max()
    mask = np.ones(n); mask[: bad_mask * 60000] = 0
    return {"Accelerometer_X": rng.normal(size=n), "CNAP_Annotations": mask, "Diastolic_BP": np.full(n, 70.) + np.linspace(0, .1, n), "Systolic_BP": np.full(n, float(sbp)) + np.linspace(0, .1, n),
            "ECG": up(0, .01) + .005 * rng.normal(size=n), "NIBP": bp, "PPG_Ear": -up(.25, .15) + .005 * rng.normal(size=n), "PPG_Finger": up(.3, .15) + .005 * rng.normal(size=n)}


def test_reader(tmp_path):
    rng = np.random.default_rng(0)
    s = {k: rng.normal(size=5000) * 3 + 7 for k in NAMES}
    s["PPG_Ear"][100:120] = np.nan
    h = write(tmp_path, "NCC_1_1", s, NAMES[::-1])
    d, fs = read_record(h, ["ECG", "PPG_Ear"])
    assert fs == 1000
    np.testing.assert_allclose(d["ECG"], s["ECG"], atol=1e-6)
    assert np.isnan(d["PPG_Ear"][100:120]).all() and np.isfinite(d["PPG_Ear"][:100]).all()
    with pytest.raises(KeyError):
        read_record(h, ["Nothing"])


def test_schedule_uses_only_complete_clean_windows():
    clean = np.ones(190, bool); clean[10:30] = False
    u = clean_schedule(clean, 64, 30)
    assert [q["t"] for q in u] == [84, 114, 144, 174] and all(len(q["buffer"]) == 64 and clean[q["buffer"]].all() and q["buffer"].max() == q["t"] - 1 for q in u)
    assert clean_schedule(np.ones(64, bool), 64, 30) == [] and clean_schedule(np.ones(40, bool), 64, 30) == []


def test_build(tmp_path):
    rng = np.random.default_rng(1)
    for rec, sbp, bad in (("NCC_1_1", 118, 2), ("NCC_1_2", 124, 0), ("HFC_101_1", 105, 0)):
        write(tmp_path / "in", rec, session(18, rng, sbp, bad), NAMES if rec[0] == "N" else NAMES[::-1])
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "22_build_auricle.py"), "--data", str(tmp_path / "in"), "--workers", "2"], capture_output=True, text=True,
                       env={**os.environ, "RATTA_WORK_DIR": str(tmp_path / "w")})
    assert r.returncode == 0, r.stderr[-3000:]
    assert "turned over: ['ear']" in r.stdout                                 # the ear PPG was written upside down
    R = pd.read_csv(tmp_path / "w" / "reports" / "auricle_streams.csv").set_index(["record", "site"])
    assert (R.windows == 108).all() and (R.updates == 2).all() and R.clean.min() > .9
    d = np.load(tmp_path / "w" / "auricle" / "ear" / "NCC_1_1.npz")
    assert np.isnan(d["y"][:12]).all() and np.isfinite(d["y"][13:-1]).all()   # the first two minutes are not calibrated
    assert abs(np.nanmedian(d["y"][:, 0]) - 118) < 2 and abs(np.nanmedian(d["y"][:, 1]) - 70) < 2
    e, f = (np.load(tmp_path / "w" / "auricle" / s / "HFC_101_1.npz")["x"][20].astype(float) for s in ("ear", "finger"))
    a = [np.correlate(e[1], np.roll(f[1], k))[0] for k in range(-15, 16)]
    assert max(a) / (np.linalg.norm(e[1]) * np.linalg.norm(f[1])) > .95        # after turning, both sites look alike
