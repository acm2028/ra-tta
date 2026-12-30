"""The short signal code of lib/exp2raw.py against the code of experiment 1 (ratta/signal), on artificial recordings with noise, drift and gaps: the windows must be the same, bit by bit."""
import sys
import types
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parents[1] / "scripts" / "lib")]
warnings.filterwarnings("ignore")
nk = types.ModuleType("neurokit2")                                    # only the class of the ECG needs it, and the PPG alone does not use that class
nk.ecg_quality = lambda *a, **k: "Unacceptable"
nk.ecg_clean = lambda x, **k: x
sys.modules.setdefault("neurokit2", nk)
import exp2raw as R  # noqa: E402
from ratta.config import load_config  # noqa: E402
from ratta.io.aurora import window_starts  # noqa: E402
from ratta.signal.filters import model_input, resample_500_to_125  # noqa: E402
from ratta.signal.quality import window_quality  # noqa: E402

cfg, L, FS = load_config(str(HERE.parents[2] / "configs" / "fasttrack.yaml")), 5000, 500


def old(ecg, ppg, sign):
    """The PPG part of person() in 24_build_aurora.py and what 38_motion_and_windows.py keeps of it."""
    X, level = [], []
    for s in window_starts(len(ecg), L, cfg.aurora.windows, int(cfg.aurora.min_window_step_s * FS)):
        q = window_quality(ecg[s:s + L], sign * ppg[s:s + L], FS, cfg)
        if not q["gap"] and q["ppg_q"] >= cfg.quality.q1:
            v, _ = model_input(resample_500_to_125(q["ecg"]), resample_500_to_125(q["ppg_filled"]), cfg)
            if v[1].any():
                X.append(v[1].astype(np.float16)); level.append(2 if q["ppg_q"] >= cfg.quality.q2 else 1)
    return np.array(X, np.float16).reshape(-1, 1250), np.array(level, int)


rng, many, asked = np.random.default_rng(0), 0, 0
for trial in range(300):
    n = int(rng.choice([4000, 5000, 7400, 7500, 9500, 15000]))
    t = np.arange(n) / FS
    p = 2 * np.pi * rng.uniform(.8, 2) * t + rng.uniform(0, 6) + .3 * np.sin(2 * np.pi * .2 * t)
    ppg = 1000 + 20 * (np.sin(p) + .5 * np.sin(2 * p + 1) + .2 * np.sin(3 * p)) + rng.choice([0, 1, 5, 15]) * rng.normal(size=n) + rng.uniform(-3, 3) * t
    ecg = rng.normal(size=n) * .1
    for v in (ecg, ppg):
        if rng.random() < .3:
            a = rng.integers(0, n - 5)
            v[a:a + rng.integers(1, 5)] = np.nan
    if rng.random() < .05:
        ppg[:] = 5.
    sign = int(rng.choice([1, -1]))
    a, b = old(ecg, ppg, sign), R.windows(ecg, ppg, sign)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]), f"different windows in trial {trial}: {len(a[0])} and {len(b[0])}"
    many += len(a[0]); asked += len(window_starts(n, L, 2, 2500))
assert many > 100 and many < asked
print(f"the same windows in 300 artificial recordings: {many} readable of {asked}\nALL PASSED")
