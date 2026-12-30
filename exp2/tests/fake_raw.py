"""A small artificial Aurora-BP with real file formats, to try the whole road from the recordings to the frozen method without patients: python fake_raw.py FOLDER
Writes the table and the recordings (500 Hz) of a 24-hour group and of a two-visit group, the answers, three small networks, and runs 24_build_aurora.py of experiment 1, 30, 38 and 47 on the
24-hour group, so that every file has its usual form."""
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parents[1] / "scripts" / "lib"), str(HERE.parent)]
OUT = Path(sys.argv[1])
DAY, TWO = 12, 14
r = np.random.default_rng(11)
VISIT = ["Sitting arm down", "Sitting arm lap", "Sitting arm up", "Supine 1", "Supine 2", "Standing arm down", "Walking", "Running", "Cool down 1"]
BACK = ["Signal check", "Sitting arm down", "Sitting arm lap", "Sitting arm up"]
START = ["Calibration start 1", "Calibration start 2", "Calibration start 3", "Seated calibration 1", "Seated calibration 2", "Static challenge start 1", "Exercise challenge start 1", "Exercise challenge start 2"]
AGAIN = ["Temporal challenge start 1", "Temporal challenge start 2", "Temporal seated challenge 1"]


def recording(seconds, rate, shape, noise):
    n = int(seconds * 500)
    t = np.arange(n) / 500
    p = 2 * np.pi * rate / 60 * t + r.uniform(0, 6)
    ppg = 5000 + 40 * (np.sin(p) + shape[0] * np.sin(2 * p + 1) + shape[1] * np.sin(3 * p + .5)) + noise * r.normal(size=n)
    ecg = .05 * r.normal(size=n) + (np.sin(p) > .995)
    if r.random() < .1:
        ppg[100:104] = np.nan
    return pd.DataFrame({"t": t.round(4), "ekg": ecg.round(4), "optical": ppg.round(3), "pressure": 0., "accel_x": (.1 + .01 * r.normal(size=n)).round(4), "accel_y": (.2 + .01 * r.normal(size=n)).round(4), "accel_z": (.97 + .01 * r.normal(size=n)).round(4)})


def write(part, people, plan, extra=()):
    rows, z = [], zipfile.ZipFile(OUT / f"measurements_{part}.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=1)
    for pid in people:
        level, own, t0 = r.normal([125, 78], [12, 8]), r.normal(0, .1, 2), pd.Timestamp("2018-01-01 13:00:00") + pd.Timedelta(minutes=int(r.integers(0, 200)))
        for minute, phase, name, seconds in plan():
            time = t0 + pd.Timedelta(minutes=float(minute))
            move = r.normal(0, 8) - 6 * np.cos(2 * np.pi * (time.hour - 15) / 24) * -1
            bp = np.round([level[0] + move + r.normal(0, 4), level[1] + .6 * move + r.normal(0, 3)])
            rel = f"measurements_{part}/{pid}/{pid}.{phase}.{name.replace(' ', '_')}.tsv"
            wave = r.random() > .04
            if wave:
                z.writestr(rel, recording(seconds, 66 + .4 * move + r.normal(0, 3), (.5 + own[0] + .02 * move, .2 + own[1]), r.choice([1, 2, 4, 40], p=[.4, .3, .2, .1])).to_csv(sep="\t", index=False))
            rows.append([pid, phase, name, time.strftime("%Y-%m-%d %H:%M:%S"), *bp, seconds, 1., 1., rel if wave else "", int(wave), *extra])
    z.close()
    head = ["pid", "phase", "measurement", "date_time", "sbp", "dbp", "duration", "pressure_quality", "optical_quality", "waveform_file_path", "waveforms_generated"] + (["primary_systolic", "primary_diastolic", "secondary_systolic", "secondary_diastolic", "consensus_systolic_error", "consensus_diastolic_error"] if extra else [])
    pd.DataFrame(rows, columns=head).to_csv(OUT / f"measurements_{part}.tsv", sep="\t", index=False)


def day():
    return [(4 * k, "initial", n, 20) for k, n in enumerate(VISIT)] + [(60 + 75 * k + r.integers(0, 9), "ambulatory", f"measurement {k + 1}", 15) for k in range(17)] + [(1450 + 4 * k, "return", n, 20) for k, n in enumerate(BACK)]


def two():
    return [(4 * k, "initial", n, 19) for k, n in enumerate(START)] + [(1460 + 4 * k, "return", n, 19) for k, n in enumerate(AGAIN)]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    day_people, two_people = [f"o{100 + i}" for i in range(DAY)], [f"a{200 + i}" for i in range(TWO)]
    write("oscillometric", day_people, day)
    write("auscultatory", two_people, two, extra=(120., 80., 122., 82., 2., 2.))
    rows = [[p, 9, 20, "M", int(r.integers(1, 8)), "L", 1, r.integers(25, 80), r.integers(60, 76), r.integers(120, 260), r.choice(["M", "F"]), r.choice(["norm", "managed", "unmanaged"]), int(r.random() < .3), int(r.random() < .3)] for p in day_people + two_people]
    pd.DataFrame(rows, columns="pid n_meas_inlab n_meas_ambulatory aurora_size fitzpatrick_scale bp_cuff_arm in_feature_table age height weight gender self_report_htn high_blood_pressure cvd_meds".split()).to_csv(OUT / "participants.tsv", sep="\t", index=False)
    import fake_pulse
    fake_pulse.networks(OUT)
    # the steps that made the real files, with their own scripts
    stub = OUT / "stub"
    stub.mkdir(exist_ok=True)
    (stub / "neurokit2.py").write_text("def ecg_quality(*a, **k):\n    return 'Unacceptable'\n\n\ndef ecg_clean(x, **k):\n    return x\n")
    env = {**os.environ, "PYTHONPATH": f"{stub}:{ROOT}", "EXP2_LIB": str(HERE.parents[1] / "scripts" / "lib"), "OMP_NUM_THREADS": "2", "PANDAS_FUTURE_INFER_STRING": "0",                # the older pandas of Kaggle
          
           "EXP2_NPZ": str(OUT / "ratta_work" / "aurora"), "EXP2_TSV": str(OUT / "measurements_oscillometric.tsv"), "EXP2_ZIP": str(OUT / "measurements_oscillometric.zip"), "EXP2_MODELS": str(OUT), "EXP2_ANSWERS": str(OUT / "participants.tsv"),
           "EXP2_DEV": str(OUT / "worn/dev.npz"), "EXP2_MORE": str(OUT / "more/more.npz"), "EXP2_SPLIT": str(OUT / "worn/split.json"), "EXP2_SMALL": f"{DAY},{DAY - 3},4", "EXP2_REPEATS": "", "EXP2_CPU": "1"}
    s = ROOT / "exp2" / "scripts"
    (OUT / "config.yaml").write_text((ROOT / "configs" / "fasttrack.yaml").read_text().replace("/kaggle/working/ratta_work", str(OUT / "ratta_work")))
    for name, cmd, more in (("24", [str(ROOT / "scripts" / "24_build_aurora.py"), "--config", str(OUT / "config.yaml"), "--data", str(OUT)], {}), ("30", [str(s / "30_split_and_dev_data.py")], {"EXP2_OUT": str(OUT / "worn")}),
                            ("38", [str(s / "38_motion_and_windows.py")], {"EXP2_OUT": str(OUT / "more")}), ("47", [str(s / "47_networks_for_change_and_final.py")], {"EXP2_OUT": str(OUT / "final")})):
        q = subprocess.run([sys.executable, *cmd], env={**env, **more}, capture_output=True, text=True)
        (OUT / f"log_{name}.txt").write_text(q.stdout + q.stderr)
        print(name, "ok" if q.returncode == 0 else "FAILED: " + q.stderr[-1500:], flush=True)
        if q.returncode:
            raise SystemExit(1)
