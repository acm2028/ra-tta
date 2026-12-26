"""Everything a Kaggle notebook does, so the notebook itself is three short lines:

    import subprocess, sys; from kaggle_secrets import UserSecretsClient
    subprocess.run(['git', 'clone', '-q', '--depth', '1', 'https://x-access-token:' + UserSecretsClient().get_secret('GH_TOKEN') + '@github.com/acm2028/ra-tta.git', '/tmp/ra-tta'], capture_output=True)
    sys.path.insert(0, '/tmp/ra-tta'); from launch.run import main; main('phase4b')

main() raises on failure, so Kaggle marks the run as failed ('%run' would hide it).
The clone hides git's output because an error message could contain the token.
"""
from __future__ import annotations

import filecmp
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# need: file that identifies an attached output -> folders linked from it into the work folder
# copy: folders copied instead (they are written to). steps: (script, args...).
# first: steps before those of keep_going.
# keep_going: a failed step does not stop the others; the run fails only if all of them fail.
SETTINGS = ("base", "reg", "reg_small", "reg_mixup")
STAGES = {
    "phase4b": {
        "gpu": True,
        "need": {"train/vitaldb.npz": ("train", "streams")}, "copy": {"splits/split_latest.txt": ("splits",)},
        "keep_going": [("10_train_frozen.py", "--source", s, "--setting", t, "--seed", "0") for s in ("mimic", "vitaldb") for t in SETTINGS],
        "steps": [("12_select_setting.py", "--seed", "0")],
        "show": ["reports/settings.png"],
    },
    # test cases, waveforms and reference BP only. Quality levels and PAT come in phase 7, after every
    # threshold is fixed on development patients (plan 5.8).
    "phase7data": {
        "copy": {"train/vitaldb.npz": ("splits",), "cache/vitaldb_trks.csv": ("cache", "raw_vitaldb")},
        "steps": [("13_extend_test.py",), ("03_fetch_raw_vitaldb.py", "--group", "test"),
                  ("04_make_targets.py", "--group", "test", "--workers", "4")],
    },
    "phase5": {                                                    # attach phase 4a and phase 4b
        "gpu": True,
        "need": {"train/vitaldb.npz": ("streams",)},
        "copy": {"train/vitaldb.npz": ("splits",), "reports/settings.json": ("models", "reports")},
        "steps": [("14_unconditional_tta.py", "--seed", "0")],
        "show": ["reports/phase5.png"],
    },
    "phase6": {                                                    # attach phases 3, 4a and 5 (phase 5's output holds the models)
        "gpu": True,
        "need": {"train/vitaldb.npz": ("streams", "train")},
        "copy": {"train/vitaldb.npz": ("splits",), "reports/checkpoint3.json": ("minutes",), "reports/phase5_seed0.json": ("models", "reports")},
        "steps": [("16_cross_source.py", "--seed", "0"), ("15_verify_updates.py", "--seed", "0")],
        "show": ["reports/phase6.png"],
    },
    # S1b, seed 0: the surgery model on ICU development patients. Runs in ra-tta-phase-9; attach phases 4a and 5.
    "opposite": {
        "gpu": True,
        "need": {"train/vitaldb.npz": ("train",)},
        "copy": {"train/vitaldb.npz": ("splits",), "reports/phase5_seed0.json": ("models", "reports")},
        "steps": [("17_opposite_direction.py", "--seed", "0")],
        "show": ["reports/opposite_seed0.png"],
    },
    # Seeds 1 and 2 of both chosen settings, then phase 5 for every seed (seed 0 again, so that all use the
    # schedule of commit 0a0b3ca) and S1b for seeds 1 and 2. Runs in ra-tta-phase-7; attach phases 4a and 4b.
    "seeds": {
        "gpu": True,
        "need": {"train/vitaldb.npz": ("train", "streams")},
        "copy": {"train/vitaldb.npz": ("splits",), "reports/settings.json": ("models", "reports")},
        "keep_going": [("10_train_frozen.py", "--source", c, "--setting", t, "--seed", s) for s in "12" for c, t in (("mimic", "reg_small"), ("vitaldb", "reg_mixup"))]
        + [("14_unconditional_tta.py", "--seed", s) for s in "012"] + [("17_opposite_direction.py", "--seed", s) for s in "12"],
        "steps": [("18_seed_summary.py",)],
    },
    # After "seeds": S1b seed 0 once more (its first output is replaced here), all seeds side by side, and who is
    # harmed. Runs in ra-tta-phase-9; attach phase 4a and the output of ra-tta-phase-7.
    "harmed": {
        "gpu": True,
        "need": {"train/vitaldb.npz": ("train", "streams")},
        "copy": {"train/vitaldb.npz": ("splits",), "reports/seeds.json": ("models", "reports", "tta")},
        "steps": [("17_opposite_direction.py", "--seed", "0"), ("18_seed_summary.py",), ("19_who_is_harmed.py",)],
    },
    # Hospital-level updates and one cuff reading against the harmful patient-level updates. Runs in
    # ra-tta-phase-9; attach phase 4a and the output of ra-tta-phase-7.
    "remedy": {
        "gpu": True,
        "need": {"train/vitaldb.npz": ("train", "streams"), "reports/seeds.json": ("models",)},
        "copy": {"train/vitaldb.npz": ("splits",), "reports/seeds.json": ("reports",)},
        "steps": [("20_remedy.py", "--seeds", "0", "1", "2")],
    },
    # Second architecture, then the final test's own code on development patients (both architectures).
    # Runs in ra-tta-phase-9; attach phase 4a and the output of ra-tta-phase-7.
    "rehearsal": {
        "gpu": True,
        "need": {"train/vitaldb.npz": ("train", "streams")},
        "copy": {"train/vitaldb.npz": ("splits",), "reports/seeds.json": ("models", "reports")},
        "first": [("21_final_test.py", "--group", "dev", "--net", "resnet")],
        "keep_going": [("10_train_frozen.py", "--source", c, "--setting", t, "--seed", s) for s in "012" for c, t in (("mimic", "inception"), ("vitaldb", "inception_mixup"))],
        "steps": [("21_final_test.py", "--group", "dev", "--net", "inception")],
    },
    # THE FINAL TEST, once. Both stop by themselves while final.updates.*.bn.lr is empty in the config.
    # A: ICU models on the 240 surgery test patients. Runs in ra-tta-phase-6; attach ra-tta-phase-7-data and ra-tta-phase-9.
    # B: surgery models on the 1,300 ICU patients they never saw. Runs in ra-tta-phase-5; attach phase 4a and ra-tta-phase-9.
    "final_a": {
        "gpu": True,
        "need": {"reports/test_extension.json": ("raw_vitaldb", "targets"), "reports/dev_inception.md": ("models",)},
        "copy": {"reports/test_extension.json": ("splits", "reports")},
        "first": [("09_build_streams.py", "--group", "test")],
        "steps": [("21_final_test.py", "--group", "final", "--net", n, "--scenario", "s1a") for n in ("resnet", "inception")],
    },
    "final_b": {
        "gpu": True,
        "need": {"train/vitaldb.npz": ("train",), "reports/dev_inception.md": ("models",)},
        "copy": {"train/vitaldb.npz": ("splits",)},
        "steps": [("21_final_test.py", "--group", "final", "--net", n, "--scenario", "s1b") for n in ("resnet", "inception")],
    },
    # Test C, data only, no model. Runs in ra-tta-phase-2-pat (CPU); attach ra-tta-auricle-data.
    "auricle": {
        "steps": [("22_build_auricle.py", "--data", "/kaggle/input/ra-tta-auricle-data/auricle")],
    },
    # Test C, once. Runs in ra-tta-phase-3-pat (T4); attach ra-tta-phase-2-pat and ra-tta-phase-9.
    "final_c": {
        "gpu": True,
        "need": {"reports/auricle_streams.csv": ("auricle",), "reports/dev_inception.md": ("models",)},
        "copy": {"reports/dev_inception.md": ("splits",)},
        "steps": [("21_final_test.py", "--group", "final", "--net", n, "--scenario", "c_ear", "c_finger", "c_ear_icu", "c_finger_icu") for n in ("resnet", "inception")],
    },
    # Test D, preparation on hospital development patients: a smaller update for short recordings, then the test's own code
    # with it. No Aurora-BP data. Runs in ra-tta-phase-4b-training (T4); attach ra-tta-phase-4a and ra-tta-phase-9.
    "wearable_prep": {
        "gpu": True,
        "need": {"train/vitaldb.npz": ("train", "streams"), "reports/dev_inception.md": ("models",)},
        "copy": {"train/vitaldb.npz": ("splits",)},
        "steps": [("23_wearable_test.py", "--group", "select")] + [("23_wearable_test.py", "--group", "dev", "--net", n) for n in ("resnet", "inception")],
    },
    # The same without the ECG, which is not usable in most of Aurora-BP's recordings of daily life. Same notebook and inputs.
    "wearable_prep_ppg": {
        "gpu": True,
        "need": {"train/vitaldb.npz": ("train", "streams"), "reports/dev_inception.md": ("models",)},
        "copy": {"train/vitaldb.npz": ("splits",)},
        "steps": [("23_wearable_test.py", "--group", "select", "--signals", "ppg")] + [("23_wearable_test.py", "--group", "dev", "--signals", "ppg", "--net", n) for n in ("resnet", "inception")],
    },
    # Test D, data only, no model. Runs in ra-tta-phase-2-pat (CPU, private); attach ra-tta-aurora-data.
    "aurora": {
        "steps": [("24_build_aurora.py", "--data", "/kaggle/input/ra-tta-aurora-data/aurora")],
    },
    # TEST D, once. Stops by itself while aurora.locked is empty. Runs in ra-tta-phase-3-pat (T4, private); attach
    # ra-tta-phase-2-pat, ra-tta-phase-4a (training patients for the statistics without ECG) and ra-tta-phase-9.
    "final_d": {
        "gpu": True,
        "need": {"reports/aurora_streams.json": ("aurora",), "train/vitaldb.npz": ("train",), "reports/dev_inception.md": ("models",)},
        "copy": {"train/vitaldb.npz": ("splits",)},
        "steps": [("23_wearable_test.py", "--group", "final", "--signals", s, "--net", n) for s, n in (("ppg", "resnet"), ("ppg", "inception"))],
    },
    # The two extra versions with the ECG, once. A separate run, so that the main result is saved first. Runs in
    # ra-tta-phase-4b-training (T4, private); same inputs.
    "final_d_extra": {
        "gpu": True,
        "need": {"reports/aurora_streams.json": ("aurora",), "train/vitaldb.npz": ("train",), "reports/dev_inception.md": ("models",)},
        "copy": {"train/vitaldb.npz": ("splits",)},
        "steps": [("23_wearable_test.py", "--group", "final", "--signals", s) for s in ("mixed", "both")],
    },
    "aurora_look": {                                               # signals only, no BP: why the ECG is refused
        "steps": [("24_build_aurora.py", "--look", "--data", "/kaggle/input/ra-tta-aurora-data/aurora")],
    },
    # The paper's numbers, from the saved outputs only. Runs in ra-tta-phase-7 (CPU, private); attach ra-tta-phase-6 (A), -5 (B),
    # -3-pat (D), -4b-training (D with ECG), -2-pat (Aurora-BP streams), -4a, -9 and notebook-pulsedb.
    "paper": {
        "steps": [("25_paper_statistics.py", "--inputs", "/kaggle/input")],
    },
}


def sh(*cmd, **kw):
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)


def run(script, *args, env=None):
    p = subprocess.Popen([sys.executable, "-u", str(REPO / "scripts" / script), *map(str, args)],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError(f"{' '.join((script, *map(str, args)))} failed (exit code {p.returncode}); see the output above")


def find(root: Path, rel: str) -> Path:
    """The attached ratta_work folder that holds `rel`. Different files of that name in two inputs
    are an error: file dates say nothing in /kaggle/input, so guessing could pick an old split."""
    hits = glob.glob(str(root / "**" / "ratta_work" / rel), recursive=True)
    if not hits:
        raise RuntimeError(f"no attached input holds ratta_work/{rel}: the output of the phase that makes it is not attached")
    if any(not filecmp.cmp(hits[0], h, shallow=False) for h in hits[1:]):
        raise RuntimeError(f"attached inputs hold different versions of ratta_work/{rel}: {sorted(hits)}")
    return Path(hits[0][: -len(rel) - 1])


def main(stage: str, root="/kaggle/input", work="/kaggle/working/ratta_work", install=True):
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage}; choose from {list(STAGES)}")
    if (REPO / ".git").exists():
        sh("git", "-C", REPO, "remote", "set-url", "origin", "https://github.com/acm2028/ra-tta.git")      # drop the token
    commit = sh("git", "-C", REPO, "rev-parse", "--short", "HEAD").stdout.strip() or "unknown"
    S = STAGES[stage]
    if S is None:
        raise RuntimeError(f"{stage} is not written yet (code {commit}); nothing was run")
    if install:
        r = sh(sys.executable, "-m", "pip", "install", "-q", "vitaldb>=1.7.2", "neurokit2", "pyyaml")
        if r.returncode:
            raise RuntimeError("pip install failed: " + r.stderr[-800:])
    root, W, links = Path(root), Path(work), []
    W.mkdir(parents=True, exist_ok=True)
    for rel, dirs in S.get("need", {}).items():
        src = find(root, rel)
        for d in dirs:
            if not (W / d).exists():
                (W / d).symlink_to(src / d)
                links.append(W / d)
        print(f"input {', '.join(dirs)}: {src}")
    for rel, dirs in S.get("copy", {}).items():
        src = find(root, rel)
        for d in dirs:
            shutil.copytree(src / d, W / d, dirs_exist_ok=True)
    (W / "code_commit.txt").write_text(commit + "\n")
    if S.get("gpu"):
        import torch
        if not torch.cuda.is_available() and install:
            raise RuntimeError("no GPU: set Accelerator to GPU T4")
    print(f"stage {stage} | code {commit}", flush=True)
    env, failed = {**os.environ, "RATTA_WORK_DIR": str(W)}, []
    for step in S.get("first", []):
        run(*step, env=env)
    many = S.get("keep_going", [])
    for step in many:
        print(f"\n===== {' '.join(step)} =====", flush=True)
        try:
            run(*step, env=env)
        except RuntimeError as e:
            failed.append(" ".join(step))
            print("FAILED:", e, flush=True)
    if many and len(failed) == len(many):
        raise RuntimeError("every run failed")
    for step in S.get("steps", []):
        run(*step, env=env)
    for x in links:                                              # links to the input are not part of the output
        x.unlink()
    for f in S.get("show", []):
        try:
            from IPython.display import Image, display
            display(Image(str(W / f)))
        except (ImportError, FileNotFoundError) as e:
            print(f"cannot show {f}: {e}")
    print("\nFAILED RUNS:", failed or "none")
    print(sh("du", "-sh", *sorted(W.iterdir())).stdout)
