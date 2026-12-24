import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from launch import run as L  # noqa: E402


@pytest.fixture
def box(tmp_path, monkeypatch):
    a = tmp_path / "input" / "nb-a" / "ratta_work"
    for d in ("train", "streams", "splits"):
        (a / d).mkdir(parents=True)
    (a / "train" / "vitaldb.npz").write_text("x"); (a / "splits" / "split_latest.txt").write_text("s")
    (tmp_path / "repo" / "scripts").mkdir(parents=True)
    ok, bad = tmp_path / "repo" / "scripts" / "ok.py", tmp_path / "repo" / "scripts" / "bad.py"
    ok.write_text("import os,sys; from pathlib import Path; W=Path(os.environ['RATTA_WORK_DIR'])\n"
                  "assert (W/'train'/'vitaldb.npz').exists(); (W/'reports').mkdir(exist_ok=True); (W/'reports'/(sys.argv[1]+'.txt')).write_text('done')")
    bad.write_text("raise SystemExit(3)")
    monkeypatch.setattr(L, "REPO", tmp_path / "repo")
    base = {"need": {"train/vitaldb.npz": ("train", "streams")}, "copy": {"splits/split_latest.txt": ("splits",)}}
    monkeypatch.setattr(L, "STAGES", {"good": {**base, "keep_going": [("bad.py",), ("ok.py", "one")], "steps": [("ok.py", "two")]},
                                      "allbad": {**base, "keep_going": [("bad.py",)]}, "stepbad": {**base, "steps": [("bad.py",)]}, "later": None})
    return lambda s, inp="input": L.main(s, tmp_path / inp, tmp_path / "out", install=False), tmp_path / "out"


def test_stage_keeps_results_and_reports_failures(box, capsys):
    go, out = box
    go("good")
    assert (out / "reports" / "one.txt").exists() and (out / "reports" / "two.txt").exists() and (out / "splits" / "split_latest.txt").exists()
    assert not (out / "train").exists() and "FAILED RUNS: ['bad.py']" in capsys.readouterr().out       # inputs are not saved again


@pytest.mark.parametrize("stage", ["allbad", "stepbad", "later", "nope"])
def test_failures_are_raised(box, stage):
    with pytest.raises((RuntimeError, ValueError)):
        box[0](stage)


def test_missing_input_is_named(box):
    with pytest.raises(RuntimeError, match="vitaldb.npz"):
        box[0]("good", "empty")


def test_two_different_versions_of_an_input_are_refused(box, tmp_path):
    b = tmp_path / "input" / "nb-b" / "ratta_work" / "splits"
    b.mkdir(parents=True)
    (b / "split_latest.txt").write_text("s")
    box[0]("good")                                               # the same file twice is fine
    (b / "split_latest.txt").write_text("older split")
    with pytest.raises(RuntimeError, match="different versions"):
        box[0]("good")


def test_every_script_of_every_stage_exists():
    for s in filter(None, L.STAGES.values()):
        for step in s.get("first", []) + s.get("keep_going", []) + s.get("steps", []):
            assert (ROOT / "scripts" / step[0]).exists(), step
