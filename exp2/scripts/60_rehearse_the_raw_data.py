"""Experiment 2: the road from the files of Aurora-BP to the numbers of the method, tried on the 200 development people before it is used once on locked people. Nobody locked is read.

The two-visit group cannot be tried, because it is closed. So the study visits of the development people are written in its format (names of the readings, numbers of the people, one table for
everybody) and go the same way as the locked group will go: table, recordings at 500 Hz, pulse windows, surgery networks, final networks, frozen method."""
import glob
import json
import os
import sys
import time
import urllib.request
import warnings
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2final as Z  # noqa: E402
import exp2lib as X  # noqa: E402
import exp2method as M  # noqa: E402
import exp2net as N  # noqa: E402
import exp2raw as R  # noqa: E402

warnings.filterwarnings("ignore")
RULES = """RULES, written down before the run (plan, section 12, week 4: the whole run repeats the development numbers exactly). The road passes if
1 24-HOUR GROUP: table, saved pulse windows and answers give every array of dev.npz and more.npz again (equal; what the networks say within 0.001);
2 RECORDINGS: from the files with 500 samples a second come the same pulse windows that experiment 1 saved, bit by bit, for every reading of the 200;
3 TWO-VISIT FORMAT: the study visits of the 200, written in the format of the closed group, give the same values of the final networks as on the usual road (within 0.001 mmHg), and the frozen
method runs on them from start to end. Its errors are not printed: the networks have learned from these people."""
T0, OUT = time.time(), Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_raw_rehearsal"))
one = lambda env, pat: os.environ.get(env) or next(iter(glob.glob(pat, recursive=True)), "")
say = lambda *a: print(f"[{time.time() - T0:4.0f} s]", *a, flush=True)


def largest(a, b):
    """Largest difference of two arrays that must have their gaps at the same places."""
    if a.dtype.kind in "UOb":
        return 0. if (a == b).all() else np.inf
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.inf if a.shape != b.shape or not (np.isfinite(a) == np.isfinite(b)).all() else float(np.nanmax(np.abs(a - b), initial=0))


def values(D, packs, device="cpu"):
    """The value of the three final networks for every reading: (readings, 2), NaN without a pulse."""
    out = np.zeros((D.base[-1], 2))
    for s, p in enumerate(packs):
        r, v = N.unpack(p, D, s, device).tell(range(len(D.P)))
        out[r] += v / len(packs)
    out[~D.ok] = np.nan
    return out


if __name__ == "__main__":
    print(RULES + "\n", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    DEV, MORE = one("EXP2_DEV", "/kaggle/input/**/exp2_worn/dev.npz"), one("EXP2_MORE", "/kaggle/input/**/exp2_worn_more/more.npz")
    old, more = dict(np.load(DEV)), dict(np.load(MORE))
    dev = json.loads(Path(one("EXP2_SPLIT", "/kaggle/input/**/exp2_worn/split.json")).read_text())["development"]
    assert list(old["pid"].astype(str)) == dev
    tsv = one("EXP2_TSV", "/kaggle/input/**/measurements_oscillometric.tsv")
    archive = one("EXP2_ZIP", "/kaggle/input/**/measurements_oscillometric.zip") or one("EXP2_ZIP", "/kaggle/input/**/measurements_oscillometric")
    streams = one("EXP2_STREAMS", "/kaggle/input/**/reports/aurora_streams.json")
    sign = json.loads(Path(streams).read_text())["sign"] if streams else 1
    root = os.environ.get("EXP2_MODELS")
    models = [X.load(s, root) if root else X.load(s) for s in range(3)]
    say(f"{len(dev)} development people; direction of the pulse signal in experiment 1: {sign:+d}")

    # 1. the 24-hour group from the saved windows
    T = R.table(tsv, dev)
    base = Path(os.environ.get("EXP2_NPZ") or str(Path(glob.glob(f"/kaggle/input/**/ratta_work/aurora/{dev[0]}.npz", recursive=True)[0]).parent))
    saved = {p: R.saved_windows(p, T, base / f"{p}.npz") for p in dev}
    A, W = R.assemble(dev, T, saved, models)
    gaps = {k: largest(A[k], old[k]) for k in A} | {f"windows: {k}": largest(W[k], more[k]) for k in W}
    if "EXP2_ANSWERS" in os.environ:
        raw = Path(os.environ["EXP2_ANSWERS"]).read_bytes()
    else:
        raw = urllib.request.urlopen(urllib.request.Request("https://zenodo.org/records/19099166/files/participants.tsv?download=1", headers={"User-Agent": "research notebook (experiment 2)"}), timeout=120).read()
    gaps["answers"] = largest(R.answers(raw, dev), old["answers"])
    del raw
    close = ("net", "feature")
    one_ok = all(v == 0 for k, v in gaps.items() if k not in close) and all(gaps[k] < 1e-3 for k in close)
    say("largest differences from dev.npz and more.npz: " + ", ".join(f"{k} {v:.1e}" for k, v in gaps.items()))
    print(f"RULE 1 {'PASSES' if one_ok else 'FAILS'}", flush=True)

    # 2. the recordings themselves
    with get_context("fork").Pool(int(os.environ.get("EXP2_CORES", os.cpu_count()))) as pool:
        raw = R.raw_windows(dev, T, archive, sign, pool)
    same = [len(raw[p][0]) == len(saved[p][0]) and all(np.array_equal(a, b) for a, b in zip(raw[p], saved[p])) for p in dev]
    say(f"{sum(len(v[0]) for v in raw.values())} windows from the recordings, {sum(len(v[0]) for v in saved.values())} saved in experiment 1; the same for {'all' if all(same) else sum(same)} of {len(same)} people")
    print(f"RULE 2 {'PASSES' if all(same) else 'FAILS'}", flush=True)

    # 3. the study visits in the format of the closed group: other names of people and readings, one table for everybody
    call, pretended = R.disguise(T, dev, OUT / "two_visits.tsv", archive)
    everybody = R.names_of(OUT / "two_visits.tsv")
    want = [p for p in everybody if p != call[dev[0]]]                # one person plays somebody whose lines must be dropped
    T2 = R.table(OUT / "two_visits.tsv", want)
    with get_context("fork").Pool(int(os.environ.get("EXP2_CORES", os.cpu_count()))) as pool:
        pulses = R.raw_windows(want, T2, pretended, sign, pool)
    A2, W2 = R.assemble(want, T2, pulses, models)
    back = {v: k for k, v in call.items()}
    answers = np.array([old["answers"][dev.index(back[p])] for p in want])
    np.savez(OUT / "two_visits.npz", **A2, answers=answers, pid=np.array(want))
    np.savez(OUT / "two_visits_more.npz", **W2)
    (OUT / "two_visits.tsv").unlink()
    packs = X.torch.load(one("EXP2_FINAL", "/kaggle/input/**/exp2_change_final/final_networks.pt"), map_location="cpu", weights_only=False)
    nets = N.nets("cpu", root)
    P2 = R.visits(A2, answers)
    new = values(N.Data(P2, OUT / "two_visits.npz", OUT / "two_visits_more.npz", "cpu", nets), packs)
    P = M.worn(DEV)
    Q = N.at_rest(DEV, P)
    usual = values(N.Data(Q, DEV, MORE, "cpu", nets), packs)
    b2, bq, where = np.r_[0, np.cumsum([len(d["t"]) for d in P2])], np.r_[0, np.cumsum([len(d["t"]) for d in Q])], {p: i for i, p in enumerate(want)}
    gap, seen = [], 0
    for i, d in enumerate(Q):
        k = where.get(call[dev[d["id"]]])
        if k is not None:
            a, b, e = new[b2[k]:b2[k + 1]], usual[bq[i]:bq[i + 1]], P2[k]
            assert len(a) == len(b) and (e["y"] == d["y"]).all() and np.allclose(e["clock"], d["clock"]) and largest(e["answers"], d["answers"]) == 0
            gap.append(largest(a, b)); seen += np.isfinite(a[:, 0]).sum()
    say(f"{len(gap)} people, {seen} readings at rest with a value; largest difference between the two roads {max(gap):.1e} mmHg")
    V2 = [new[a:b] for a, b in zip(b2[:-1], b2[1:])]
    able = [i for i, d in enumerate(P2) if len(d["t"]) >= 3]
    order = np.random.default_rng(1).permutation(able)
    teach = order[:min(50, len(order) // 2)]
    path = OUT / "frozen_two_visits.npz"
    sha = Z.write(path, Z.settle("two visits", [P2[i] for i in teach], [V2[i] for i in teach], np.arange(len(teach))))
    F = Z.Frozen(Z.read(path, sha))
    third = np.array([Z.no_reading(F, P2[i], V2[i]) for i in order[len(teach):]])
    olds = [v for v in (Z.day_old(P2[i], V2[i]) for i in order[len(teach):]) if v]
    run = [F.run(d, v, teach_)[0] for d, v, teach_ in olds]
    path.unlink()
    fine = max(gap) < 1e-3 and np.isfinite(third).all() and all(np.isfinite(v).all() for v in run)
    say(f"frozen method: {len(third)} people without an own reading, {len(run)} with one reading a day old; every estimate is a number: {fine}")
    print(f"RULE 3 {'PASSES' if fine else 'FAILS'}\n{'THE ROAD PASSES' if one_ok and all(same) and fine else 'THE ROAD FAILS: find the error first'}")
    for f in ("two_visits.npz", "two_visits_more.npz"):
        (OUT / f).unlink()
    say("DONE")
