"""Phase 4, step 1: MIMIC training and development data (300 segments per patient).

The first 600 + 60 patients (plan 0) keep the groups they got on 2026-12-22. With
split.mimic_use_all every other usable patient is added: mimic_extra_train of them to
training, the rest to development, in the same random order.

Patients are drawn at random from all PulseDB-MIMIC files large enough to hold 300
segments. Each patient's file is streamed out of the official split zip, 300 segments
are kept and the file is deleted, so disk use stays small. A file that cannot be
downloaded is tried again at the end; if it still fails it is replaced by the next
patient in the random order and listed in the report (more than MAX_FAILED stops the
run). Finished patients are kept in <work>/mimic_parts, so a rerun in the same session
continues.

Output: <work>/train/mimic.npz, a new split version, reports/mimic_build.json

    python scripts/08_build_mimic.py [--limit 6]
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ratta.config import load_config, work_path  # noqa: E402
from ratta.data.split import add_patients, extend_with_mimic, load_split, save_split  # noqa: E402
from ratta.io.pulsedb_segments import MIMIC_PARTS, read_subject, subject_id  # noqa: E402
from ratta.io.remote_zip import RemoteZip  # noqa: E402

_Z = None
MAX_FAILED = 10


def _init(z):
    global _Z
    _Z = z


def job(args):
    name, parts, cfg = args
    sid = subject_id(name)
    out, skip = Path(parts) / f"{sid}.npz", Path(parts) / f"{sid}.skip"
    if out.exists() or skip.exists():
        return sid, out.exists(), 0
    with tempfile.TemporaryDirectory() as d:
        try:
            p = _Z.extract(name, Path(d) / "s.mat")
        except IOError as e:
            print(f"download problem: {e}", flush=True)
            return sid, None, 0
        r = read_subject(p, cfg.split.mimic_segments_per_subject, cfg)
    if r is None:
        skip.touch()
    else:
        tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, **r)
        tmp.replace(out)
    return sid, r is not None, _Z.members[name].compress_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--limit", type=int, help="smoke test: this many patients, nothing is assembled")
    ap.add_argument("--urls", nargs="*", default=MIMIC_PARTS)
    a = ap.parse_args()
    cfg = load_config(a.config)
    S = cfg.split
    split = load_split(Path(cfg.paths.work_dir))
    base = S.mimic_n_train + S.mimic_n_dev
    parts = work_path(cfg, "mimic_parts", "x").parent
    z = RemoteZip(a.urls)
    big = sorted(n for n, m in z.members.items()
                 if n.endswith(".mat") and m.file_size >= S.mimic_segments_per_subject * cfg.mimic.bytes_per_segment)
    order = [big[i] for i in np.random.default_rng(cfg.seed).permutation(len(big))]
    need = a.limit or (len(order) if S.mimic_use_all else base)
    print(f"{len(z.members)} patient files, {len(big)} large enough; {need} wanted", flush=True)
    state, t0, done, i = {}, time.time(), 0, 0                    # sid -> True (kept) | False (too few segments) | None (failed)
    name = {subject_id(n): n for n in order}
    n_of = lambda v: sum(x is v for x in state.values())
    with ProcessPoolExecutor(cfg.mimic.workers, initializer=_init, initargs=(z,)) as ex:
        def go(names):
            nonlocal done
            for sid, ok, n in ex.map(job, [(b, str(parts), cfg) for b in names]):
                state[sid] = ok
                done += n
                if len(state) % 20 == 0 or a.limit:
                    print(f"[{n_of(True)}/{need}] kept, {n_of(False)} without 300 valid segments, {n_of(None)} download "
                          f"problems, {done / 1e9:.1f} GB read, {(time.time() - t0) / 60:.0f} min", flush=True)

        while n_of(True) < need and i < len(order):               # batches in the random order, so speed cannot bias it
            batch = order[i:i + max(cfg.mimic.workers, need - n_of(True))]
            i += len(batch)
            go(batch)
            again = [name[s] for s, v in state.items() if v is None]
            if again:
                go(again)
            if n_of(None) > MAX_FAILED:
                sys.exit(f"{n_of(None)} files could not be downloaded; rerun this cell to continue")
    pick = lambda v: [subject_id(n) for n in order[:i] if state[subject_id(n)] is v]     # always in the random order
    good, bad, failed = pick(True)[:need], pick(False), pick(None)
    if a.limit:
        for sid in good[:2]:
            r = np.load(parts / f"{sid}.npz")
            print(sid, r["x"].shape, r["x"].dtype, "SBP own/PulseDB", np.median(r["own"][:, 0]), np.median(r["pulsedb"][:, 0]))
        return
    if len(good) < base:
        sys.exit(f"only {len(good)} usable MIMIC patients")
    doc = extend_with_mimic(split, good[:base], S.mimic_n_train, S.mimic_n_dev, cfg.seed)
    if S.mimic_first_split and not doc["sha1"].startswith(S.mimic_first_split):
        sys.exit(f"the first {base} patients give split {doc['sha1'][:8]}, not {S.mimic_first_split}: groups would change")
    extra = [f"mimic:{s}" for s in good[base:]]
    if extra:
        doc = add_patients(doc, {"train": extra[:S.mimic_extra_train], "dev": extra[S.mimic_extra_train:]})
    out = save_split(doc, work_path(cfg, "splits", "split.json"))
    R = {s: dict(np.load(parts / f"{s}.npz")) for s in good}
    k = S.mimic_segments_per_subject
    cat = lambda f: np.concatenate([R[s][f] for s in good])
    d = {"x": cat("x"), "own": cat("own"), "pulsedb": cat("pulsedb"), "t_s": cat("t_s"), "segment": cat("segment"),
         "subject": np.repeat(good, k), "group": np.repeat([doc["patients"][f"mimic:{s}"] for s in good], k)}
    np.savez(work_path(cfg, "train", "mimic.npz"), **d)
    diff = d["pulsedb"] - d["own"]
    rep = {"patients": len(good), "patients_by_group": {g: int(np.sum(d["group"] == g)) // k for g in ("train", "dev")}, "segments": len(d["x"]), "skipped_too_few_valid": bad, "download_failed": failed, "gb_read": round(done / 1e9, 1),
           "minutes": round((time.time() - t0) / 60, 1), "split_file": out.name, "counts": doc["counts"],
           "label_pulsedb_minus_own_median": np.median(diff, 0).tolist(),
           "label_abs_difference_p95": np.percentile(np.abs(diff), 95, 0).tolist(),
           "sbp_median_train_dev": [float(np.median(d["pulsedb"][d["group"] == g, 0])) for g in ("train", "dev")],
           "segments_available_median": float(np.median([R[s]["n_available"] for s in good])),
           "age_median": float(np.median([R[s]["age"] for s in good]))}
    work_path(cfg, "reports", "mimic_build.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
