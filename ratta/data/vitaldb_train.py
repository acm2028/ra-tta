"""PulseDB-VitalDB training patients as one array, with the input steps of every other source."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..io.pulsedb import PulseDBSubset
from ..signal.filters import model_input
from .mapping import id_digits


def build(cfg) -> dict:
    """Evenly spaced segments per patient. The supplied signals are already band-passed
    to the bands used here, so filtering them again changes little."""
    f = next(Path(cfg.paths.pulsedb_vitaldb_dir).rglob(cfg.pulsedb.vitaldb_train_file))
    with PulseDBSubset(f, cfg.pulsedb.subset_group) as D:
        subj = np.array(D.read_vector("Subject"))
        y = np.stack([D.read_vector("SBP"), D.read_vector("DBP")], 1).astype(np.float32)
        u, inv = np.unique(subj, return_inverse=True)
        key = np.array([f"vitaldb:{id_digits(s)}" for s in u])
        keep, X = np.zeros(len(subj), bool), []
        for k in range(len(u)):
            i = np.flatnonzero(inv == k)
            keep[i[np.linspace(0, len(i) - 1, min(len(i), cfg.train.vitaldb_segments_per_subject)).round().astype(int)]] = True
        for i0, b in D.iter_signal_blocks("Signals", 10000):
            m = keep[i0:i0 + len(b)]
            x, ok = model_input(b[m, 0], b[m, 1], cfg)
            keep[np.flatnonzero(m)[~ok] + i0] = False
            X.append(x[ok].astype(np.float16))
    return {"x": np.concatenate(X), "y": y[keep], "subject": key[inv[keep]]}


def split_internal(d: dict, cfg, split: dict):
    """(train, early-stopping) parts; the early-stopping patients come out of the training group."""
    s, key = d["subject"], np.unique(d["subject"])
    wrong = [k for k in key if split["patients"].get(k) != "train"]
    if wrong:
        raise RuntimeError(f"{len(wrong)} PulseDB training patients are not in the training group: {wrong[:3]}")
    v = np.isin(s, np.random.default_rng(cfg.seed + 2).permutation(key)[:cfg.train.vitaldb_internal_val_patients])
    return tuple((d["x"][m], d["y"][m], s[m]) for m in (~v, v))
