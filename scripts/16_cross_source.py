"""Diagnostic for S1a: is the MIMIC model weak on VitalDB because of the hospital, or because of how
raw VitalDB is processed here? All four MIMIC settings and the chosen VitalDB model are scored on
the 150 PulseDB-VitalDB patients held out for early stopping (PulseDB's own processing) and on
the 40 raw development streams. Nothing is chosen from these numbers.

    python scripts/16_cross_source.py --seed 0
"""
import argparse
import json
import sys
from importlib import util
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ratta.config import load_config, work_path  # noqa: E402
from ratta.data.split import load_split  # noqa: E402
from ratta.data.vitaldb_train import split_internal  # noqa: E402


def load(name):
    s = util.spec_from_file_location(name[:2], Path(__file__).with_name(name))
    m = util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg, dev = load_config(a.config), "cuda" if torch.cuda.is_available() else "cpu"
    t10, t14 = load("10_train_frozen.py"), load("14_unconditional_tta.py")
    W = Path(cfg.paths.work_dir)
    split = load_split(W)
    with np.load(W / "train" / "vitaldb.npz") as f:
        _, (X, y, s) = split_internal(dict(f), cfg, split)
    chosen, rows = json.loads((W / "reports" / "settings.json").read_text()), []
    for p in sorted((W / "models").glob(f"*_seed{a.seed}.pt")):
        src, setting = p.stem.split("_")[0], "_".join(p.stem.split("_")[1:-1])
        if src != "mimic" and setting != chosen[src]["chosen"]:
            continue
        model, k = t14.load_model(p, split, dev)
        P, B = t10.predict(model, X, dev), []
        S = t10.by_subject(y, P, s, k["reference"])
        for q in np.unique(s):
            B.append((y[s == q].mean(0), P[s == q].mean(0)))
        B = np.array(B)
        R = t10.score_streams(model, cfg, split, "dev", k["reference"], dev)
        r = {"model": p.stem, "chosen": setting == chosen[src]["chosen"]}
        for n, T in (("pulsedb_vitaldb", S), ("raw_vitaldb", R)):
            for o in ("sbp", "dbp"):
                r[f"{n}_{o}"] = {"mae": float(T[f"{o}_mae"].mean()), "reference": float(T[f"{o}_ref_mae"].mean()), "offset": float(T[f"{o}_offset"].mean()),
                                 "tracking_relative": float(T[f"{o}_track_mae"].mean() / T[f"{o}_ref_track_mae"].mean())}
        r["between_patients_sbp"] = {"true_sd": float(B[:, 0, 0].std()), "predicted_sd": float(B[:, 1, 0].std()), "correlation": float(np.corrcoef(B[:, 0, 0], B[:, 1, 0])[0, 1])}
        rows.append(r)
        print(f"{p.stem:24s}" + " | ".join(f"{n} {o.upper()} {r[f'{n}_{o}']['mae']:.1f} (ref {r[f'{n}_{o}']['reference']:.1f}, offset {r[f'{n}_{o}']['offset']:+.1f}, track {r[f'{n}_{o}']['tracking_relative']:.2f})"
              for n in ("pulsedb_vitaldb", "raw_vitaldb") for o in ("sbp", "dbp")), "| patients' mean SBP: SD true {true_sd:.1f}, predicted {predicted_sd:.1f}, r {correlation:.2f}".format(**r["between_patients_sbp"]), flush=True)
    work_path(cfg, "reports", f"cross_source_seed{a.seed}.json").write_text(json.dumps(rows, indent=1))
