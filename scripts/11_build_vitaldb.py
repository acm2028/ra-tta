"""Phase 4, step 1b: PulseDB-VitalDB training patients as <work>/train/vitaldb.npz (CPU;
reading the 14 GB file took 19 minutes of GPU time when the training script did it).

    python scripts/11_build_vitaldb.py
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ratta.config import load_config, work_path  # noqa: E402
from ratta.data.split import load_split  # noqa: E402
from ratta.data.vitaldb_train import build, split_internal  # noqa: E402

if __name__ == "__main__":
    cfg, t = load_config(), time.time()
    d = build(cfg)
    (a, _, sa), (b, _, sb) = split_internal(d, cfg, load_split(Path(cfg.paths.work_dir)))      # checks the groups
    np.savez(work_path(cfg, "train", "vitaldb.npz"), **d)
    print(f"{len(a)} segments / {len(set(sa))} patients to train, {len(b)} / {len(set(sb))} for early stopping, "
          f"{(time.time() - t) / 60:.0f} min")
