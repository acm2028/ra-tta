"""Artificial waveform files with a motion sensor for 38_motion_and_windows.py: python fake_motion.py FOLDER (after fake_worn.py and 30_split_and_dev_data.py have filled it).
The archive also holds a file of a locked person that is not readable: a script that opened it would fail."""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

F = Path(sys.argv[1])
D = {k: v.astype(str) if v.dtype == object else v for k, v in np.load(F / "out/dev.npz", allow_pickle=True).items()}      # our own artificial file; pandas 3 saves text as objects
np.savez_compressed(F / "out/dev.npz", **D)
dev, r = json.loads((F / "out/split.json").read_text()), np.random.default_rng(2)
who, phase, name, wave = D["person"], D["phase"], D["name"], D["wave"]
with zipfile.ZipFile(F / "measurements_oscillometric.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for i in np.flatnonzero(wave):
        g = np.array([.8, .1, .5]) if "down" in str(name[i]) else np.array([.1, .2, .97])
        a = g + .01 * r.normal(size=(7500, 3))
        rows = "\n".join(f"{k / 500:.3f}\t0\t0\t0\t{u:.4f}\t{v:.4f}\t{w:.4f}" for k, (u, v, w) in enumerate(a))
        pid = dev["development"][who[i]]
        z.writestr(f"measurements_oscillometric/{pid}/{pid}.{phase[i]}.{str(name[i]).replace(' ', '_')}.tsv", "t\tekg\toptical\tpressure\taccel_x\taccel_y\taccel_z\n" + rows)
    pid = dev["locked"][0]
    z.writestr(f"measurements_oscillometric/{pid}/{pid}.initial.Sitting_arm_lap.tsv", "locked")
print("written")
