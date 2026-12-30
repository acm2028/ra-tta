"""Experiment 2: the final settings for the worn sensor. Everything is learned from the 200 development people of Aurora-BP; the first 50 of the draw teach the 14 numbers, the start weights and the
range. The result is one file with a fingerprint, which goes into the public registration. Nobody locked is read; no single person is printed."""
import glob
import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2final as Z  # noqa: E402
import exp2lib as X  # noqa: E402
import exp2method as M  # noqa: E402

warnings.filterwarnings("ignore")
T0, OUT = time.time(), Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_frozen"))
one = lambda env, pat: os.environ.get(env) or glob.glob(pat, recursive=True)[0]
DEV = one("EXP2_DEV", "/kaggle/input/**/exp2_worn/dev.npz")
P, pid = M.worn(DEV), np.load(DEV)["pid"].astype(str)
split = json.loads(Path(one("EXP2_SPLIT", "/kaggle/input/**/exp2_worn/split.json")).read_text())
final = Path(one("EXP2_FINAL", "/kaggle/input/**/exp2_change_final/final.npz"))
N, OUT_ = dict(np.load(final)), OUT.mkdir(parents=True, exist_ok=True)
base = np.r_[0, np.cumsum([len(d["t"]) for d in P])]
values = [N["A"][a:b] for a, b in zip(base[:-1], base[1:])]
at = {pid[d["id"]]: i for i, d in enumerate(P)}
teach = np.array([at[p] for p in split["teach"] if p in at])          # in drawn order
assert set(split["teach"]) <= set(split["development"]) and not set(pid) & set(split["locked"])
print(f"{len(P)} development people with a stream teach the start level, {len(teach)} of the 50 drawn teachers have one; {sum(np.isfinite(v[:, 0]).sum() for v in values)} readings with a signal")
F = Z.settle("Aurora-BP", P, values, teach)
sha = Z.write(OUT / "frozen_worn.npz", F)
again = Z.fingerprint(Z.settle("Aurora-BP", P, values, teach))
assert again == sha and Z.fingerprint(Z.read(OUT / "frozen_worn.npz", sha)) == sha
print(f"FINGERPRINT of the frozen numbers: {sha} (calculated twice, and once more from the file)")
nets = final.with_name("final_networks.pt")
if nets.exists():
    h = hashlib.sha256()
    for pack in X.torch.load(nets, map_location="cpu", weights_only=False):
        for k in sorted(pack["state"]):
            h.update(k.encode() + pack["state"][k].numpy().tobytes())
    print(f"FINGERPRINT of the three final networks: {h.hexdigest()}")
for j, bp in ((0, "SBP"), (1, "DBP")):
    p = {k: float(v) for k, v in X.unpack(X.torch.tensor(F[f"numbers_{j}"], dtype=X.D64)).items()}
    s = F[f"shares_{j}"]
    print(f"\n{bp}: spread between people {p['sA'] ** .5:.1f} mmHg, fast changes {p['s1'] ** .5:.1f} (over {p['t1']:.0f} minutes), slow changes {p['s2'] ** .5:.1f} (over {p['t2'] / 60:.1f} hours), noise of the cuff {p['sR'] ** .5:.1f}; the signal follows the level with {p['gA']:.2f} and the changes with {p['gD']:.2f}")
    print(f"  start weight of the 12 keep experts {s[-12:].sum():.0%}; largest weight of one expert {s.max():.0%}; experts with more than 1%: {(s > .01).sum()}")
    print("  factor of the range after 0 | 1 | 2 | 3-4 | 5 or more own readings, right after the last one: " + ", ".join(f"{max(1, np.exp(v)):.2f}" for v in F[f"range_{j}"][:5]) + f"; and 8 hours later after 1: {max(1, np.exp(F[f'range_{j}'] @ np.r_[0, 1, 0, 0, 0, np.log1p(8)])):.2f}")
start = Z.Frozen(F).start
print("\nsimple guess, SBP: average {:.1f}; one standard step more of ".format(float(start.mean[0])) + ", ".join(f"{n} {g:+.1f}" for n, g in zip(M.ASKED, start.gamma[:, 0])) + f"; at the study visit {start.beta[4, 0]:+.1f}")
print(f"DONE {time.time() - T0:.0f} s")
