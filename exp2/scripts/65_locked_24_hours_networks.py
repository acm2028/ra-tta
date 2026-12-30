"""Experiment 2, after the answer of main question 2 is known and stored (61_locked_24_hours.py): the networks for the comparison methods on the same locked people, for information only.

All development people teach, the locked people of 61 are the tested ones. For the locked people the registered final networks speak; the crossed networks of the development people, which only
choose the settings of the rivals, are trained again with the same recipe and random numbers as in 47_networks_for_change_and_final.py. The output has the form of one fold, so that
45_comparison_again.py and 48_when_things_change.py judge it. The drawn volunteers of the frozen method stand first in its list of teachers, so with EXP2_GIVEN=1 and EXP2_SMALL=1,1,49 (49 of the 50
have a stream) "the method" of these tables is the frozen one. Its error is that of 61 up to a few hundredths of a mmHg, because the crossed networks
of the development people are trained again and a graphics card does not repeat itself exactly. Graphics card."""
import glob
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2final as Z  # noqa: E402
import exp2method as M  # noqa: E402
import exp2net as N  # noqa: E402

warnings.filterwarnings("ignore")
torch, WHO = N.torch, os.environ.get("EXP2_WHO", "development")
T0, OUT = time.time(), Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_locked_networks"))
say = lambda *a: print(f"[{time.time() - T0:5.0f} s]", *a, flush=True)
one = lambda env, pat: os.environ.get(env) or next(iter(glob.glob(pat, recursive=True)), "")

if __name__ == "__main__":
    if WHO == "locked":
        Z.unlocked("Aurora-BP, 24 hours, comparison methods")
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cpu" if "EXP2_CPU" in os.environ or not torch.cuda.is_available() else "cuda:0"
    # development people and tested people in one file each, in the usual form; it stays private
    a, b = (dict(np.load(one(k, p))) for k, p in (("EXP2_DEV", "/kaggle/input/**/exp2_worn/dev.npz"), ("EXP2_TESTED", "/kaggle/input/**/exp2_24_hours/people.npz")))
    u, v = (dict(np.load(one(k, p))) for k, p in (("EXP2_MORE", "/kaggle/input/**/exp2_worn_more/more.npz"), ("EXP2_TESTED_WINDOWS", "/kaggle/input/**/exp2_24_hours/windows.npz")))
    first, rows = len(a["pid"]), len(a["t"])
    if WHO == "locked" and set(a["pid"].astype(str)) & set(b["pid"].astype(str)):
        raise SystemExit("a person is in both groups")
    both = {k: np.concatenate([a[k], b[k] + first if k == "person" else b[k]]) for k in ("person", "t", "clock", "phase", "name", "y", "wave", "windows", "net", "feature", "rate", "answers", "pid")}
    np.savez_compressed(OUT / "dev.npz", **both)
    np.savez_compressed(OUT / "more.npz", x=np.concatenate([u["x"], v["x"]]), reading=np.r_[u["reading"], v["reading"] + rows], level=np.r_[u["level"], v["level"]])
    nets, P = N.nets(device, os.environ.get("EXP2_MODELS")), M.worn(OUT / "dev.npz")
    look = lambda Q: N.Data(Q, OUT / "dev.npz", OUT / "more.npz", device, nets)
    D, R, S = look(P), look(N.at_rest(OUT / "dev.npz", P)), look(N.at_rest(OUT / "dev.npz", P, None))
    tr = np.array([i for i, d in enumerate(P) if d["id"] < first])
    te = np.array([i for i, d in enumerate(P) if d["id"] >= first and d["home"].sum() >= 8])
    at = {str(a["pid"][P[i]["id"]]): i for i in tr}
    drawn = [at[p] for p in json.loads(Path(one("EXP2_SPLIT", "/kaggle/input/**/exp2_worn/split.json")).read_text())["teach"] if p in at]
    order = np.r_[drawn, np.setdiff1d(tr, drawn)].astype(int)         # only for the judges; the training keeps the order of 47
    say(f"{device}: {len(tr)} development people teach, {len(drawn)} of them are the drawn volunteers; {len(te)} people are tested")
    start = M.Start([P[i] for i in tr], [P[i]["y"] for i in tr])
    y = {i: P[i]["y"] - start(P[i]) for i in np.r_[tr, te]}
    V, inner, trained, home, choice, _ = N.whole(D, 100, 0, tr, te, y, device, say)
    packs = torch.load(one("EXP2_FINAL", "/kaggle/input/**/exp2_change_final/final_networks.pt"), map_location="cpu", weights_only=False)
    final = [N.unpack(p, D, s, device) for s, p in enumerate(packs)]
    for s, g in enumerate(final):
        r, x = g.tell(te)
        far = np.nanmax(np.abs(V[r, s] - x))
        V[r, s] = x
        say(f"network {s + 1}: registered against trained again just now, largest difference {far:.2f} mmHg")
    everybody, net, size = np.r_[tr, te], {i: home.get(i, N.PARTS) for i in np.r_[tr, te]}, inner[0][0].w.shape[0]
    rest, visits = np.zeros((R.base[-1], 2)), np.zeros((S.base[-1], 2))
    F, W = np.full((D.base[-1], N.SEEDS * size), np.nan, np.float32), np.zeros((N.PARTS + 1, N.SEEDS * size, 2))
    for s in range(N.SEEDS):
        for k in range(N.PARTS + 1):
            g, who = final[s] if k == N.PARTS else inner[s][k], [i for i in everybody if net[i] == k]
            for G, out in ((R, rest), (S, visits)):
                r, x = g.on(G).tell(who)
                out[r] += x / N.SEEDS
            r, z = g.features(who)
            F[r, s * size:(s + 1) * size], W[k, s * size:(s + 1) * size] = z, g.layer() / N.SEEDS
    rest[~R.ok], visits[~S.ok] = np.nan, np.nan
    now, before, n, tasks = N.personal(D, everybody, home, inner, final, y, V, device)
    say(f"{tasks} personal trainings for each network and learning rate done")
    C, count = N.followed(D, tr, te, home, inner, final, device)
    np.savez_compressed(OUT / "r0_f0.npz", train=order, test=te, net=np.array([net[i] for i in np.r_[order, te]]), A=V.mean(1), rest=rest, visits=visits, Z=F, W=W, now=now, before=before, n=n, C=C, choice=np.array(choice, float))
    say("DONE")
