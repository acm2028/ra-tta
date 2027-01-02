"""Experiment 2, development on the 200 of Aurora-BP, on a graphics card: the whole network as the signal of the method (change 8), for all four repeats, and the same networks for the
comparison methods. Only values are saved. They are judged by 45_comparison_again.py and 46_range_again.py, whose rules were written down before this run."""
import glob
import os
import sys
import time
import warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2method as M  # noqa: E402
import exp2net as N  # noqa: E402

warnings.filterwarnings("ignore")
torch = N.torch
WHAT = """WHAT IS TRAINED, written down before the run (change 8). Four repeats of five folds, the same people, folds, volunteers and stream as in the first tests. The cuff readings of the tested
people teach nothing, except their own ones at the moments of the schedule (B).
A WHOLE NETWORK as in script 41, with two tries instead of six: learning rate 0.0001 and 0.0003, fixed signal statistics, no dropout. The usual training mode and 0.00003 brought nothing
in the first repeat. The number of epochs is chosen in four parts of the training people. Every training person gets the value of a network that has not seen this person.
B PERSONAL TRAINING with weaker settings, because the weakest one was chosen in every fold: learning rate 0.00001, 0.00003, 0.0001, each after 5 and 20 steps.
C UPDATE WITHOUT TRUE READINGS, now starting from the networks of A: 1, 3 and 10 steps with learning rate 0.0003, the settings of experiment 1 for this dataset. (In the first repeat 0.001
gave the same values.)
Also saved: the values of A at rest in both study visits, and the features and last layers for the rival that trains only the last layer on the own readings."""
FOLDS = 5
T0, OUT = time.time(), Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_networks2"))
say = lambda *a: print(f"[{time.time() - T0:5.0f} s]", *a, flush=True)


def one_fold(D, R, rep, f, device):
    """D: the stream of every person (first own reading and daily life), R: the readings at rest of the same people."""
    tr, te, _ = N.fold_people(D.P, rep, f, FOLDS)
    start = M.Start([D.P[i] for i in tr], [D.P[i]["y"] for i in tr])
    y = {i: D.P[i]["y"] - start(D.P[i]) for i in np.r_[tr, te]}
    V, inner, final, home, choice, _ = N.whole(D, rep, f, tr, te, y, device, say)
    net = {i: home.get(i, N.PARTS) for i in np.r_[tr, te]}             # which of the five networks speaks for a person: one that has not seen this person
    size = inner[0][0].w.shape[0]
    rest, Z, W = np.zeros((R.base[-1], 2)), np.full((D.base[-1], N.SEEDS * size), np.nan, np.float32), np.zeros((N.PARTS + 1, N.SEEDS * size, 2))
    for seed in range(N.SEEDS):
        for k in range(N.PARTS + 1):
            g, who = final[seed] if k == N.PARTS else inner[seed][k], [i for i in np.r_[tr, te] if net[i] == k]
            r, v = g.on(R).tell(who)
            rest[r] += v / N.SEEDS
            r, z = g.features(who)
            Z[r, seed * size:(seed + 1) * size], W[k, seed * size:(seed + 1) * size] = z, g.layer() / N.SEEDS
    rest[~R.ok] = np.nan
    now, before, n, tasks = N.personal(D, np.r_[tr, te], home, inner, final, y, V, device)
    say(f"repeat {rep}, fold {f}, B: {tasks} personal trainings for each network and learning rate done")
    C, count = N.followed(D, tr, te, home, inner, final, device)
    say(f"repeat {rep}, fold {f}, C: done; updates per person: median {np.median(count):.0f}, none for {np.mean(count == 0):.0%}")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"r{rep}_f{f}.npz", train=tr, test=te, net=np.array([net[i] for i in np.r_[tr, te]]), A=V.mean(1), rest=rest, Z=Z, W=W, now=now, before=before, n=n, C=C, choice=np.array(choice, float))


def work(jobs, card):
    device = f"cuda:{card}" if card >= 0 else "cpu"
    if card < 0:
        torch.set_num_threads(int(os.environ.get("EXP2_CORES", os.cpu_count())))
    dev, more = (os.environ.get(k) or glob.glob(p, recursive=True)[0] for k, p in (("EXP2_DEV", "/kaggle/input/**/exp2_worn/dev.npz"), ("EXP2_MORE", "/kaggle/input/**/exp2_worn_more/more.npz")))
    nets, P = N.nets(device, os.environ.get("EXP2_MODELS")), M.worn(dev)
    D, R = N.Data(P, dev, more, device, nets), N.Data(N.at_rest(dev, P), dev, more, device, nets)
    say(f"{device} {torch.cuda.get_device_name(card) if card >= 0 else ''}: {len(P)} people, {D.base[-1]} readings of the stream ({D.ok.sum()} readable), {R.base[-1]} at rest ({R.ok.sum()} readable); largest difference from the saved features {max(D.same, R.same):.1e} of their spread")
    for rep, f in jobs:
        one_fold(D, R, rep, f, device)


if __name__ == "__main__":
    print(WHAT + "\n", flush=True)
    jobs = [(int(r), f) for r in os.environ.get("EXP2_REPEATS", "0,1,2,3").split(",") for f in range(FOLDS)]
    cards = len(glob.glob("/dev/nvidia[0-9]*")) if "EXP2_CPU" not in os.environ else 0                                # counted without touching the card, so that the processes can start
    if cards < 2:
        work(jobs, cards - 1)
    else:
        many = [get_context("fork").Process(target=work, args=(jobs[c::cards], c)) for c in range(cards)]
        for p in many:
            p.start()
        for p in many:
            p.join()
        if any(p.exitcode for p in many):
            raise SystemExit("one of the processes failed")
    say("DONE")
