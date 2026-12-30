"""Experiment 2, development on the 200 of Aurora-BP, on a graphics card: (1) values of the whole network at every reading of the study visits, for the tests of change (plan, section 10), and
(2) the final networks, which learn from all development people and later speak for the locked ones. Only the 200 are read."""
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
WHAT = """WHAT IS TRAINED, written down before the run. The recipe is that of 44_networks_all_repeats.py (A): learning rate 0.0001 or 0.0003, fixed signal statistics, number of epochs chosen in four
parts of the training people, three networks.
1 TESTS OF CHANGE: the five folds of repeats 1 and 2; values in daily life and at every reading of both visits (lying, standing, arm positions, after the exercise bike), for tested people
from networks that have not seen them. Judged by 48_when_things_change.py.
2 FINAL NETWORKS: all development people teach. The people who teach the 14 numbers later (the first 50 of the draw) get the value of a network that has not seen them."""
FOLDS = 5
T0, OUT = time.time(), Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_change_final"))
say = lambda *a: print(f"[{time.time() - T0:5.0f} s]", *a, flush=True)


def at_visits(R, tr, te, home, inner, final):
    out = np.zeros((R.base[-1], 2))
    for seed in range(N.SEEDS):
        for k in range(N.PARTS + 1):
            who = [i for i in np.r_[tr, te].astype(int) if home.get(i, N.PARTS) == k]
            if who:
                r, v = (final[seed] if k == N.PARTS else inner[seed][k]).on(R).tell(who)
                out[r] += v / N.SEEDS
    out[~R.ok] = np.nan
    return out


def work(jobs, card):
    device = f"cuda:{card}" if card >= 0 else "cpu"
    if card < 0:
        torch.set_num_threads(int(os.environ.get("EXP2_CORES", os.cpu_count())))
    dev, more = (os.environ.get(k) or glob.glob(p, recursive=True)[0] for k, p in (("EXP2_DEV", "/kaggle/input/**/exp2_worn/dev.npz"), ("EXP2_MORE", "/kaggle/input/**/exp2_worn_more/more.npz")))
    nets, P = N.nets(device, os.environ.get("EXP2_MODELS")), M.worn(dev)
    D, R = N.Data(P, dev, more, device, nets), N.Data(N.at_rest(dev, P, None), dev, more, device, nets)
    OUT.mkdir(parents=True, exist_ok=True)
    say(f"{device}: {len(P)} people, {D.ok.sum()} readable readings of the stream, {R.ok.sum()} of {R.base[-1]} in the visits")
    for rep, f in jobs:
        if rep < 0:                                                   # the final networks
            tr, te = np.arange(len(P)), np.array([], int)
        else:
            tr, te, _ = N.fold_people(P, rep, f, FOLDS)
        start = M.Start([P[i] for i in tr], [P[i]["y"] for i in tr])
        y = {i: P[i]["y"] - start(P[i]) for i in np.r_[tr, te]}
        V, inner, final, home, choice, _ = N.whole(D, 100 if rep < 0 else rep, f, tr, te, y, device, say)
        rest = at_visits(R, tr, te, home, inner, final)
        name = "final" if rep < 0 else f"r{rep}_f{f}"
        np.savez_compressed(OUT / f"{name}.npz", train=tr, test=te, A=V.mean(1), visits=rest, choice=np.array(choice, float))
        if rep < 0:
            packs = [N.pack(g) for g in final]
            torch.save(packs, OUT / "final_networks.pt")
            again = torch.load(OUT / "final_networks.pt", map_location="cpu", weights_only=False)
            for seed, g in enumerate(final):
                a, b = g.tell(tr), N.unpack(again[seed], D, seed, device).tell(tr)
                assert (a[0] == b[0]).all() and np.abs(a[1] - b[1]).max() < 1e-3
            say("final networks saved, and after loading they give the same values")


if __name__ == "__main__":
    print(WHAT + "\n", flush=True)
    jobs = [(-1, 0)] + [(int(r), f) for r in os.environ.get("EXP2_REPEATS", "0,1").split(",") if r for f in range(FOLDS)]
    cards = len(glob.glob("/dev/nvidia[0-9]*")) if "EXP2_CPU" not in os.environ else 0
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
