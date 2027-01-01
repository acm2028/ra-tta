"""Experiment 2, AFTER THE ANSWERS, a description (not registered; planned in exp2/log.md, 1 January 2027, 23:39, as part C): how large is the model, and how long does one estimate take on one core of a
server processor? All values that go in are invented: only the time counts. No data of people are read."""
import glob
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2final as Z  # noqa: E402
import exp2lib as X  # noqa: E402

warnings.filterwarnings("ignore")
IN, TIMES = os.environ.get("EXP2_IN", "/kaggle/input"), 200
find = lambda pat: sorted(glob.glob(f"{IN}/**/{pat}", recursive=True))


def timed(f, times):
    took = []
    for _ in range(times + 5):
        a = time.perf_counter()
        f()
        took.append(time.perf_counter() - a)
    return 1000 * np.median(took[5:])


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("one core of:", next((v.split(":")[1].strip() for v in open("/proc/cpuinfo") if v.startswith("model name")), "unknown"))
    nets, rng = [X.load(s, IN) for s in range(3)], np.random.default_rng(1)
    count = lambda net: sum(v.numel() for v in net.parameters())
    body, head = count(nets[0][0]), count(nets[0][1])
    print(f"network: {body:,} weights up to the 128 features, {head:,} in the last layer; three training runs: {3 * (body + head):,} weights, {3 * (body + head) * 4 / 1e6:.1f} MB at 32 bits")
    s = np.arange(1250) / X.FS
    pulse = np.sin(2 * np.pi * 1.2 * s) + .4 * np.sin(2 * np.pi * 2.4 * s + 1) + .05 * rng.normal(size=1250)
    print(f"invented window: quality {X.ppg_quality(pulse):.2f}")
    x = torch.from_numpy(X.model_input(pulse[None], pulse[None])[0])

    def through():
        with torch.no_grad():
            for e, h, *_ in nets:
                h(e(x))

    a, b = timed(lambda: (X.model_input(pulse[None], pulse[None]), X.ppg_quality(pulse)), TIMES), timed(through, TIMES)
    print(f"one window of 10 seconds: filter and check {a:.1f} ms, three networks {b:.1f} ms")
    for place, file in (("intensive care", "exp2_boston_judged/frozen_boston.npz"), ("worn sensor", "exp2_frozen/frozen_worn.npz")):
        F = Z.Frozen(dict(np.load(find(file)[0])))
        for n in (10, 40):
            t, level = np.arange(n) * 30., 0. if F.level else 120.
            teach, y, m = np.arange(n) % 8 == 0, level + rng.normal(size=n) * 10, level + rng.normal(size=n) * 5
            c = timed(lambda: [F.models[j].run(t, y, m, teach) for j in (0, 1)], 30)
            print(f"personal model, {place}: SBP and DBP at all {n} moments of a person with {teach.sum()} own readings, calculated at once from the start: {c:.0f} ms")
    size = lambda m: np.size(m.mu) + np.size(m.pi) + m.th.numel()
    print(f"what the volunteers teach: {sum(size(m) for m in F.models)} numbers of the personal model (14 numbers, of them 2 averages that are stored a second time, and 120 starting weights for each pressure) and {2 * 6} of the range")
