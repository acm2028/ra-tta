"""Experiment 2, AFTER THE ANSWERS, exploratory (not registered; rules in exp2/log.md, 1 January 2027, 14:50): what the two comparison methods that change the network need in intensive care.

1 The inner features of the three frozen networks for every reading, for the method that learns the last layer again on the own readings (80_boston_rivals.py).
2 The whole network trained on the own readings of each patient, as in personal() of exp2net.py: after every own reading it starts again from the frozen network, whose output is scaled to the place,
  learns the differences between the own readings (the level is not its business) and speaks until the next own reading comes. Learning rate and number of steps are chosen on the people who teach.

It is done twice: taught by the 399 development patients and the 50 volunteers together, and by the 50 volunteers alone. Where there are two graphics cards, each takes every second person. The work can be
divided over several notebooks: EXP2_WHO_TEACHES=449 or 50, EXP2_PART=1/2 and 2/2 for shares of the judged people, EXP2_FEATURES=0 if another notebook makes the features. 80_boston_rivals.py puts the files together.
Nothing about the judged patients is printed."""
import glob
import os
import sys
import time
import warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2lib as X  # noqa: E402
import exp2method as M  # noqa: E402
import exp2net as N  # noqa: E402

warnings.filterwarnings("ignore")
torch, T0 = X.torch, time.time()
torch.set_num_threads(1)                                              # torch must not start threads of its own before the processes part: a child would wait for them for ever (this stopped the first trial)
IN, OUT = os.environ.get("EXP2_IN", "/kaggle/input"), Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_boston_networks"))
RATES, MARKS, EXTRA = N.TRIES_B, N.MARKS, (.5, 1, 2)                   # grids of the worn sensor: learning rate, steps, readings added
TEACH, CHUNK, MOST = 50, int(os.environ.get("EXP2_CHUNK", 48)), int(os.environ.get("EXP2_MOST", 10 ** 6))
ROOM = int(os.environ.get("EXP2_ROOM", 1200))                         # windows that are trained on at the same time; four times as many are only looked at
TASK = os.environ.get("EXP2_WHO_TEACHES", "449,50").split(",")
PART, PARTS = (int(v) for v in os.environ.get("EXP2_PART", "1/1").split("/"))
say = lambda *a: print(f"[{time.time() - T0:6.0f} s]", *a, flush=True)
find = lambda pat: sorted(glob.glob(f"{IN}/**/{pat}", recursive=True))


def people():
    """Development patients first, then the never-used ones in the drawn order, of whom the first 50 teach. Windows of all in one list."""
    P, x, reading, base = [], [], [], 0
    for who, files in (("used", find("exp2_boston_windows/used_*.npz")), ("locked", find("exp2_boston_windows/locked_*.npz"))):
        part = []
        for f in files:
            D = np.load(f)
            off, w = np.r_[0, np.cumsum(D["n"])], D["x"]
            first = np.searchsorted(D["reading"], off)                # windows of person i: first[i] to first[i + 1]
            for i, (a, b) in enumerate(zip(off[:-1], off[1:])):
                part.append({"who": who, "place": int(D["place"][i]), "t": D["t"][a:b].astype(float) - float(D["t"][a]), "y": D["y"][a:b].astype(float), "m": D["m"][a:b].astype(float), "x": w[first[i]:first[i + 1]],
                             "reading": D["reading"][first[i]:first[i + 1]] - a})
        part.sort(key=lambda d: d["place"])
        P += part[:MOST if who == "used" else MOST + TEACH]
    for d in P:
        d["m"] = d["m"].mean(1) if d["m"].ndim == 3 else d["m"]
        d["first"] = base
        x.append(d.pop("x")); reading.append(d.pop("reading") + base)
        base += len(d["t"])
    return P, np.concatenate(x), np.concatenate(reading), base


class Place:
    """What the people who teach say about a place: average pressure, average value of the network, slope of pressure on the value inside people, spread of pressure inside people."""

    def __init__(self, T):
        ok, self.people = [np.isfinite(d["m"][:, 0]) for d in T], len(T)
        self.level, self.mean = np.mean([d["y"].mean(0) for d in T], 0), np.mean([d["m"][k].mean(0) for d, k in zip(T, ok) if k.any()], 0)
        a = [(d["y"][k] - d["y"][k].mean(0), d["m"][k] - d["m"][k].mean(0)) for d, k in zip(T, ok) if k.sum() > 1]
        self.slope = sum((u * v).mean(0) for u, v in a) / sum((v ** 2).mean(0) for _, v in a)
        self.size = np.sqrt(np.mean(np.concatenate([d["y"] - d["y"].mean(0) for d in T]) ** 2, 0))


def stages(d):
    """After every own reading: which own readings are known, and which later judged moments use them."""
    teach, judge = M.schedule("Boston", d["t"])
    own = np.flatnonzero(teach)
    many = np.searchsorted(own, np.arange(len(teach)), side="left")
    return [(own[:n], np.flatnonzero((many == n) & judge)) for n in range(1, len(own) + 1) if ((many == n) & judge).any()]


def together(tasks):
    """Trainings that fit on the card at the same time: first and last number of each group."""
    many = lambda v: int(sum(first[k + 1] - first[k] for k in v))
    own, every = [many(t[1]) for t in tasks], [many(t[1]) + many(t[2]) for t in tasks]
    out, a = [], 0
    while a < len(tasks):
        b = a + 1
        while b < len(tasks) and b - a < CHUNK and (b + 1 - a) * max(own[a:b + 1]) <= ROOM and (b + 1 - a) * max(every[a:b + 1]) <= 4 * ROOM:
            b += 1
        out.append((a, b))
        a = b
    return out


def personal(who, place, rates, marks):
    """Values in mmHg of the personal network, changes only: now[c, reading] at the moment itself, told[c, reading] the sum over the readable own readings before it. Without two readable own readings there is
    nothing to train, and the values are those of the frozen network scaled to the place."""
    tries = [(lr, m) for lr in rates for m in marks]
    now, told, tasks = np.full((len(tries), total, 2), np.nan, np.float32), np.zeros((len(tries), total, 2), np.float32), []
    for i in who:
        d = P[i]
        v, ok = (d["m"] - place.mean) * place.slope, np.isfinite(d["m"][:, 0])
        for own, moments in stages(d):
            now[:, d["first"] + moments], told[:, d["first"] + moments] = v[moments], np.nansum(v[own], 0)
            o, q = own[ok[own]], moments[ok[moments]]
            if len(o) > 1:
                tasks.append((i, d["first"] + o, d["first"] + q, d["y"][o], d["first"] + moments))
    tasks.sort(key=lambda t: len(t[1]) * 1000 + len(t[2]))
    groups = together(tasks)
    sums = [np.zeros((len(tries), len(t[1]) + len(t[2]), 2)) for t in tasks]
    unit = torch.tensor(place.size, dtype=torch.float32, device=device)
    for s, (e, h, mu, sd) in enumerate(models):
        q0, s0 = N.split({k: v.detach() for k, v in e.state_dict().items() if "num_batches" not in k})
        w0 = (h.weight.detach().T * torch.tensor(sd * place.slope / place.size, dtype=torch.float32, device=device))
        level = torch.tensor(((h.bias.detach().cpu().numpy() * sd + mu) - place.mean) * place.slope / place.size, dtype=torch.float32, device=device)
        for g, (c, end) in enumerate(groups):
            C = tasks[c:end]

            def table(lists):
                """Windows of the readings of each person, filled up with zeros, and the matrix that averages them by reading."""
                w = [[np.arange(first[r], first[r + 1]) for r in v] for v in lists]
                n, r = max(sum(map(len, v)) for v in w), max(map(len, lists))
                x, B = torch.zeros(len(C), n, 1250, device=device), torch.zeros(len(C), r, n, device=device)
                for k, v in enumerate(w):
                    at = np.concatenate(v)
                    b = np.repeat(np.arange(len(v)), [len(u) for u in v])
                    x[k, :len(at)] = windows[torch.as_tensor(at)].to(device).float()
                    B[k, b, np.arange(len(at))] = torch.tensor(1 / np.bincount(b)[b], dtype=torch.float32, device=device)
                return x, B

            small, large = table([t[1] for t in C]), table([np.r_[t[1], t[2]] for t in C])
            mask, want = torch.zeros(len(C), small[1].shape[1], 1, device=device), torch.zeros(len(C), small[1].shape[1], 2, device=device)
            for k, t in enumerate(C):
                mask[k, :len(t[1])] = 1
                want[k, :len(t[1])] = torch.tensor((t[3] - place.level) / place.size, dtype=torch.float32, device=device)
            count = mask.sum(1, keepdim=True)
            stat = {k: v.expand(len(C), *v.shape).clone() for k, v in s0.items()}

            def value(q, t):
                return (t[1] @ N.network(q, stat, t[0])) @ q["w"] + level

            for a, lr in enumerate(rates):
                q = {k: v.expand(len(C), *v.shape).clone().requires_grad_(k != "proj.bias") for k, v in {**q0, "w": w0}.items()}                                   # proj.bias only shifts all values alike
                opt = torch.optim.Adam([v for v in q.values() if v.requires_grad], lr=lr)
                for step in range(1, max(marks) + 1):
                    rest = (want - value(q, small)) * mask
                    rest = (rest - rest.sum(1, keepdim=True) / count) * mask
                    opt.zero_grad(set_to_none=True)
                    ((rest ** 2).sum(1) / count[:, 0]).sum().backward()
                    opt.step()
                    if step in marks:
                        with torch.no_grad():
                            v = (value(q, large) * unit).cpu().numpy()
                        for k, t in enumerate(C):
                            n = len(t[1]) + len(t[2])
                            sums[c + k][a * len(marks) + list(marks).index(step)] += v[k, :n] / len(models)
            if g % 100 == 0:
                say(f"  taught by {place.people}: network {s + 1}, {end} of {len(tasks)} trainings")
    for (_, o, q, _, every), v in zip(tasks, sums):
        now[:, q] = v[:, len(o):]
        told[:, every] = v[:, :len(o)].sum(1)[:, None]
    return now, told, len(tasks)


def estimate(d, place, now, told, k):
    """Start level + value of the network now + average rest of the own readings, pulled to 0 as if k more readings had shown no rest. SBP and DBP."""
    a = d["first"]
    out, x, u = np.full((len(d["t"]), 2), np.nan), now[a:a + len(d["t"])], told[a:a + len(d["t"])]
    for own, moments in stages(d):
        rest = (d["y"][own] - place.level).sum(0) - u[moments]
        out[moments] = place.level + np.where(np.isfinite(x[moments]), x[moments], 0.) + rest / (len(own) + k)
    return out


def features():
    """The inner features, one average per reading, and the network's own value as a check of the whole chain."""
    Z = np.full((total, 3, models[0][1].in_features), np.nan, np.float32)
    with torch.no_grad():
        for s, (e, h, mu, sd) in enumerate(models):
            z = torch.cat([e(torch.stack([torch.zeros_like(v), v], 1)) for v in (w.to(device).float() for w in windows.split(4096))])
            n = torch.bincount(torch.as_tensor(reading, device=device), minlength=total)[:, None]
            Z[:, s] = (torch.zeros(total, z.shape[1], device=device).index_add_(0, torch.as_tensor(reading, device=device), z) / torch.where(n > 0, n, torch.nan)).cpu().numpy()
    W = np.stack([h.weight.detach().cpu().numpy().T * sd for _, h, _, sd in models])                                  # mmHg per unit of a feature
    b = np.stack([h.bias.detach().cpu().numpy() * sd + mu for _, h, mu, sd in models])
    value, m = np.mean([Z[:, s] @ W[s] + b[s] for s in range(3)], 0), np.concatenate([d["m"] for d in P])
    say(f"features done; the value from the features against the stored value of the network: largest difference {np.nanmax(np.abs(value - m)):.3f} mmHg, readings with a pulse {np.isfinite(m[:, 0]).mean():.1%}")
    assert (np.isfinite(value) == np.isfinite(m)).all() and np.nanmax(np.abs(value - m)) < .5
    return Z, W


def work(card, cards, meet):
    """One process for each graphics card. Every one takes its share of the people; they meet after the settings have been tried, so that all choose from the errors of everybody who teaches."""
    global device, models, windows
    device, windows = f"cuda:{card}" if CUDA else "cpu", torch.from_numpy(x)
    models = [(e.to(device), h.to(device), mu, sd) for e, h, mu, sd in (X.load(s, IN) for s in range(3))]
    share, tries = lambda who: who[card::cards], [(lr, k) for lr in RATES for k in MARKS]
    if card == 0 and os.environ.get("EXP2_FEATURES", "1") == "1":
        Z, W = features()
        np.savez(OUT / "part_features.npz", features=Z, W=W)
    for name in TASK:
        who = teachers[name]
        place = Place([P[i] for i in who])
        if card == 0:
            say(f"taught by {len(who)}: slope of pressure on the network's value inside people, SBP {place.slope[0]:.2f}, DBP {place.slope[1]:.2f}; spread of pressure inside people {place.size[0]:.1f} and {place.size[1]:.1f} mmHg")
        now, told, n = personal(share(who), place, RATES, MARKS)
        say(f"{device}, taught by {len(who)}: {n} trainings for its share of the people who teach, each with {len(RATES)} learning rates")
        err = []
        for i in share(who):
            judge = M.schedule("Boston", P[i]["t"])[1]
            if judge.any():
                err.append([[np.abs(estimate(P[i], place, now[c], told[c], k)[:, 0] - P[i]["y"][:, 0])[judge].mean() for k in EXTRA] for c in range(len(tries))])
        np.savez(OUT / f"tried_{name}_{card}.npz", err=np.array(err))                                                      # people, learning rate and steps, readings added
        meet()
        e = np.concatenate([np.load(f)["err"] for f in sorted(OUT.glob(f"tried_{name}_*.npz"))])
        mean = e.mean(0)
        c, a = np.unravel_index(mean.argmin(), mean.shape)
        k = EXTRA[a]
        if card == 0:
            say(f"taught by {len(who)}: SBP error on the schedule, {len(e)} people who teach: " + "; ".join(f"{tries[u][0]:g}, {tries[u][1]} steps, {q} added {mean[u, v]:.2f}" for u in range(len(tries)) for v, q in enumerate(EXTRA)))
            say(f"taught by {len(who)}: CHOSEN: learning rate {tries[c][0]:g}, {tries[c][1]} steps, {k} readings added")
        mine = share(judged)
        now, told, n = personal(mine, place, [tries[c][0]], [tries[c][1]])
        say(f"{device}, taught by {len(who)}: {n} trainings for its share of the judged people")
        np.savez(OUT / f"part_{name}_{card}.npz", people=np.array(mine), estimate=np.concatenate([estimate(P[i], place, now[0], told[0], k) for i in mine]).astype(np.float32), chosen=np.array([tries[c][0], tries[c][1], k]))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    CUDA = "EXP2_CPU" not in os.environ and len(glob.glob("/dev/nvidia[0-9]*"))                                       # counted without waking them, so that each process can open its own
    cards = CUDA or int(os.environ.get("EXP2_CPU") or 1)              # EXP2_CPU=2: two processes without a card, for a test
    P, x, reading, total = people()
    first = np.searchsorted(reading, np.arange(total + 1))
    used, new = [i for i, d in enumerate(P) if d["who"] == "used"], [i for i, d in enumerate(P) if d["who"] == "locked"]
    teachers, judged = {"449": used + new[:TEACH], "50": new[:TEACH]}, new[TEACH:][PART - 1::PARTS]
    say(f"{cards} process(es) on {'graphics cards' if CUDA else 'the processor'}: {len(used)} development patients, {TEACH} volunteers, {len(new) - TEACH} judged patients, {len(judged)} of them here; {total} readings, {len(x)} windows")
    if cards > 1:
        meet = get_context("fork").Barrier(cards)
        many = [get_context("fork").Process(target=work, args=(c, cards, meet.wait)) for c in range(cards)]
        for v in many:
            v.start()
        while any(v.is_alive() for v in many):
            time.sleep(5)
            if any(v.exitcode for v in many):
                for v in many:
                    v.terminate()
                raise SystemExit("one of the cards stopped")
    else:
        work(0, 1, lambda: None)
    parts, save = sorted(OUT.glob("part_*.npz")) + sorted(OUT.glob("tried_*.npz")), {}
    for name in TASK:                                                 # all judged people in their order; people of another notebook's share stay empty
        out = {i: np.full((len(P[i]["t"]), 2), np.nan, np.float32) for i in new[TEACH:]}
        for f in sorted(OUT.glob(f"part_{name}_*.npz")):
            D = np.load(f)
            cut = np.cumsum([len(P[i]["t"]) for i in D["people"]])[:-1]
            out |= dict(zip(D["people"].tolist(), np.split(D["estimate"], cut)))
            save[f"chosen_{name}"] = D["chosen"]
        save[f"network_{name}"] = np.concatenate([out[i] for i in new[TEACH:]])
    if (OUT / "part_features.npz").exists():
        save |= dict(np.load(OUT / "part_features.npz"))
    at = {"n": np.array([len(d["t"]) for d in P]), "used": np.array([d["who"] == "used" for d in P]), "place": np.array([d["place"] for d in P])}
    np.savez_compressed(OUT / "networks.npz", **at, **{k: np.concatenate([d[k] for d in P]) for k in ("t", "y", "m")}, **save)
    for f in parts:
        f.unlink()
    say("DONE")
