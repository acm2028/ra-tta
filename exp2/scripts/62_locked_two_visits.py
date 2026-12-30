"""Experiment 2, main question 3: worn, without any own cuff reading. The two-visit group of Aurora-BP (two trained observers, people at rest), opened once.

EXP2_WHO=development (the default) is the rehearsal: the same script reads the study visits of the development people in the format of this group (see 60_rehearse_the_raw_data.py). The networks
have learned from these people, so the numbers mean nothing. EXP2_WHO=locked works only with the address of the public registration, the second yes, and the fingerprint of the networks."""
import glob
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.request
import warnings
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2final as Z  # noqa: E402
import exp2lib as X  # noqa: E402
import exp2method as M  # noqa: E402
import exp2net as N  # noqa: E402
import exp2raw as R  # noqa: E402
import exp2report as T  # noqa: E402

warnings.filterwarnings("ignore")
RULES = """MAIN QUESTION 3 (plan, sections 2, 6 and 11). "Yes" needs: the error of the person's average systolic pressure at rest, over all resting readings of both visits, is lower with the method
than with the simple guess (answers and time of day), with an interval below 0. The method gets no cuff reading of the person at any time.
THE DRAW: the coded numbers of all people in the table are sorted, the six people of the public sample are taken out, and numpy's default_rng(20261230) puts the others into random order. The
first 50 with at least three valid resting readings teach the place: start level, 14 numbers, start weights, range. All others with at least three are judged. Resting readings are all but those
after the exercise bike. The level of the interval (98.333, 97.5 or 95%) follows from Holm's correction over the three main questions."""
SAMPLE = """3e0306a530e642cc8ef1a351796739fd0400b80aa878a48ce08e4b72d19a9d67
9d0a2cf3d808e16806694b17acdf895d8f0e8bee51790267eb9b2404e8351042
a372c0d81bed63ff85472e05c81cf3722023e468318f7fdd033a528dbb69e4a4
a485d95aeca65b5298e453ad81da4fb7dc785da48fee04b92cbd9df1e5c9a854
b6cf9fef94d317c83815009835d4963e423cbaa67d9559dfc25b14e9f1d6a298
b88f15825ea2ec3704e6247847a974f67f188561b5cacc0abe2de380ed31dd67"""
WHO, T0, OUT = os.environ.get("EXP2_WHO", "development"), time.time(), Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_two_visits"))
TEACH = int(os.environ.get("EXP2_TEACH", 50))
CORES, RECORD = int(os.environ.get("EXP2_CORES", os.cpu_count())), "https://zenodo.org/records/19099166/files/"
one = lambda env, pat: os.environ.get(env) or next(iter(glob.glob(pat, recursive=True)), "")
say = lambda *a: print(f"[{time.time() - T0:4.0f} s]", *a, flush=True)
mark = lambda v: hashlib.sha256("\n".join(v).encode()).hexdigest()
agent = {"User-Agent": "research notebook (experiment 2)"}


def fetch(name, to):
    """One file of the public record, with its checksum. EXP2_LOCAL: a folder with artificial files, for tests."""
    if "EXP2_LOCAL" in os.environ:
        return shutil.copy(Path(os.environ["EXP2_LOCAL"]) / name, to)
    entry = [f for f in json.loads(urllib.request.urlopen(urllib.request.Request("https://zenodo.org/api/records/19099166", headers=agent), timeout=120).read())["files"] if f["key"] == name][0]
    for wait in (10, 60, 300, None):
        try:
            h = hashlib.md5()
            with urllib.request.urlopen(urllib.request.Request(f"{RECORD}{name}?download=1", headers=agent), timeout=300) as r, open(to, "wb") as f:
                while piece := r.read(1 << 22):
                    h.update(piece); f.write(piece)
            if "md5:" + h.hexdigest() == entry["checksum"]:
                return say(f"{name}: {Path(to).stat().st_size / 1e6:.0f} MB, checksum as in the record")
        except OSError:
            pass
        if wait is None:
            raise SystemExit(f"{name} could not be read")
        time.sleep(wait)


def networks_mark(packs):
    h = hashlib.sha256()
    for p in packs:
        for k in sorted(p["state"]):
            h.update(k.encode() + p["state"][k].numpy().tobytes())
    return h.hexdigest()


if __name__ == "__main__":
    print(RULES + "\n", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = Path(os.environ.get("EXP2_TMP", "/tmp/two_visits"))
    tmp.mkdir(parents=True, exist_ok=True)
    streams = one("EXP2_STREAMS", "/kaggle/input/**/reports/aurora_streams.json")
    sign = json.loads(Path(streams).read_text())["sign"] if streams else 1                                          # the same device as in the 24-hour group
    packs = X.torch.load(one("EXP2_FINAL", "/kaggle/input/**/exp2_change_final/final_networks.pt"), map_location="cpu", weights_only=False)
    print(f"final networks {networks_mark(packs)}")
    if WHO == "locked":
        Z.unlocked("Aurora-BP, two visits")
        if os.environ.get("EXP2_NETWORKS_SHA", "") != networks_mark(packs):
            raise SystemExit("the networks are not those of the registration")
        tsv, archive, answers = tmp / "measurements_auscultatory.tsv", tmp / "measurements_auscultatory.zip", tmp / "participants.tsv"
        for f in (tsv, answers, archive):
            fetch(f.name, f)
        archive, text = str(archive), answers.read_bytes()
    else:
        print("REHEARSAL on the study visits of the development people. They have taught the networks: every number below means nothing.\n", flush=True)
        dev = json.loads(Path(one("EXP2_SPLIT", "/kaggle/input/**/exp2_worn/split.json")).read_text())["development"]
        real = one("EXP2_ZIP", "/kaggle/input/**/measurements_oscillometric.zip") or one("EXP2_ZIP", "/kaggle/input/**/measurements_oscillometric")
        tsv = tmp / "measurements_auscultatory.tsv"
        call, archive = R.disguise(R.table(one("EXP2_TSV", "/kaggle/input/**/measurements_oscillometric.tsv"), dev), dev, tsv, real)
        if "EXP2_ANSWERS" in os.environ:
            text = Path(os.environ["EXP2_ANSWERS"]).read_bytes()
        else:
            fetch("participants.tsv", tmp / "participants.tsv")
            text = (tmp / "participants.tsv").read_bytes()
        lines = text.decode().splitlines()
        text = "\n".join([lines[0]] + [f"{call[v[0]]}\t{v[1]}" for v in (s.split("\t", 1) for s in lines[1:]) if v[0] in call]).encode()
        SAMPLE += "\n" + R.person_marks(tsv)[call[dev[0]]]              # one development person plays a person of the public sample

    # the draw
    everybody, marks = R.names_of(tsv), R.person_marks(tsv)
    known = {p for p in everybody if marks.get(p) in SAMPLE.split()}
    order = [p for p in np.random.default_rng(20261230).permutation(sorted(set(everybody) - known)).tolist()]
    tab = R.table(tsv, order)
    enough = tab[R.REST(tab.measurement)].groupby("pid").size()
    able = [p for p in order if enough.get(p, 0) >= 3]
    teach, judged = able[:TEACH], able[TEACH:]
    (OUT / "split.json").write_text(json.dumps({"drawn": order, "teach": teach, "judged": judged, "taken out (public sample)": sorted(known)}, indent=1))
    say(f"{len(everybody)} people in the table, {len(known)} of them in the public sample and taken out; {len(able)} with at least three valid resting readings: {len(teach)} teach, {len(judged)} are judged")
    print(f"sha256 of the drawn order {mark(order)}; of those who teach {mark(teach)}; of those who are judged {mark(judged)}", flush=True)

    # recordings, networks
    root = os.environ.get("EXP2_MODELS")
    models, who = [X.load(s, root) if root else X.load(s) for s in range(3)], teach + judged
    with get_context("fork").Pool(CORES) as pool:
        pulses = R.raw_windows(who, tab, archive, sign, pool)
    A, W = R.assemble(who, tab, pulses, models)
    told = R.answers(text, who)
    np.savez_compressed(OUT / "people.npz", **A, answers=told, answer_names=np.array(R.MORE), pid=np.array(who))
    np.savez_compressed(OUT / "windows.npz", **W)
    if WHO == "locked":
        shutil.rmtree(tmp)
    P = R.visits(A, told)
    D = N.Data(P, OUT / "people.npz", OUT / "windows.npz", "cpu", N.nets("cpu", root))
    each = np.full((3, D.base[-1], 2), np.nan)
    for s, p in enumerate(packs):
        r, v = N.unpack(p, D, s, "cpu").tell(range(len(P)))
        each[s, r] = v
    cut = lambda v: [v[a:b] for a, b in zip(D.base[:-1], D.base[1:])]
    V, n = cut(each.mean(0)), np.array([len(d["t"]) for d in P])
    say(f"resting readings per person: median {np.median(n):.0f}, {n.min()} to {n.max()}; with a readable pulse {np.mean(D.ok):.1%}; people with readings at visit 2: {sum((d['visit'] == 1).any() for d in P)}")

    # the 50 teach, then every estimate is stored before the first error is calculated
    k = len(teach)
    frozen = Z.settle("two visits", P[:k], V[:k], np.arange(k))
    print(f"frozen numbers of this group, learned from the {k}: {Z.write(OUT / 'frozen_two_visits.npz', frozen)}")
    F, Q, U = Z.Frozen(frozen), P[k:], V[k:]
    none = [F.run(d, v, np.zeros(len(d["t"]), bool)) for d, v in zip(Q, U)]
    np.savez_compressed(OUT / "estimates.npz", n=n[k:], estimate=np.concatenate([v[0] for v in none]), half=np.concatenate([v[1] for v in none]), guess=np.concatenate([F.guess(d) for d in Q]))
    print(f"every estimate is stored before the first error is calculated: {hashlib.sha256((OUT / 'estimates.npz').read_bytes()).hexdigest()}", flush=True)

    print(f"\nMAIN QUESTION 3, {len(Q)} people without any own cuff reading")
    main = [Z.no_reading(F, d, v) for d, v in zip(Q, U)]
    Z.answer_3(main, np.random.default_rng(20261230))

    # everything below supports the answer and has no rule
    boot, main = M.redraws(np.random.default_rng(20261230), len(Q)), np.array(main)
    print("\nThe three training runs one by one, error of the person's average: " + "; ".join(f"run {s + 1} {np.mean([Z.no_reading(F, d, v)[0] for d, v in zip(Q, cut(each[s])[k:])]):.2f}" for s in range(3)) + " mmHg")
    size = lambda e, d, f: np.abs(e - d["y"])[f].mean(0)
    lines = []

    def compare(name, rows):
        """rows: one dict per person, way -> (SBP, DBP); the difference from the method in brackets."""
        b = M.redraws(np.random.default_rng(20261230), len(rows))
        for j, bp in ((0, "SBP"), (1, "DBP")):
            v = {w: np.array([r[w][j] for r in rows]) for w in rows[0]}
            lines.append([name, bp, len(rows), *(f"{v[w].mean():.2f}" + ("" if w == T.METHOD else f" ({M.say(v[w] - v[T.METHOD], b)})") if w in v else "-" for w in (T.METHOD, T.KEPT, T.WAYS[4], T.GUESS))])

    compare("no own reading", [{T.METHOD: size(e[0], d, slice(None)), T.GUESS: size(F.guess(d), d, slice(None))} for d, e in zip(Q, none)])
    for m in (1, 3):
        rows = []
        for d, v in zip(Q, U):
            t = np.arange(len(d["t"]))
            if len(t) > m + 1:
                s = F.simple(d, t < m)
                rows.append({T.METHOD: size(F.run(d, v, t < m)[0], d, t >= m), T.KEPT: size(s[0], d, t >= m), T.WAYS[4]: size(s[3], d, t >= m), T.GUESS: size(F.guess(d), d, t >= m)})
        compare(f"the first {'one' if m == 1 else 'three'}, judged on the later ones of both visits", rows)
    old, inside = [v for v in (Z.day_old(d, v) for d, v in zip(Q, U)) if v], []
    rows = []
    for d, v, t in old:
        (est, half, _, show), s = F.run(d, v, t), F.simple(d, t)
        rows.append({T.METHOD: size(est, d, ~t), T.KEPT: size(s[0], d, ~t), T.WAYS[4]: size(s[3], d, ~t), T.GUESS: size(F.guess(d), d, ~t)})
        inside.append([*(np.abs(est - d["y"]) <= half)[~t].mean(0), show[~t].mean(), d["t"][1] - d["t"][0]])
    compare("one reading a day old (average of the first three), judged at visit 2", rows)
    print("\nMean error of single readings in mmHg, one value per person; in brackets: minus the method (95% interval)")
    T.table(["own readings", "", "people", T.METHOD, T.KEPT, T.WAYS[4], T.GUESS], lines)
    a = np.array(inside)
    print(f"One reading a day old ({np.median(a[:, 3]) / 60:.0f} hours, median): inside the 90% range SBP {a[:, 0].mean():.1%}, DBP {a[:, 1].mean():.1%}; a number is shown at {a[:, 2].mean():.0%} of the moments")
    lines = []
    for g, f in T.groups_of(np.array([d["answers"] for d in Q]), told[k:, R.MORE.index("skin tone (1 to 7)")]).items():
        i = np.flatnonzero(f)
        lines.append([g, len(i), f"{main[i, 0].mean():.2f}", f"{main[i, 2].mean():.2f}", M.say(main[i, 0] - main[i, 2], M.redraws(np.random.default_rng(1), len(i)))] if len(i) >= 20 else [g, T.few(len(i)), "too few people", "", ""])
    print("\nGroups of people, error of the person's average without an own reading (SBP): shown, without claims")
    T.table(["group", "people", T.METHOD, T.GUESS, "difference"], lines)
    say("DONE")
