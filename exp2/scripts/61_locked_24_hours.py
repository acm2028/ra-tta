"""Experiment 2, main question 2: worn in daily life, with cuff readings. The 348 locked people of the 24-hour group of Aurora-BP, opened once.

EXP2_WHO=development (the default) is the rehearsal: the same script reads the 200 development people, who taught everything, so its numbers are too good and mean nothing. EXP2_WHO=locked works
only with the address of the public registration, the second yes, and the two fingerprints that stand in the registration."""
import glob
import hashlib
import json
import os
import sys
import time
import urllib.request
import warnings
from pathlib import Path

import numpy as np

sys.path[:0] = [os.environ.get("EXP2_LIB") or str(Path(glob.glob("/kaggle/input/**/exp2_code/exp2lib.py", recursive=True)[0]).parent), "/tmp/exp2_method"]
import exp2final as Z  # noqa: E402
import exp2lib as X  # noqa: E402
import exp2method as M  # noqa: E402
import exp2net as N  # noqa: E402
import exp2raw as R  # noqa: E402
import exp2report as T  # noqa: E402

warnings.filterwarnings("ignore")
RULES = """MAIN QUESTION 2 (plan, sections 2, 6 and 11). "Yes" needs all three, systolic, one value per person:
1 a lower error than the best simple rule, 'own average and time of day', with an interval below 0;
2 an error at least 0.5 mmHg lower than with the last reading kept, with an interval below 0;
3 people who get more than 2 mmHg worse than with the last reading kept: at most 5 points more than chance alone would give.
Judged are all people with at least 8 valid readings in daily life. The level of the interval (98.333, 97.5 or 95%) follows from Holm's correction over the three main questions."""
WHO, T0, OUT = os.environ.get("EXP2_WHO", "development"), time.time(), Path(os.environ.get("EXP2_OUT", "/kaggle/working/exp2_24_hours"))
one = lambda env, pat: os.environ.get(env) or next(iter(glob.glob(pat, recursive=True)), "")
say = lambda *a: print(f"[{time.time() - T0:4.0f} s]", *a, flush=True)
mark = lambda v: hashlib.sha256("\n".join(v).encode()).hexdigest()


def networks_mark(packs):
    """The fingerprint of the final networks, as 51_freeze.py calculates it."""
    h = hashlib.sha256()
    for p in packs:
        for k in sorted(p["state"]):
            h.update(k.encode() + p["state"][k].numpy().tobytes())
    return h.hexdigest()


if __name__ == "__main__":
    print(RULES + "\n", flush=True)
    if WHO == "locked":
        Z.unlocked("Aurora-BP, 24 hours, locked people")
    else:
        print("REHEARSAL on the development people. They have taught the networks and the frozen numbers: every number below is too good and means nothing.\n", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    split = json.loads(Path(one("EXP2_SPLIT", "/kaggle/input/**/exp2_worn/split.json")).read_text())
    who, frozen = split[WHO], one("EXP2_FROZEN", "/kaggle/input/**/exp2_frozen/frozen_worn.npz")
    if mark(who) != split["sha256"][f"{WHO}, drawn order"]:
        raise SystemExit("the list of people is not the one that was drawn")
    packs = X.torch.load(one("EXP2_FINAL", "/kaggle/input/**/exp2_change_final/final_networks.pt"), map_location="cpu", weights_only=False)
    given = os.environ.get("EXP2_FROZEN_SHA", ""), os.environ.get("EXP2_NETWORKS_SHA", "")
    found = Z.fingerprint(Z.read(frozen)), networks_mark(packs)
    if WHO == "locked" and given != found:
        raise SystemExit("the frozen numbers or the networks are not those of the registration")
    F = Z.Frozen(Z.read(frozen))
    print(f"people: {len(who)}, list {mark(who)}\nfrozen numbers {found[0]}\nfinal networks {found[1]}", flush=True)

    # the files, read as for the development people
    root = os.environ.get("EXP2_MODELS")
    models = [X.load(s, root) if root else X.load(s) for s in range(3)]
    base = Path(os.environ.get("EXP2_NPZ") or str(Path(glob.glob("/kaggle/input/**/ratta_work/aurora/o*.npz", recursive=True)[0]).parent))
    tab = R.table(one("EXP2_TSV", "/kaggle/input/**/measurements_oscillometric.tsv"), who)
    A, W = R.assemble(who, tab, {p: R.saved_windows(p, tab, base / f"{p}.npz") if (base / f"{p}.npz").exists() else (np.zeros((0, 1250), np.float16), np.zeros(0, int), np.zeros(0, int)) for p in who}, models)
    if "EXP2_ANSWERS" in os.environ:
        raw = Path(os.environ["EXP2_ANSWERS"]).read_bytes()
    else:
        raw = urllib.request.urlopen(urllib.request.Request("https://zenodo.org/records/19099166/files/participants.tsv?download=1", headers={"User-Agent": "research notebook (experiment 2)"}), timeout=120).read()
    told = R.answers(raw, who)
    del raw
    np.savez_compressed(OUT / "people.npz", **A, answers=told, answer_names=np.array(R.MORE), pid=np.array(who))
    np.savez_compressed(OUT / "windows.npz", **W)
    P = M.worn(OUT / "people.npz")
    D = N.Data(P, OUT / "people.npz", OUT / "windows.npz", "cpu", N.nets("cpu", root))
    each = np.full((3, D.base[-1], 2), np.nan)
    for s, p in enumerate(packs):
        r, v = N.unpack(p, D, s, "cpu").tell(range(len(P)))
        each[s, r] = v
    cut = lambda v: [v[a:b] for a, b in zip(D.base[:-1], D.base[1:])]
    values, judged = cut(each.mean(0)), [i for i, d in enumerate(P) if d["home"].sum() >= 8]
    n = np.array([d["home"].sum() for d in P])
    say(f"{len(who)} people, {len(P)} with a stream, {len(judged)} with at least 8 valid readings in daily life (they are judged); readings in daily life {n.sum()}, per judged person median {np.median(n[judged]):.0f}; with a readable pulse {np.mean(np.isfinite(np.concatenate(values)[:, 0])):.1%}")

    # first the schedule and every estimate are stored, then the errors are calculated
    Q, V = [P[i] for i in judged], [values[i] for i in judged]
    plans = {c: [M.schedule("Aurora-BP", d["t"], d["clock"], d["home"], k) for d in Q] for c, k in T.CASES.items()}
    print("fingerprint of the teaching and judging readings: " + "; ".join(f"{c} {M.fingerprint(v)}" for c, v in plans.items()))
    stored = {c: [F.run(d, v, teach) for d, v, (teach, _) in zip(Q, V, plans[c])] for c in T.CASES}
    np.savez_compressed(OUT / "estimates.npz", person=np.repeat(judged, [len(d["t"]) for d in Q]), **{f"{c}, {name}": np.concatenate([s[k] for s in v]) for c, v in stored.items() for k, name in enumerate(("estimate", "half width", "own readings", "shown"))})
    print(f"every estimate is stored before the first error is calculated: {hashlib.sha256((OUT / 'estimates.npz').read_bytes()).hexdigest()}", flush=True)

    rows = []
    for d, (teach, judge), (est, half, _, show) in zip(Q, plans["schedule"], stored["schedule"]):
        simple = F.simple(d, teach)
        rows.append({"m": Z.person_errors(est, d["y"], judge), "r": np.array([Z.person_errors(v, d["y"], judge) for v in simple]), "d": (np.abs(est - d["y"]) - np.abs(simple[0] - d["y"]))[judge]})
    print(f"\nMAIN QUESTION 2, {len(rows)} people")
    Z.answers(rows, Z.BEST["Aurora-BP"], np.random.default_rng(20261230))

    # everything below supports the answer and has no rule
    table = T.moments(F, Q, V, "Aurora-BP")
    table.to_csv(OUT / "moments.csv.gz", index=False)
    T.report(table, list(T.CASES), Z.BEST["Aurora-BP"], groups=T.groups_of(np.array([d["answers"] for d in Q]), told[[d["id"] for d in Q], R.MORE.index("skin tone (1 to 7)")]))
    print("\nThe three training runs one by one, SBP on the schedule: " + "; ".join(
        f"run {s + 1} {np.mean([Z.person_errors(F.run(d, v, teach)[0], d['y'], judge)[0] for d, v, (teach, judge) in zip(Q, [cut(each[s])[i] for i in judged], plans['schedule'])]):.2f}" for s in range(3)) + " mmHg")
    nothing = [np.full_like(v, np.nan) for v in V]
    print(f"The same method without the pulse signal: {np.mean([Z.person_errors(F.run(d, v, teach)[0], d['y'], judge)[0] for d, v, (teach, judge) in zip(Q, nothing, plans['schedule'])]):.2f} mmHg")
    say("DONE")
