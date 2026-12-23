"""Exploratory: does harm follow how far a patient's BP is from the source's average, at either end?

Formed on 2026-12-23 after S1b, seed 0: with one setting harm sat at both ends of the BP range, so the
one-direction hypothesis of script 17 is too narrow. Idea tested here: aligning one patient with the
average source patient removes what is particular to that patient, so the spread of the predicted
levels between patients shrinks and patients far from the average are harmed. The development patients
suggested the idea, so they cannot confirm it; the patients kept apart have to.

Scores for harm (SBP or DBP MAE more than h worse), per patient:
  distance   |true mean - source mean|           needs the true BP: explains, cannot be used
  direction  true mean, in the direction of the mean shift (script 17's hypothesis)
  unusual    |frozen mean prediction - source mean|   label-free
  moved      |adapted - frozen mean prediction|       label-free

    python scripts/19_who_is_harmed.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ratta.config import load_config, work_path  # noqa: E402
from ratta.verify import auroc  # noqa: E402

SCORES = ("distance", "direction", "unusual", "moved")
NAMES = {"mimic": "S1a: ICU model on surgery patients", "opposite": "S1b: surgery model on ICU patients", "vitaldb": "Same source: surgery model on surgery patients"}


def patients(W, tag, seed):
    """[(true, {name: predictions})] over the scored windows of every patient."""
    if tag == "opposite":
        f = W / "tta" / f"predictions_opposite_seed{seed}.npz"
        if not f.exists():
            return []
        z = dict(np.load(f))
        s = z.pop("subject")
        y = z.pop("y")
        return [(y[s == u], {k: v[s == u] for k, v in z.items()}) for u in np.unique(s)]
    out = []
    for f in sorted((W / "tta").glob(f"predictions_{tag}_seed{seed}_*.npz")):
        d = np.load(W / "streams" / f"{f.stem.split('_')[-1]}.npz")
        ok = (d["level"] >= 1) & np.isfinite(d["y"]).all(1)
        out.append((d["y"][ok], {k: v[ok] for k, v in np.load(f).items()}))
    return out


def analyse(P, name, j, mu, cfg, n_boot=2000):
    m = lambda g: np.array([g(y, p) for y, p in P])
    y, f, a = m(lambda y, p: y[:, j].mean()), m(lambda y, p: p["frozen"][:, j].mean()), m(lambda y, p: p[name][:, j].mean())
    c = m(lambda y, p: np.abs(p[name][:, j] - y[:, j]).mean() - np.abs(p["frozen"][:, j] - y[:, j]).mean())
    bad, s = c > cfg.harm.h_mmhg, np.sign((a - f).mean())
    X = {"distance": np.abs(y - mu), "direction": -s * y, "unusual": np.abs(f - mu), "moved": np.abs(a - f)}
    q = np.quantile(X["distance"], [1 / 3, 2 / 3])
    r = {"harmed": int(bad.sum()), "patients": len(y), "sd_true": float(y.std()), "sd_frozen": float(f.std()), "sd_adapted": float(a.std()),
         "r_true_frozen": float(np.corrcoef(y, f)[0, 1]), "r_true_adapted": float(np.corrcoef(y, a)[0, 1]) if a.std() > 0 else None,
         "harmed_low_high": [int((bad & (y < mu)).sum()), int((bad & (y >= mu)).sum())], "patients_low_high": [int((y < mu).sum()), int((y >= mu).sum())],
         "thirds_of_distance_mmhg": q.tolist(),
         "harmed_by_third_of_distance": [f"{int((bad & w).sum())}/{int(w.sum())}" for w in (X["distance"] <= q[0], (X["distance"] > q[0]) & (X["distance"] <= q[1]), X["distance"] > q[1])],
         # harm needs the truth and the source average on opposite sides of the frozen prediction, if the pull is toward the average
         "harmed_when_average_is_on_the_other_side": f"{int((bad & ((y - f) * (mu - f) < 0)).sum())}/{int(((y - f) * (mu - f) < 0).sum())}",
         "harmed_otherwise": f"{int((bad & ((y - f) * (mu - f) >= 0)).sum())}/{int(((y - f) * (mu - f) >= 0).sum())}"}
    if min(bad.sum(), (~bad).sum()) >= cfg.direction.min_harmed:
        i = np.random.default_rng(cfg.seed).integers(0, len(y), (n_boot, len(y)))
        i = [k for k in i if 0 < bad[k].sum() < len(y)]
        r["auroc"] = {n: [auroc(x, bad), *np.percentile([auroc(x[k], bad[k]) for k in i], [2.5, 97.5]).tolist()] for n, x in X.items()}
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_config(a.config)
    W, out = Path(cfg.paths.work_dir), {}
    md = ["# Who is harmed? Exploratory, development patients", "", "Distance = |true mean - source mean|. AUROC (95% patient interval) only with at least "
          f"{cfg.direction.min_harmed} harmed.", ""]
    for tag, title in NAMES.items():
        rows = []
        for seed in cfg.train.seeds:
            P = patients(W, tag, seed)
            if not P:
                continue
            J = json.loads((W / "reports" / f"{'opposite' if tag == 'opposite' else 'phase5'}_seed{seed}.json").read_text())
            M = (J if tag == "opposite" else J[tag])["methods"]
            for name in (k for k in P[0][1] if k != "frozen" and not k.endswith("_original")):
                for j, o in enumerate(("sbp", "dbp")):
                    r = analyse(P, name, j, next(iter(M.values()))["best"]["direction"][o]["source_mean"], cfg)
                    out[f"{tag}/{seed}/{name}/{o}"] = r
                    g = lambda n: "{:.2f} ({:.2f}-{:.2f})".format(*r["auroc"][n]) if "auroc" in r else "-"
                    rows.append(f"| {name} | {seed} | {o.upper()} | {r['harmed']}/{r['patients']} | {r['harmed_low_high'][0]}/{r['patients_low_high'][0]}, {r['harmed_low_high'][1]}/{r['patients_low_high'][1]} | "
                                f"{', '.join(r['harmed_by_third_of_distance'])} | {r['harmed_when_average_is_on_the_other_side']}, {r['harmed_otherwise']} | {r['sd_true']:.1f}, {r['sd_frozen']:.1f}, {r['sd_adapted']:.1f} | "
                                f"{r['r_true_frozen']:.2f}, " + ("-" if r["r_true_adapted"] is None else f"{r['r_true_adapted']:.2f}") + " | " + " | ".join(g(n) for n in SCORES) + " |")
        if rows:
            md += [f"## {title}", "", "| Method and setting | seed | output | harmed | harmed below / above the source average | harmed by third of distance, near to far | "
                   "harmed if the average lies on the other side of the prediction than the truth, otherwise | SD between patients: true, frozen, adapted | r with the true mean: frozen, adapted | "
                   + " | ".join(f"AUROC {n}" for n in SCORES) + " |", "|" + "---|" * (9 + len(SCORES)), *rows, ""]
    work_path(cfg, "reports", "who_is_harmed.json").write_text(json.dumps(out, indent=1))
    work_path(cfg, "reports", "who_is_harmed.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
