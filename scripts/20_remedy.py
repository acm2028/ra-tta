"""Can the harm be avoided? Three ways, on development patients only (rules fixed 2026-12-24 before any result).

Every method is scored on the same windows: those after the patient's first scheduled update.

no reading   frozen; patient_b, patient_a   the updates that harm (one patient at a time)
hospital     hospital_b, hospital_a         the same loss on batches that mix many other patients of the new hospital
             hospital_mean                  a constant: the hospital's mean prediction becomes the source mean
             hospital_known                 a constant: it becomes the hospital's true mean BP (one number per hospital)
one reading  cuff_hold                      the reading itself, never changed (the bar every model has to pass)
             cuff_frozen                    reading + change predicted by the frozen model
             cuff_patient_b, cuff_patient_a, cuff_hospital_b   reading + change predicted by the updated model
             *_noisy                        with a random cuff error

Hospital-level numbers use cross-fitting: a patient's own fold is left out. The reading is always
subtracted at the model in force, so an update cannot move the level.

    python scripts/20_remedy.py --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from importlib import util
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ratta.config import load_config, work_path  # noqa: E402
from ratta.data.split import load_split  # noqa: E402
from ratta.tta import Adapter, run_stream  # noqa: E402

SCEN = {"s1a": ("mimic", "surgery", "S1a: ICU model on surgery patients"), "s1b": ("vitaldb", "icu", "S1b: surgery model on ICU patients"),
        "same": ("vitaldb", "surgery", "Same hospital: surgery model on surgery patients")}
ORDER = ("frozen", "patient_b", "patient_a", "hospital_b", "hospital_a", "hospital_mean", "hospital_known", "cuff_hold", "cuff_frozen", "cuff_patient_b", "cuff_patient_a",
         "cuff_hospital_b", "cuff_hold_noisy", "cuff_frozen_noisy")


def load(name):
    s = util.spec_from_file_location("r" + name[:2], Path(__file__).with_name(name))
    m = util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def usable_patients(D, n_ref):
    out = {}
    for c, d in D.items():
        i = np.flatnonzero(d["ok"])
        ref, e = i[i < d["first"]][-n_ref:], i[i >= d["first"]]
        if len(ref) == n_ref and len(e) >= 30:
            out[c] = {**d, "ref": ref, "eval": e}
    return out


def predictions(model, k, D, cfg, scen, seed):
    """{method: {patient: predictions}}, hospital-level methods once per number of steps."""
    R, dev = cfg.remedy, model.y_mean.device
    to_bp = lambda h: (model.head(h) * model.y_sd + model.y_mean).cpu().numpy()
    with torch.no_grad():
        Z = {c: torch.cat([model.encoder(d["x"][i:i + 2048]) for i in range(0, len(d["x"]), 2048)]) for c, d in D.items()}
        F = {c: to_bp(model.adapter(Z[c])) for c in D}
        source_mean = to_bp(k["ssa"]["mean"].to(dev)[None])[0]
    out = {"frozen": F}
    y_ref = {c: d["y"][d["ref"]].mean(0) for c, d in D.items()}
    noise = np.random.default_rng(cfg.seed + 7).normal(0, R.cuff_noise_sd, (len(D), 2))            # the same error for every seed
    anchored = lambda P, at: {c: P[c] - at[c] + y_ref[c] for c in D}
    at_F = {c: F[c][d["ref"]].mean(0) for c, d in D.items()}
    out["cuff_hold"] = {c: np.tile(y_ref[c], (len(F[c]), 1)) for c in D}
    out["cuff_frozen"] = anchored(F, at_F)
    for m in ("cuff_hold", "cuff_frozen"):
        out[f"{m}_noisy"] = {c: out[m][c] + noise[i] for i, c in enumerate(D)}
    for m, s in R.patient[scen].items():
        r = {c: run_stream(model, k["ssa"], d["x"], d["sch"], m, s["lr"], s["steps"], s["var_frac"], seed=seed, z=Z[c], probe=torch.as_tensor(d["ref"], device=dev)) for c, d in D.items()}
        out[f"patient_{m[-1]}"] = {c: q[0] for c, q in r.items()}
        out[f"cuff_patient_{m[-1]}"] = anchored(out[f"patient_{m[-1]}"], {c: q[2] for c, q in r.items()})
    ids = list(D)
    fold = np.random.default_rng(cfg.seed).permutation(len(ids)) % min(R.folds, len(ids))
    pick = {}
    for c, d in D.items():
        i = np.flatnonzero(d["clean"])
        pick[c] = torch.as_tensor(i[np.linspace(0, len(i) - 1, min(len(i), R.windows_per_patient)).round().astype(int)], device=dev)
    for f in np.unique(fold):
        mine, others = [ids[i] for i in np.flatnonzero(fold == f)], [ids[i] for i in np.flatnonzero(fold != f)]
        assert not set(mine) & set(others)
        mean_pred = np.mean([F[c][pick[c].cpu().numpy()].mean(0) for c in others], 0)
        true_mean = np.mean([D[c]["y"][D[c]["ok"]].mean(0) for c in others], 0)
        for c in mine:
            out.setdefault("hospital_mean", {})[c] = F[c] + (source_mean - mean_pred)
            out.setdefault("hospital_known", {})[c] = F[c] + (true_mean - mean_pred)
        X = torch.cat([D[c]["x"][pick[c]] for c in others])
        Zc = torch.cat([Z[c][pick[c]] for c in others])
        for m, s in R.hospital.items():
            for n in s["steps"]:
                A = Adapter(model, k["ssa"], m, s["lr"], n, s["var_frac"], seed=seed)
                A.update_cohort(X, Zc, n, cfg.tta.batch, seed + 1)
                for c in mine:
                    P = np.concatenate([A.predict(D[c]["x"][i:i + 2048], Z[c][i:i + 2048]) for i in range(0, len(F[c]), 2048)])
                    out.setdefault(f"hospital_{m[-1]}@{n}", {})[c] = P
                    if m == "ssa_b":
                        out.setdefault(f"cuff_hospital_b@{n}", {})[c] = P - P[D[c]["ref"]].mean(0) + y_ref[c]
    return out


def score(D, preds, seed):
    rows = []
    for m, P in preds.items():
        for c, d in D.items():
            e, r = d["eval"], {"method": m, "patient": c, "seed": seed}
            for j, o in enumerate(("sbp", "dbp")):
                q = P[c][e, j] - d["y"][e, j]
                r[f"{o}_mae"], r[f"{o}_level"], r[f"{o}_tracking"] = np.abs(q).mean(), abs(q.mean()), np.abs(q - q.mean()).mean()
            rows.append(r)
    return pd.DataFrame(rows)


def summary(T, cfg, scen):
    """Per patient the error is averaged over the seeds first (the rule of the final test)."""
    h, R = cfg.harm.h_mmhg, cfg.remedy
    rng = np.random.default_rng(cfg.seed)
    M = T.groupby(["method", "patient"])[[f"{o}_{q}" for o in ("sbp", "dbp") for q in ("mae", "level", "tracking")]].mean()
    n = M.loc["frozen"].shape[0]
    boot = rng.integers(0, n, (5000, n))
    ci = lambda v: [float(q) for q in np.percentile(np.asarray(v, float)[boot].mean(1), [2.5, 97.5])]
    both = lambda m: M.loc[m].sbp_mae + M.loc[m].dbp_mae
    chosen = {}
    for f in ("hospital_b", "hospital_a"):                          # one number of steps for all seeds
        c = {m: both(m).mean() for m in M.index.levels[0] if m.startswith(f + "@")}
        chosen[f] = min(c, key=c.get)
    name = {**{m: m for m in ORDER}, **chosen, "cuff_hospital_b": chosen["hospital_b"].replace("hospital", "cuff_hospital")}
    F, out = M.loc["frozen"], {"patients": n, "chosen": chosen, "tried": {m: float(both(m).mean() - both("frozen").mean()) for m in M.index.levels[0] if "@" in m}, "methods": {}}
    worse = lambda m, base: ((M.loc[name[m]][["sbp_mae", "dbp_mae"]] - M.loc[name[base]][["sbp_mae", "dbp_mae"]]) > h).any(axis=1).values
    for m in ORDER:
        Q = M.loc[name[m]]
        bad, good = worse(m, "frozen"), worse("frozen", m)
        r = {"harmed": int(bad.sum()), "improved": int(good.sum()), "harmed_ci": ci(bad)}
        for o in ("sbp", "dbp"):
            r[o] = {"mae": float(Q[f"{o}_mae"].mean()), "level": float(Q[f"{o}_level"].mean()), "tracking": float(Q[f"{o}_tracking"].mean()),
                    "change": float((Q[f"{o}_mae"] - F[f"{o}_mae"]).mean()), "change_ci": ci(Q[f"{o}_mae"] - F[f"{o}_mae"])}
        out["methods"][m] = r

    def against(m, base):
        d, w = both(name[m]) - both(name[base]), worse(m, base)
        return {"error_difference": float(d.mean()), "error_difference_ci": ci(d), "worse": int(w.sum()), "better": int(worse(base, m).sum())}

    out["rules"] = {}
    for f in ("b", "a"):
        a, b = worse(f"hospital_{f}", "frozen").astype(float), worse(f"patient_{f}", "frozen").astype(float)
        q = {"harmed_hospital": int(a.sum()), "harmed_patient": int(b.sum()), "difference_ci": ci(a - b), **against(f"hospital_{f}", f"patient_{f}")}
        q["works"] = bool(q["difference_ci"][1] < 0 and q["error_difference"] <= R.max_extra_error)
        out["rules"][f"hospital_{f} instead of patient_{f}"] = q
    q = {**against("cuff_frozen", "frozen"), "harmed_share": out["methods"]["cuff_frozen"]["harmed"] / n}
    q["works"] = bool(q["error_difference_ci"][1] < 0 and q["harmed_share"] < R.max_harmed)
    out["rules"]["one reading (cuff_frozen against frozen)"] = q
    q = against("cuff_frozen", "cuff_hold")
    out["rules"]["the model adds to the reading (cuff_frozen against cuff_hold)"] = {**q, "works": bool(q["error_difference_ci"][1] < 0)}
    for f in ("patient_b", "patient_a", "hospital_b"):
        q = against(f"cuff_{f}", "cuff_frozen")
        out["rules"][f"updating after a reading ({f} against cuff_frozen)"] = {**q, "works": bool(q["error_difference_ci"][1] < 0)}
    return out


def table(title, s):
    n = s["patients"]
    md = [f"## {title} ({n} patients)", "", "Steps chosen: " + ", ".join(f"{a} {b.split('@')[1]}" for a, b in s["chosen"].items()) + ". Tried (change in SBP + DBP MAE): "
          + ", ".join(f"{a} {b:+.2f}" for a, b in s["tried"].items() if a.startswith("hospital")), "",
          "| Method | SBP MAE | DBP MAE | SBP change (95% CI) | DBP change (95% CI) | harmed | improved | SBP level error | SBP tracking error |", "|" + "---|" * 9]
    for m, r in s["methods"].items():
        f = lambda o: f"{r[o]['change']:+.2f} ({r[o]['change_ci'][0]:+.2f} to {r[o]['change_ci'][1]:+.2f})"
        md.append(f"| {m} | {r['sbp']['mae']:.2f} | {r['dbp']['mae']:.2f} | {f('sbp')} | {f('dbp')} | {r['harmed']} ({r['harmed'] / n:.0%}) | {r['improved']} ({r['improved'] / n:.0%}) | "
                  f"{r['sbp']['level']:.2f} | {r['sbp']['tracking']:.2f} |")
    md += ["", "| Rule | SBP + DBP error difference (95% CI) | patients worse / better | holds |", "|---|---|---|---|"]
    for k, q in s["rules"].items():
        x = f"; harmed {q['harmed_hospital']} against {q['harmed_patient']}, 95% CI of the difference {q['difference_ci'][0]:+.1%} to {q['difference_ci'][1]:+.1%}" if "harmed_hospital" in q else ""
        md.append(f"| {k}{x} | {q['error_difference']:+.2f} ({q['error_difference_ci'][0]:+.2f} to {q['error_difference_ci'][1]:+.2f}) | {q['worse']} / {q['better']} | {'yes' if q['works'] else 'no'} |")
    return md + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    cfg, dev, T0 = load_config(a.config), "cuda" if torch.cuda.is_available() else "cpu", time.time()
    W = Path(cfg.paths.work_dir)
    split, chosen, S14, S17 = load_split(W), json.loads((W / "reports" / "settings.json").read_text()), load("14_unconditional_tta.py"), load("17_opposite_direction.py")
    data = {"surgery": S14.streams(W, split, cfg, dev)}
    with np.load(W / "train" / "mimic.npz") as f:
        data["icu"] = S17.patients({q: f[q] for q in ("subject", "segment", "t_s", "pulsedb", "own", "x")}, split, cfg, dev)[0]
    out, md = {}, [f"# Remedies on development patients, seeds {', '.join(map(str, a.seeds))}", "", "Harmed / improved: error more than 2 mmHg above / below the frozen model, SBP or DBP, "
                   "averaged over the seeds; only windows after the first scheduled update.", ""]
    for scen, (src, who, title) in SCEN.items():
        D, T = usable_patients(data[who], cfg.remedy.ref_windows), []
        print(f"{scen}: {len(D)} of {len(data[who])} patients have a reading before the first update and enough windows after it", flush=True)
        for seed in a.seeds:
            model, k = S14.load_model(W / "models" / f"{src}_{chosen[src]['chosen']}_seed{seed}.pt", split, dev)
            T.append(score(D, predictions(model, k, D, cfg, scen, seed), seed))
            print(f"  seed {seed} done, {time.time() - T0:.0f} s", flush=True)
        T = pd.concat(T)
        T.to_csv(work_path(cfg, "reports", f"remedy_{scen}.csv"), index=False)
        out[scen] = summary(T, cfg, scen)
        md += table(title, out[scen])
    work_path(cfg, "reports", "remedy.json").write_text(json.dumps(out, indent=1))
    work_path(cfg, "reports", "remedy.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
