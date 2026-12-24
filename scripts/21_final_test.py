"""The final test, and its rehearsal on development patients with the same code.

    --group dev     40 surgery and 192 ICU development patients (rehearsal; may still change the rules)
    --group final   240 surgery test patients and the 1,300 ICU patients the surgery model never saw (once);
                    with --scenario c_ear ...: Auricle, awake people, nothing tuned on them (once)

Test A (s1a): ICU models on surgery patients. Test B (s1b): surgery models on ICU patients.
All methods are scored on the windows after the patient's first scheduled update; patients without an
update or without a reading before it are counted and left out. A patient's error change is averaged
over the training seeds, then judged: harmed = more than 2 mmHg worse than the frozen model, SBP or DBP.

Updates: ssa_b, ssa_a, ssl, bn (label-free, one patient at a time).
With cuff readings (0 = one reading before the first update; n = a new one at every n-th update):
  hold     the last reading, unchanged
  recal    last reading + change predicted by the frozen model since then
  gate     the update is used only if it is closer to the last reading than the frozen model is, for SBP
           and DBP separately; otherwise the frozen model stays. The reading is never added to the output.

    python scripts/21_final_test.py --group dev --net resnet --scenario s1a s1b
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
from ratta.tta import clean_schedule, run_stream  # noqa: E402
from ratta.verify import auroc  # noqa: E402

TITLE = {"s1a": "Test A: ICU models on surgery patients", "s1b": "Test B: surgery models on ICU patients",
         "c_ear": "Test C: surgery models on awake people, ear PPG", "c_finger": "Test C: surgery models on awake people, finger PPG",
         "c_ear_icu": "Test C, extra: ICU models on awake people, ear PPG", "c_finger_icu": "Test C, extra: ICU models on awake people, finger PPG"}
SOURCE = {k: "mimic" if k == "s1a" or k.endswith("_icu") else "vitaldb" for k in TITLE}
LIKE = {k: "s1a" if SOURCE[k] == "mimic" else "s1b" for k in TITLE}              # update settings and primary update: those of test A or B


def load(name):
    s = util.spec_from_file_location("f" + name[:2], Path(__file__).with_name(name))
    m = util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def awake(W, scen, cfg, dev):
    """Auricle sessions (test C): no tuning, schedule for short recordings. The unit is the session here
    and the person afterwards."""
    D = {}
    for f in sorted((W / "auricle" / scen.split("_")[1]).glob("*.npz")):
        d = np.load(f)
        u = clean_schedule(d["level"] == 2, cfg.opposite.batch, cfg.opposite.every_segments)
        D[f.stem] = {"x": torch.as_tensor(d["x"]).to(dev).float(), "y": d["y"], "ok": (d["level"] >= 1) & np.isfinite(d["y"]).all(1), "sch": {"updates": u}}
    return D


def with_readings(D, n_ref):
    """Adds the scored windows after the first update and the windows of the reading before each update."""
    out = {}
    for c, d in D.items():
        i, T = np.flatnonzero(d["ok"]), [u["t"] for u in d["sch"]["updates"]]
        if not T:
            continue
        refs, e = [i[i < t][-n_ref:] for t in T], i[i >= T[0]]
        if len(refs[0]) == n_ref and len(e) >= 30:
            out[c] = {**d, "refs": refs, "eval": e, "ends": T + [len(d["ok"])]}
    return out


def one_patient(model, k, d, updates, cfg, seed, noise):
    """{method: predictions} for one patient."""
    C, dev, K = cfg.final, model.y_mean.device, len(d["refs"])
    with torch.no_grad():
        z = torch.cat([model.encoder(d["x"][i:i + 2048]) for i in range(0, len(d["x"]), 2048)])
        F = (model.head(model.adapter(z)) * model.y_sd + model.y_mean).cpu().numpy()
    stretch = np.clip(np.searchsorted(d["ends"], np.arange(len(F)), side="right") - 1, 0, K - 1)       # update in force
    at = {n: [0 if n == 0 else (j // n) * n for j in range(K)] for n in C.reading_every}               # reading in force after update j
    y = np.stack([d["y"][r].mean(0) for r in d["refs"]])
    f = np.stack([F[r].mean(0) for r in d["refs"]])
    idx = {n: np.array(a)[stretch] for n, a in at.items()}
    out = {"frozen": F}
    probes = {f"{n}": [torch.as_tensor(d["refs"][j], device=dev) for j in [0] + at[n]] for n in C.reading_every}
    for n in C.reading_every:
        out[f"hold/{n}"], out[f"recal/{n}"] = y[idx[n]], F + (y - f)[idx[n]]
    out["hold_noisy/0"], out["recal_noisy/0"] = out["hold/0"] + noise, out["recal/0"] + noise
    for m, s in updates.items():
        P, _, R = run_stream(model, k["ssa"], d["x"], d["sch"], m.split("@")[0], s["lr"], s["steps"], s["var_frac"], mask=(cfg.train.mask_frac, cfg.train.mask_patch), seed=seed, z=z, probe=probes)
        out[m] = P
        for n in C.reading_every:
            for g in C.gate_margin:
                for tag, e in (("", 0), ("_noisy", noise)) if n == 0 else (("", 0),):
                    ref = y[idx[n]] + e
                    out[f"{m}+gate{g:g}{tag}/{n}"] = np.where(np.abs(R[f"{n}"] - ref) + g < np.abs(f[idx[n]] - ref), P, F)
    return out


def errors(d, preds, cfg):
    e, rows = d["eval"], []
    y = d["y"][e]
    low, high = y[:, 0] < cfg.final.low_sbp, y[:, 0] >= cfg.final.high_sbp
    for m, P in preds.items():
        q, r = P[e] - y, {"method": m}
        for j, o in enumerate(("sbp", "dbp")):
            r[f"{o}_mae"], r[f"{o}_level"], r[f"{o}_tracking"] = np.abs(q[:, j]).mean(), abs(q[:, j].mean()), np.abs(q[:, j] - q[:, j].mean()).mean()
        r["low_bias"], r["high_bias"] = (q[w, 0].mean() if w.sum() >= 10 else np.nan for w in (low, high))
        rows.append(r)
    return rows


def judge(T, info, cfg, scen, source_mean, exact_ci):
    """The rules. T: one row per patient, seed and method."""
    C, h, rng = cfg.final, cfg.harm.h_mmhg, np.random.default_rng(cfg.seed)
    M = T.groupby(["method", "patient"]).mean(numeric_only=True)
    base = M.loc["frozen"]
    ids, n = base.index, len(base)
    y = info.loc[ids].true_sbp.values
    boot = rng.integers(0, n, (5000, n))
    ci = lambda v: [float(q) for q in np.percentile(np.asarray(v, float)[boot].mean(1), [2.5, 97.5])]
    E = ["sbp_mae", "dbp_mae"]
    diff = {m: (M.loc[m].loc[ids, E] - base[E]).values for m in M.index.levels[0]}
    harmed = {m: (v > h).any(1) for m, v in diff.items()}
    out = {"patients": n, "methods": {}, "rules": {}, "per_seed_harmed": {}}
    for m, v in diff.items():
        b, Q = harmed[m], M.loc[m].loc[ids]
        s = v[:, 0] > h
        r = {"harmed": int(b.sum()), "share": float(b.mean()), "share_ci": exact_ci(int(b.sum()), n), "improved": int((v < -h).any(1).sum()), "sbp_harmed": int(s.sum()),
             "sbp_change": float(v[:, 0].mean()), "sbp_ci": ci(v[:, 0]), "dbp_change": float(v[:, 1].mean()), "dbp_ci": ci(v[:, 1]), "both_change": float(v.sum(1).mean()), "both_ci": ci(v.sum(1)),
             "sbp_mae": float(Q.sbp_mae.mean()), "dbp_mae": float(Q.dbp_mae.mean()), "sbp_level": float(Q.sbp_level.mean()), "sbp_tracking": float(Q.sbp_tracking.mean()),
             "bias_when_sbp_low": float(Q.low_bias.mean()), "bias_when_sbp_high": float(Q.high_bias.mean()), "patients_with_low": int(Q.low_bias.notna().sum()), "patients_with_high": int(Q.high_bias.notna().sum())}
        if min(s.sum(), (~s).sum()) >= cfg.direction.min_harmed:
            x = np.abs(y - source_mean)
            a = [auroc(x[i], s[i]) for i in boot[:2000] if 0 < s[i].sum() < n]
            r["distance_auroc"], r["distance_ci"] = auroc(x, s), [float(q) for q in np.percentile(a, [2.5, 97.5])]
        out["methods"][m] = r
    for m in [k for k in diff if "/" not in k and k != "frozen"]:
        r = out["methods"][m]
        out["per_seed_harmed"][m] = [int((((g.set_index("patient").loc[ids, E].values) - T[(T.method == "frozen") & (T.seed == s)].set_index("patient").loc[ids, E].values) > h).any(1).sum())
                                     for s, g in T[T.method == m].groupby("seed")]
        out["rules"][m] = {"1 patients are harmed": bool(r["share_ci"][0] > C.min_share),
                           "2 the average hides it": bool(r["sbp_ci"][1] < C.max_rise and r["dbp_ci"][1] < C.max_rise),
                           "3 far from the source average": bool(r["distance_ci"][0] > .5) if "distance_ci" in r else None}
        for g in C.gate_margin:
            q = f"{m}+gate{g:g}/0"
            d = harmed[q].astype(float) - harmed[m].astype(float)
            out["rules"][m][f"4 one reading as a check, margin {g:g}"] = {
                "holds": bool(ci(d)[1] < 0 and out["methods"][q]["both_ci"][1] <= 0), "harmed": [int(harmed[q].sum()), int(harmed[m].sum())], "difference_ci": ci(d),
                "error_against_frozen": out["methods"][q]["both_change"], "error_ci": out["methods"][q]["both_ci"]}
    return out


def table(title, J, info, primary, locked):
    n, f = J["patients"], lambda v, c: f"{v:+.2f} ({c[0]:+.2f} to {c[1]:+.2f})"
    md = [f"## {title}: {n} of {info['found']} patients scored, {info['readings_median']:g} updates each (median)", "",
          "| Method | harmed (95% CI) | per seed | improved | SBP change (95% CI) | DBP change (95% CI) | SBP / DBP MAE | SBP level / tracking error | AUROC distance (95% CI) | "
          f"error when SBP low ({J['methods']['frozen']['patients_with_low']} pat.) / high ({J['methods']['frozen']['patients_with_high']} pat.) |", "|" + "---|" * 10]
    for m, r in J["methods"].items():
        md.append(f"| {m}{' **(primary)**' if m == primary else ''} | {r['harmed']} = {r['share']:.0%} ({r['share_ci'][0]:.1%}-{r['share_ci'][1]:.1%}) | {', '.join(map(str, J['per_seed_harmed'].get(m, []))) or '-'} | {r['improved'] / n:.0%} | "
                  f"{f(r['sbp_change'], r['sbp_ci'])} | {f(r['dbp_change'], r['dbp_ci'])} | {r['sbp_mae']:.1f} / {r['dbp_mae']:.1f} | {r['sbp_level']:.1f} / {r['sbp_tracking']:.1f} | "
                  + ("{:.2f} ({:.2f}-{:.2f})".format(r["distance_auroc"], *r["distance_ci"]) if "distance_ci" in r else f"{r['sbp_harmed']} SBP-harmed") + f" | {r['bias_when_sbp_low']:+.1f} / {r['bias_when_sbp_high']:+.1f} |")
    md += ["", "| Update | 1 harmed | 2 hidden by the average | 3 far from the average | 4 one reading as a check: harmed with / without, error against frozen |", "|---|---|---|---|---|"]
    for m, q in J["rules"].items():
        g = "; ".join(f"{k.split(', ')[1]}{' **(decides)**' if k.endswith(f'margin {locked:g}') else ''}: {'yes' if v['holds'] else 'no'}, {v['harmed'][0]} / {v['harmed'][1]}, {f(v['error_against_frozen'], v['error_ci'])}" for k, v in q.items() if k[0] == "4")
        t = lambda v: "too few" if v is None else "yes" if v else "NO"
        md.append(f"| {m}{' **(primary)**' if m == primary else ''} | {t(q['1 patients are harmed'])} | {t(q['2 the average hides it'])} | {t(q['3 far from the source average'])} | {g} |")
    return md + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--group", choices=("dev", "final"), required=True)
    ap.add_argument("--net", choices=("resnet", "inception"), required=True)
    ap.add_argument("--scenario", nargs="+", choices=tuple(TITLE), default=["s1a", "s1b"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    cfg, dev, T0 = load_config(a.config), "cuda" if torch.cuda.is_available() else "cpu", time.time()
    W, C = Path(cfg.paths.work_dir), cfg.final
    split, S14, S17, out = load_split(W), load("14_unconditional_tta.py"), load("17_opposite_direction.py"), {}
    if a.group == "final" and any(C.updates[LIKE[s]]["bn"]["lr"] is None for s in a.scenario):
        sys.exit("the rules are not locked yet: final.updates.*.bn.lr is still empty")
    md = [f"# {'FINAL TEST' if a.group == 'final' else 'Rehearsal on development patients'}, {a.net}, seeds {', '.join(map(str, a.seeds))}", ""]
    if a.group == "dev" and any(s.startswith("c_") for s in a.scenario):
        sys.exit("test C has no development patients: nothing is tuned on Auricle")
    for scen in a.scenario:
        if scen.startswith("c_"):
            D0 = awake(W, scen, cfg, dev)
        elif scen == "s1a":
            D0 = S14.streams(W, split, cfg, dev, "test" if a.group == "final" else "dev")
        else:
            with np.load(W / "train" / "mimic.npz") as f:
                D0 = S17.patients({q: f[q] for q in ("subject", "segment", "t_s", "pulsedb", "own", "x")}, split, cfg, dev, "train" if a.group == "final" else "dev")[0]
        D = with_readings(D0, C.ref_windows)
        noise = np.random.default_rng(cfg.seed + 7).normal(0, cfg.remedy.cuff_noise_sd, (len(D), 2))
        info = pd.DataFrame({c: {"true_sbp": d["y"][d["ok"], 0].mean(), "updates": len(d["refs"])} for c, d in D.items()}).T
        U = {m: dict(s) for m, s in C.updates[LIKE[scen]].items() if s["lr"] is not None}
        if a.group == "dev":
            U = {**{m: s for m, s in U.items() if m != "bn"}, **{f"bn@{v:g}": {"lr": v, "steps": 1, "var_frac": .95} for v in C.bn_tried}}
        print(f"{scen} {a.net}: {len(D)} of {len(D0)} patients scored, {int(info.updates.sum())} updates per method ({time.time() - T0:.0f} s)", flush=True)
        rows = []
        for seed in a.seeds:
            model, k = S14.load_model(W / "models" / f"{SOURCE[scen]}_{C.models[a.net][SOURCE[scen]]}_seed{seed}.pt", split, dev)
            assert k["source"] == SOURCE[scen]
            for i, (c, d) in enumerate(D.items()):
                rows += [{"patient": c, "seed": seed, **r} for r in errors(d, one_patient(model, k, d, U, cfg, seed, noise[i]), cfg)]
            print(f"  seed {seed}: {time.time() - T0:.0f} s", flush=True)
        T, name = pd.DataFrame(rows), f"{a.group}_{a.net}_{scen}"
        if scen.startswith("c_"):                                                       # two sessions of one person count as one person
            T.to_parquet(work_path(cfg, "reports", f"{name}_sessions.parquet"), index=False)
            T = T.assign(patient=T.patient.str.rsplit("_", n=1).str[0]).groupby(["patient", "seed", "method"], as_index=False).mean(numeric_only=True)
            info = info.groupby(info.index.str.rsplit("_", n=1).str[0]).mean()
            D0 = {c.rsplit("_", 1)[0]: 0 for c in D0}
        T.to_parquet(work_path(cfg, "reports", f"{name}.parquet"), index=False)
        J = judge(T, info, cfg, scen, float(k["y_mean"][0]), S14.exact_ci)
        out[scen] = J
        md += table(TITLE[scen], J, {"found": len(D0), "readings_median": info.updates.median()}, C.primary[LIKE[scen]], C.gate_locked)
        work_path(cfg, "reports", f"{name}.json").write_text(json.dumps(J, indent=1))
        del D, D0
    work_path(cfg, "reports", f"{a.group}_{a.net}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
