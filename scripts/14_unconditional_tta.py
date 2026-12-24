"""Phase 5: unconditional label-free adaptation on development streams, and whom it harms (checkpoint 5).

Every method adapts to each patient separately, keeps every update, and never sees a label.
Its settings are the ones with the lowest mean per-patient SBP + DBP MAE on these same
development patients, so harm is not the result of a badly tuned method. Harm (plan 7.4): the
patient's MAE over the whole scored stream is more than h mmHg above the frozen model's.

    python scripts/14_unconditional_tta.py --seed 0
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ratta.config import load_config, work_path  # noqa: E402
from ratta.data.split import load_split  # noqa: E402
from ratta.metrics import subject_metrics  # noqa: E402
from ratta.model import BPModel  # noqa: E402
from ratta.tta import METHODS, run_stream, schedule  # noqa: E402
from ratta.verify import auroc  # noqa: E402

NAMES = {"ssa_b": "SSA on the adapter (stage B)", "ssa_a": "SSA on normalization layers (stage A)", "ssl": "Jo-inspired reconstruction"}


def exact_ci(k, n):
    return (0.0 if k == 0 else float(beta.ppf(.025, k, n - k + 1))), (1.0 if k == n else float(beta.ppf(.975, k + 1, n - k)))


def boot(v, seed, n=5000):
    v = np.asarray(v, float)
    i = np.random.default_rng(seed).integers(0, len(v), (n, len(v)))
    return [float(q) for q in np.percentile(v[i].mean(1), [2.5, 97.5])]


def load_model(path, split, dev):
    k = torch.load(path, map_location="cpu", weights_only=False)
    if k["split"] not in (split["sha1"], split.get("meta", {}).get("extends")):      # a later split only adds patients; nobody changes group
        sys.exit(f"{path.name} was trained on split {k['split'][:8]}, not {split['sha1'][:8]}")
    m = BPModel(k["model_cfg"]).to(dev).eval()
    m.load_state_dict(k["state"])
    return m, k


def compare(D, P, F, ref):
    """One row per patient: a method's predictions P against the frozen model's F, same windows."""
    rows = []
    for c, d in D.items():
        ok, after = d["ok"], d["ok"] & (np.arange(len(d["ok"])) >= d["first"])
        a, f = (subject_metrics(d["y"][ok], q[c][ok], ref, d["minute"][ok]) for q in (P, F))
        r = {"caseid": c, "updates": len(d["sch"]["updates"]), "windows": int(ok.sum()), "share_after_first_update": after.sum() / ok.sum()}
        for j, o in enumerate(("sbp", "dbp")):
            r[f"{o}_mae"], r[f"{o}_frozen_mae"], r[f"{o}_change"] = a[f"{o}_mae"], f[f"{o}_mae"], a[f"{o}_mae"] - f[f"{o}_mae"]
            r[f"{o}_abs_offset_change"] = abs(a[f"{o}_offset"]) - abs(f[f"{o}_offset"])
            r[f"{o}_tracking_change"] = a[f"{o}_track_mae"] - f[f"{o}_track_mae"]
            r[f"{o}_change_rho_change"] = a[f"{o}_change_rho"] - f[f"{o}_change_rho"]
            e = [np.abs(q[c][after, j] - d["y"][after, j]).mean() if after.any() else np.nan for q in (P, F)]
            r[f"{o}_change_after_first_update"] = e[0] - e[1]
        rows.append(r)
    return pd.DataFrame(rows)


def by_subject_frozen(D, keep, ref):
    return pd.DataFrame([{"subject": c, **subject_metrics(d["y"][d["ok"]], keep[c]["frozen"][d["ok"]], ref, d["minute"][d["ok"]])} for c, d in D.items()])


def describe(S, U, cfg):
    h, out = cfg.harm.h_mmhg, {"patients": len(S), "patients_with_updates": int((S.updates > 0).sum()), "updates": int(S.updates.sum())}
    for o in ("sbp", "dbp"):
        c = S[f"{o}_change"]
        out[o] = {"frozen_mae": float(S[f"{o}_frozen_mae"].mean()), "mae": float(S[f"{o}_mae"].mean()), "mean_change": float(c.mean()),
                  "mean_change_ci": boot(c, cfg.seed), "worst_decile_change": float(c.quantile(.9)), "max_change": float(c.max()),
                  "harmed": {str(q): float((c > q).mean()) for q in (1, h, 5)}, "improved": float((c < -h).mean()),
                  "abs_offset_change": float(S[f"{o}_abs_offset_change"].mean()), "tracking_change": float(S[f"{o}_tracking_change"].mean()),
                  "change_after_first_update": float(S[f"{o}_change_after_first_update"].mean())}
    bad, good = (S[["sbp_change", "dbp_change"]] > h).any(axis=1), (S[["sbp_change", "dbp_change"]] < -h).any(axis=1)
    out["either"] = {"harmed": float(bad.mean()), "harmed_n": int(bad.sum()), "harmed_ci": exact_ci(int(bad.sum()), len(S)),
                     "improved": float(good.mean()), "both_improved_and_harmed": int((bad & good).sum())}
    if U is not None and len(U):
        out["harmful_updates"] = {o: float(U[f"{o}_harmful"].mean()) for o in ("sbp", "dbp")} | {"scored_updates": len(U)}
    return out


def harmful_updates(D, logs, cfg, min_scored=60):
    """Candidate against the model it replaces on the same following minutes (plan 7.4)."""
    rows = []
    for c, L in logs.items():
        d = D[c]
        for r in L:
            w = slice(r["t"], r["t"] + len(r["current"]))
            ok = d["ok"][w]
            if ok.sum() < min_scored:                             # default: 10 minutes of scored windows
                continue
            e = [np.abs(r[k][ok] - d["y"][w][ok]).mean(0) for k in ("candidate", "current")]
            q = {"caseid": c, "t": r["t"], "scored": int(ok.sum()), "loss_first": r["loss_first"], "loss_last": r["loss_last"]}
            for j, o in enumerate(("sbp", "dbp")):
                q[f"{o}_change"] = float(e[0][j] - e[1][j])
                q[f"{o}_harmful"] = bool(q[f"{o}_change"] > cfg.harm.m_mmhg)
            rows.append(q)
    return pd.DataFrame(rows)


def streams(W, split, cfg, dev, group="dev"):
    """Raw VitalDB streams of one group with their update schedule."""
    D = {}
    for c in split["raw_vitaldb_cases"][group]:                    # development patients unless asked otherwise
        f = W / "streams" / f"{c}.npz"
        if f.exists():
            d = np.load(f)
            ok = (d["level"] >= 1) & np.isfinite(d["y"]).all(1)
            if ok.sum() >= 30:
                s = schedule(d["level"], cfg.tta)
                D[c] = {"x": torch.as_tensor(d["x"]).to(dev).float(), "y": d["y"], "ok": ok, "minute": d["minute"], "sch": s, "clean": d["level"] == 2,
                        "first": s["updates"][0]["t"] if s["updates"] else len(ok)}
    return D


def adapt_all(model, k, D, cfg, seed, tag_out, H, min_scored=60, extra=None, save=None, note=""):
    """Every method on every patient of D: tries its grid, then keeps the best setting (lowest mean
    per-patient SBP + DBP MAE), SSA's original setting and the settings in `extra` ({tag: setting})."""
    C, ref, T0 = cfg.tta, k["reference"], time.time()
    mask = (cfg.train.mask_frac, cfg.train.mask_patch)
    with torch.no_grad():
        Z = {c: torch.cat([model.encoder(d["x"][i:i + 2048]) for i in range(0, len(d["x"]), 2048)]) for c, d in D.items()}
        F = {c: (model.head(model.adapter(Z[c])) * model.y_sd + model.y_mean).cpu().numpy() for c in D}
    methods, frames, keep = {}, {}, {c: {"frozen": F[c]} for c in D}
    go = lambda m, s, hz=0: {c: run_stream(model, k["ssa"], d["x"], d["sch"], m, s["lr"], s["steps"], s["var_frac"], hz, mask, seed, Z[c])
                             for c, d in D.items()}
    for m in METHODS:
        tried = []
        for v in itertools.product(*C.grid[m].values()):
            s = dict(zip(C.grid[m], v))
            S = compare(D, {c: r[0] for c, r in go(m, s).items()}, F, ref)
            bad = int((S[["sbp_change", "dbp_change"]] > cfg.harm.h_mmhg).any(axis=1).sum())
            tried.append({**s, "mae": float((S.sbp_mae + S.dbp_mae).mean()), "change": float((S.sbp_change + S.dbp_change).mean()), "harmed": bad})
            if not np.isfinite(tried[-1]["mae"]):
                tried[-1]["mae"] = np.inf
        best = min(tried, key=lambda q: q["mae"])
        methods[m] = {"grid": tried}
        tags = {"best": {q: best[q] for q in C.grid[m]}, "original": dict(C.original)} | {t: dict(q[m]) for t, q in (extra or {}).items()}
        for tag, s in tags.items():
            R = go(m, s, H)
            S, U = compare(D, {c: r[0] for c, r in R.items()}, F, ref), harmful_updates(D, {c: r[1] for c, r in R.items()}, cfg, min_scored)
            frames[m, tag] = S
            S.to_csv(work_path(cfg, "reports", f"tta_{tag_out}_{m}_{tag}_seed{seed}.csv"), index=False)
            U.to_csv(work_path(cfg, "reports", f"tta_{tag_out}_{m}_{tag}_seed{seed}_updates.csv"), index=False)
            methods[m][tag] = {"setting": s, **describe(S, U, cfg)}
            for c, r in R.items():
                keep[c][f"{m}_{tag}"] = r[0]
            if save and m == "ssa_b":
                save(tag, R)
            methods[m][tag]["direction"] = {o: pull(D, F, {c: r[0] for c, r in R.items()}, S, o, float(k["y_mean"][j]) if "y_mean" in k else float(ref[j]), cfg)
                                            for j, o in enumerate(("sbp", "dbp"))}
            q = methods[m][tag]
            print(f"{note or tag_out:7s} {m} {tag:8s} {s}: SBP {q['sbp']['frozen_mae']:.2f} -> {q['sbp']['mae']:.2f}, DBP {q['dbp']['frozen_mae']:.2f} -> "
                  f"{q['dbp']['mae']:.2f}; harmed {q['either']['harmed_n']}/{q['patients']}, {time.time() - T0:.0f} s", flush=True)
    return methods, frames, keep


def pull(D, F, P, S, o, source_mean, cfg, n_boot=2000):
    """Which way the update moves the predicted level, and whether harm sits at the matching end of
    the BP range. The direction is the sign of the mean shift over patients, which needs no label.
    If the level is pulled up, patients with a low true mean should be harmed, and the reverse."""
    j, h = ("sbp", "dbp").index(o), cfg.harm.h_mmhg
    m = lambda V: np.array([V[c][D[c]["ok"], j].mean() for c in D])
    y, f, a = m({c: d["y"] for c, d in D.items()}), m(F), m(P)
    shift, bad = a - f, (S[f"{o}_change"] > h).values
    s = float(np.sign(shift.mean()))
    toward = np.abs(a - source_mean) < np.abs(f - source_mean)
    out = {"source_mean": source_mean, "true_mean": float(y.mean()), "true_sd": float(y.std()), "frozen_mean": float(f.mean()), "frozen_sd": float(f.std()),
           "adapted_mean": float(a.mean()), "adapted_sd": float(a.std()), "mean_shift": float(shift.mean()), "share_same_direction": float((np.sign(shift) == s).mean()),
           "share_moved_toward_source_mean": float(toward.mean()), "toward_ci": exact_ci(int(toward.sum()), len(toward)), "harmed": int(bad.sum()),
           "true_mean_harmed_median": float(np.median(y[bad])) if bad.any() else None, "true_mean_others_median": float(np.median(y[~bad])) if (~bad).any() else None}
    risk, q = -s * y, np.quantile(y, [0, .25, .5, .75, 1])
    out["by_true_mean_quarter"] = [{"from": float(q[i]), "to": float(q[i + 1]), "patients": int(w.sum()), "harmed": int((w & bad).sum()),
                                    "mean_change": float(S[f"{o}_change"].values[w].mean()) if w.any() else None}
                                   for i in range(4) for w in [(y >= q[i]) & ((y < q[i + 1]) if i < 3 else (y <= q[4]))]]
    if bad.sum() >= cfg.direction.min_harmed and (~bad).sum() >= cfg.direction.min_harmed:
        i = np.random.default_rng(cfg.seed).integers(0, len(y), (n_boot, len(y)))
        b = [auroc(risk[r], bad[r]) for r in i if 0 < bad[r].sum() < len(y)]
        ci = [float(v) for v in np.percentile(b, [2.5, 97.5])]
        out |= {"auroc": auroc(risk, bad), "auroc_ci": ci, "supported": bool(ci[0] > 0.5)}
    return out


def direction_table(methods, cfg):
    md = ["Which way the level moves, and where the harm is (hypothesis: harm sits at the low end if the level is pulled up, at the high end if pulled down). "
          "AUROC: how well the true mean BP alone, in that direction, separates harmed patients; only with at least "
          f"{cfg.direction.min_harmed} harmed.", "",
          "| Method | output | source mean | true mean (SD) | frozen mean (SD) | adapted mean (SD) | moved toward source mean (95% CI) | harmed | "
          "true mean of harmed / others (median) | harmed by quarter of true mean, low to high | AUROC (95% CI) | supported |", "|" + "---|" * 12]
    for m, r in methods.items():
        for tag in (t for t in r if t not in ("grid", "original")):
            for o in ("sbp", "dbp"):
                d = r[tag]["direction"][o]
                g = lambda v: "-" if v is None else f"{v:.0f}"
                md.append(f"| {NAMES[m]}, {tag} | {o.upper()} | {d['source_mean']:.0f} | {d['true_mean']:.1f} ({d['true_sd']:.1f}) | {d['frozen_mean']:.1f} ({d['frozen_sd']:.1f}) | "
                          f"{d['adapted_mean']:.1f} ({d['adapted_sd']:.1f}) | {d['share_moved_toward_source_mean']:.0%} ({d['toward_ci'][0]:.0%}-{d['toward_ci'][1]:.0%}) | {d['harmed']} | "
                          f"{g(d['true_mean_harmed_median'])} / {g(d['true_mean_others_median'])} | "
                          + ", ".join(f"{q['harmed']}/{q['patients']}" for q in d["by_true_mean_quarter"])
                          + (f" | {d['auroc']:.2f} ({d['auroc_ci'][0]:.2f}-{d['auroc_ci'][1]:.2f}) | {'yes' if d['supported'] else 'no'} |" if "auroc" in d else " | too few | - |"))
    return md + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg, dev = load_config(a.config), "cuda" if torch.cuda.is_available() else "cpu"
    W, split = Path(cfg.paths.work_dir), load_split(Path(cfg.paths.work_dir))
    chosen = json.loads((W / "reports" / "settings.json").read_text())
    D = streams(W, split, cfg, dev)
    print(f"{len(D)} development streams, {sum(bool(d['sch']['updates']) for d in D.values())} long and clean enough to adapt, "
          f"{sum(len(d['sch']['updates']) for d in D.values())} updates per method; device {dev}", flush=True)
    out, md, H = {}, [f"# Phase 5: unconditional label-free adaptation on development patients, seed {a.seed}", ""], 6 * cfg.harm.horizon_min
    for src, sel in chosen.items():
        p = W / "models" / f"{src}_{sel['chosen']}_seed{a.seed}.pt"
        model, k = load_model(p, split, dev)

        def save(tag, R, src=src):                                 # phase 6 judges these candidates
            torch.save({c: [{q: z for q, z in u.items() if q != "current"} for u in r[1]] for c, r in R.items()},
                       work_path(cfg, "tta", f"updates_{src}_{tag}_seed{a.seed}.pt"))

        res = {"model": p.stem, "usable": usable(cfg, src, sel, a.seed)}
        res["methods"], _, keep = adapt_all(model, k, D, cfg, a.seed, src, H, save=save)
        for c in D:
            np.savez_compressed(work_path(cfg, "tta", f"predictions_{src}_seed{a.seed}_{c}.npz"), **keep[c])
        ck = res["methods"][cfg.checkpoint5.method]["best"]["either"]
        res["checkpoint5_pass"] = bool(ck["harmed"] >= cfg.checkpoint5.min_harmed_share)
        out[src] = res
        md += table(src, res, cfg) + direction_table(res["methods"], cfg)
    work_path(cfg, "reports", f"phase5_seed{a.seed}.json").write_text(json.dumps(out, indent=1))
    work_path(cfg, "reports", f"phase5_seed{a.seed}.md").write_text("\n".join(md))
    print("\n".join(md))
    plot(out, W / "reports", a.seed)


def usable(cfg, src, sel, seed):
    """The rule of script 12, applied to this seed's own model when its report is there."""
    f = Path(cfg.paths.work_dir) / "reports" / f"frozen_{src}_{sel['chosen']}_seed{seed}.json"
    if not f.exists():
        return sel["usable"]
    o = json.loads(f.read_text())["early_stopping_patients"]["sbp"]
    return bool(o["relative_mae_ci"][1] < 1 and o["relative_tracking_ci"][1] < 1)


def table(src, res, cfg):
    h = f"{cfg.harm.h_mmhg:g}"
    md = [f"## {src} model ({res['model']}), usable: {'yes' if res['usable'] else 'NO, read as exploratory'}", "",
          f"| Method | setting | SBP MAE change (95% CI) | DBP MAE change (95% CI) | harmed > {h} mmHg, SBP or DBP (95% CI) | improved > {h} | "
          "SBP harmed | DBP harmed | SBP abs. offset | SBP tracking | harmful updates SBP / DBP |", "|" + "---|" * 11]
    for m, r in res["methods"].items():
        for tag in (t for t in r if t != "grid"):
            q = r[tag]
            f = lambda o: f"{q[o]['mean_change']:+.2f} ({q[o]['mean_change_ci'][0]:+.2f} to {q[o]['mean_change_ci'][1]:+.2f})"
            e, u = q["either"], q.get("harmful_updates")
            md.append(f"| {NAMES[m]}, {tag} | " + ", ".join(f"{a} {b:g}" for a, b in q["setting"].items()) + f" | {f('sbp')} | {f('dbp')} | "
                      f"{e['harmed']:.0%} ({e['harmed_ci'][0]:.0%}-{e['harmed_ci'][1]:.0%}) | {e['improved']:.0%} | {q['sbp']['harmed'][str(cfg.harm.h_mmhg)]:.0%} | "
                      f"{q['dbp']['harmed'][str(cfg.harm.h_mmhg)]:.0%} | {q['sbp']['abs_offset_change']:+.2f} | {q['sbp']['tracking_change']:+.2f} | "
                      + (f"{u['sbp']:.0%} / {u['dbp']:.0%}" if u else "-") + " |")
    q = res["methods"][cfg.checkpoint5.method]["best"]
    return md + ["", f"{q['patients_with_updates']} of {q['patients']} patients had at least one update. Checkpoint 5 (at least "
                 f"{cfg.checkpoint5.min_harmed_share:.0%} harmed by {NAMES[cfg.checkpoint5.method]}, best setting): "
                 f"**{'PASS' if res['checkpoint5_pass'] else 'FAIL'}**", ""]


def plot(out, R, seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(out), 2, figsize=(12, 3.6 * len(out)), squeeze=False)
    for i, src in enumerate(out):
        for j, o in enumerate(("sbp", "dbp")):
            for m in METHODS:
                v = np.sort(pd.read_csv(R / f"tta_{src}_{m}_best_seed{seed}.csv")[f"{o}_change"])
                ax[i, j].plot(np.arange(1, len(v) + 1), v, ".-", label=NAMES[m])
            ax[i, j].axhline(0, color="k", lw=.7)
            ax[i, j].axhline(2, color="r", lw=.7, ls="--")
            ax[i, j].set_title(f"{src} model: {o.upper()}")
            ax[i, j].set_xlabel("patients, sorted for each method")
            ax[i, j].set_ylabel("MAE change (mmHg), above 0 = worse")
    ax[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(R / "phase5.png", dpi=110)


if __name__ == "__main__":
    main()
