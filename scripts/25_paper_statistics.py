"""Numbers for the paper's tables and figures, from the saved outputs of tests A, B and D. No model is loaded, no test is run again.

- First the main results are computed again from the saved per-patient errors and compared with the reported ones; the
  script stops at the first difference.
- Everything printed or written is summed over at least MIN_GROUP people (Aurora-BP's agreement forbids passing data on).
- Descriptive analyses added after the tests are marked "post_hoc".

    python scripts/25_paper_statistics.py --inputs /kaggle/input
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ratta.config import load_config, work_path  # noqa: E402

MIN_GROUP, H = 10, 2.0
E = ["sbp_mae", "dbp_mae"]
EDGES = np.r_[-np.inf, np.arange(-15, 16), np.inf]
TESTS = {  # name: (file stem without network, primary update, source of the model)
    "A": ("final_{net}_s1a", "ssa_b", "mimic"), "B": ("final_{net}_s1b", "ssa_a", "vitaldb"), "D": ("wearable_final_ppg_{net}_d", "ssa_a", "vitaldb"),
    "D_icu": ("wearable_final_ppg_{net}_d_icu", "ssa_b", "mimic"), "D_mixed": ("wearable_final_mixed_{net}_d", "ssa_a", "vitaldb"), "D_both": ("wearable_final_{net}_d", "ssa_a", "vitaldb")}


def one(root, name):
    f = sorted(Path(root).rglob(name))
    if len(f) != 1:
        raise FileNotFoundError(f"{name}: {len(f)} files found")
    return f[0]


def auroc(x, s):
    r = pd.Series(x).rank().values
    a, b = s.sum(), (~s).sum()
    return float((r[s].sum() - a * (a + 1) / 2) / (a * b))


def boot_auroc(x, s, reps=2000, seed=0):
    if min(s.sum(), (~s).sum()) < 10:
        return None
    rng, n = np.random.default_rng(seed), len(x)
    a = [auroc(x[i], s[i]) for i in rng.integers(0, n, (reps, n)) if 0 < s[i].sum() < n]
    return [float(q) for q in np.percentile(a, [2.5, 97.5])]


def groups(x, edges, least=MIN_GROUP):
    """Group numbers by edges; neighbours are merged until every group holds at least `least` people."""
    edges = list(edges)
    while True:
        g = np.digitize(x, edges[1:-1])
        n = np.bincount(g, minlength=len(edges) - 1)
        if n.min() >= least or len(edges) <= 3:
            return g, edges
        k = int(n.argmin())
        edges.pop(k if k and (k == len(n) - 1 or n[k - 1] <= n[k + 1]) else k + 1)


def describe(T, true, source_mean, m, source_dbp=None):
    """Everything about one update method in one test. true: mean reference BP per patient (SBP, DBP)."""
    M = T.groupby(["method", "patient"]).mean(numeric_only=True)
    F, Q = M.loc["frozen"], M.loc[m]
    ids = F.index
    Q, y = Q.loc[ids], true.loc[ids].values
    d = (Q[E] - F[E]).values
    s, b = d[:, 0] > H, d[:, 1] > H
    bad, good = s | b, (d < -H).any(1)
    dist = y[:, 0] - source_mean
    out = {"n": len(ids), "harmed": int(bad.sum()), "harmed_sbp_only": int((s & ~b).sum()), "harmed_dbp_only": int((b & ~s).sum()), "harmed_both": int((s & b).sum()),
           "improved": int(good.sum()), "harmed_in_one_improved_in_the_other": int((bad & good).sum()), "neither": int((~bad & ~good).sum()),
           "auroc_distance_sbp": auroc(np.abs(dist), s) if s.sum() >= 10 else None, "sbp_change": float(d[:, 0].mean()), "dbp_change": float(d[:, 1].mean())}
    out["histogram"] = {o: np.histogram(d[:, j], EDGES)[0].tolist() for j, o in enumerate(("sbp", "dbp"))}
    out["thresholds"] = {str(h): [float((d > h).any(1).mean()), float((d < -h).any(1).mean())] for h in (1, 2, 3, 4, 5, 10)}
    out["change_in_harmed"] = {o: np.percentile(d[w, j], [25, 50, 75, 90]).round(2).tolist() if w.sum() >= MIN_GROUP else None for j, (o, w) in enumerate((("sbp", s), ("dbp", b)))}
    g, e = groups(dist, [-np.inf, -30, -20, -10, 0, 10, 20, 30, np.inf])
    out["by_signed_distance"] = [{"from": e[k], "to": e[k + 1], "n": int((g == k).sum()), "mean_distance": float(dist[g == k].mean()), "sbp_harmed": int(s[g == k].sum()), "dbp_harmed": int(b[g == k].sum()), "harmed": int(bad[g == k].sum()),
                                  "improved": int(good[g == k].sum()), "sbp_change": float(d[g == k, 0].mean()), "dbp_change": float(d[g == k, 1].mean())} for k in range(len(e) - 1)]
    if source_dbp is not None:                                                        # added after test D: most of its harm is in DBP
        dd = y[:, 1] - source_dbp
        gd, ed = groups(dd, [-np.inf, -20, -10, 0, 10, 20, 30, np.inf])
        out["post_hoc_dbp"] = {"dbp_harmed": int(b.sum()), "auroc_dbp_distance_for_dbp_harm": auroc(np.abs(dd), b) if min(b.sum(), (~b).sum()) >= 10 else None, "auroc_dbp_distance_ci": boot_auroc(np.abs(dd), b),
                               "by_signed_distance": [{"from": ed[k], "to": ed[k + 1], "n": int((gd == k).sum()), "mean_distance": float(dd[gd == k].mean()), "dbp_harmed": int(b[gd == k].sum()), "dbp_change": float(d[gd == k, 1].mean())} for k in range(len(ed) - 1)]}
    for name, x in (("third_of_distance", np.abs(dist)), ("third_of_frozen_sbp_error", F.sbp_mae.values)):
        k3 = np.digitize(x, np.percentile(x, [100 / 3, 200 / 3]))
        out[name] = [{"n": int((k3 == k).sum()), "median": float(np.median(x[k3 == k])), "sbp_harmed": int(s[k3 == k].sum()), "harmed": int(bad[k3 == k].sum()), "improved": int(good[k3 == k].sum()),
                      "sbp_change": float(d[k3 == k, 0].mean())} for k in range(3)]
    lv, tr = (Q.sbp_level - F.sbp_level).values, (Q.sbp_tracking - F.sbp_tracking).values
    rho = lambda a, c: float(pd.Series(a).corr(pd.Series(c), method="spearman"))
    out["post_hoc_level"] = {"spearman_error_change_with_level_change": rho(d[:, 0], lv), "spearman_error_change_with_tracking_change": rho(d[:, 0], tr), "mean_level_change": float(lv.mean()), "mean_tracking_change": float(tr.mean()),
                             "mean_level_change_in_sbp_harmed": float(lv[s].mean()) if s.sum() >= MIN_GROUP else None, "mean_tracking_change_in_sbp_harmed": float(tr[s].mean()) if s.sum() >= MIN_GROUP else None}
    seeds = np.stack([((T[(T.method == m) & (T.seed == q)].set_index("patient").loc[ids, E].values - T[(T.method == "frozen") & (T.seed == q)].set_index("patient").loc[ids, E].values) > H).any(1) for q in sorted(T.seed.unique())])
    out["seeds"] = {"harmed_per_seed": seeds.sum(1).tolist(), "in_every_seed": int(seeds.all(0).sum()), "in_at_least_one": int(seeds.any(0).sum())}
    return out


def constant_error(Y, medians):
    """Post hoc: mean over patients of the error of always giving one value. Y: the scored reference values per patient."""
    e = np.array([np.abs(y - medians).mean(0) for y in Y.values()])
    return {"sbp_mae": float(e[:, 0].mean()), "dbp_mae": float(e[:, 1].mean()), "n": len(e)}


def scored(inputs, test, cfg):
    """The reference values that the tests scored: everything after the first update."""
    from ratta.tta import recording_schedule, schedule
    Y = {}
    if test == "A":
        for f in sorted((one(inputs, "final_resnet_s1a.parquet").parents[1] / "streams").glob("*.npz")):
            d = np.load(f)
            u, ok = schedule(d["level"], cfg.tta)["updates"], (d["level"] >= 1) & np.isfinite(d["y"]).all(1)
            if u:
                Y[f.stem] = d["y"][(np.arange(len(ok)) >= u[0]["t"]) & ok]
    elif test == "B":
        with np.load(one(inputs, "mimic.npz")) as f:
            y, s, g = f["pulsedb" if cfg.mimic.labels == "pulsedb" else "own"], f["subject"].astype(str), f["segment"]
        for c in np.unique(s):
            i = np.flatnonzero(s == c)
            Y[c] = y[i[np.argsort(g[i], kind="stable")]][cfg.opposite.batch:]
    else:
        ppg = test in ("D", "D_icu", "D_mixed")
        batch = cfg.aurora.locked["ppg" if test in ("D", "D_icu") else "both"]["batch"]
        for f in sorted((one(inputs, "aurora_streams.json").parents[1] / "aurora").glob("*.npz")):
            d = np.load(f)
            u = recording_schedule(d["level_ppg" if test in ("D", "D_icu") else "level"] == 2, d["rec"], batch, batch // 2)
            if u:
                n = len(d["y"])
                good = np.isfinite(d["y"]).all(1) & (np.bincount(d["rec"], d["level_ppg" if ppg else "level"] >= 1, n) > 0) & (np.arange(n) >= d["rec"][u[0]["t"]])
                Y[f.stem] = d["y"][good]
    return Y


def load_true(inputs, test, cfg):
    """Mean reference SBP and DBP per patient, over the same windows or recordings as in the tests, and within-patient SDs."""
    rows = {}
    if test == "A":
        for f in sorted((one(inputs, "final_resnet_s1a.parquet").parents[1] / "streams").glob("*.npz")):
            d = np.load(f)
            y = d["y"][(d["level"] >= 1) & np.isfinite(d["y"]).all(1)]
            if len(y) >= 30:
                rows[f.stem] = np.r_[y.mean(0), y.std(0)]
    elif test == "B":
        with np.load(one(inputs, "mimic.npz")) as f:
            y, s = f["pulsedb" if cfg.mimic.labels == "pulsedb" else "own"], f["subject"].astype(str)
        u, k = np.unique(s, return_inverse=True)
        rows = {u[i]: np.r_[y[k == i].mean(0), y[k == i].std(0)] for i in range(len(u))}
    else:
        lev = {"D": "level_ppg", "D_icu": "level_ppg", "D_mixed": "level_ppg", "D_both": "level"}[test]
        for f in sorted((one(inputs, "aurora_streams.json").parents[1] / "aurora").glob("*.npz")):
            d = np.load(f)
            good = np.isfinite(d["y"]).all(1) & (np.bincount(d["rec"], d[lev] >= 1, len(d["y"])) > 0)
            if good.any():
                y = d["y"][good]
                rows[f.stem] = np.r_[y.mean(0), y.std(0)]
    return pd.DataFrame(rows, index=["sbp", "dbp", "sbp_sd", "dbp_sd"]).T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--inputs", required=True)
    a = ap.parse_args()
    cfg, out = load_config(a.config), {"source_mean": {}, "tests": {}, "people": {}, "checks": 0}
    import torch
    root = one(a.inputs, "dev_inception.md").parents[1] / "models"
    mean, mean_dbp, median = {}, {}, {}
    for src, name in cfg.final.models.resnet.items():
        k = torch.load(root / f"{src}_{name}_seed0.pt", map_location="cpu", weights_only=False)
        mean[src], mean_dbp[src], median[src] = float(k["y_mean"][0]), float(k["y_mean"][1]), np.asarray(k["reference"], float)
        out["source_mean"][src] = {"mean": np.asarray(k["y_mean"]).tolist(), "sd": np.asarray(k["y_sd"]).tolist(), "median": np.asarray(k["reference"]).tolist()} if "y_sd" in k else {"mean": np.asarray(k["y_mean"]).tolist()}
    for test, (stem, primary, src) in TESTS.items():
        true = load_true(a.inputs, test, cfg)
        for net in ("resnet", "inception"):
            f = sorted(Path(a.inputs).rglob(stem.format(net=net) + ".parquet"))
            if not f:
                continue
            T, J = pd.read_parquet(f[0]), json.loads(f[0].with_suffix(".json").read_text())
            T["patient"] = T.patient.astype(str)
            R = out["tests"].setdefault(test, {})[net] = {"primary": primary, "patients": J["patients"], "reported": J["methods"], "rules": J["rules"], "methods": {}}
            for m in ("ssa_a", "ssa_b", "ssl", "bn"):
                q, j = describe(T, true, mean[src], m, mean_dbp[src]), J["methods"][m]
                same = [q["harmed"] == j["harmed"], q["improved"] == j["improved"], q["harmed_sbp_only"] + q["harmed_both"] == j["sbp_harmed"], abs(q["sbp_change"] - j["sbp_change"]) < 1e-9, q["seeds"]["harmed_per_seed"] == J["per_seed_harmed"][m],
                        "distance_auroc" not in j or abs(q["auroc_distance_sbp"] - j["distance_auroc"]) < 1e-6]
                if not all(same):
                    raise SystemExit(f"test {test}, {net}, {m}: recomputed results differ from the reported ones {same}")
                out["checks"] += len(same)
                R["methods"][m] = q
            if net == "resnet":
                p = true.loc[sorted(T.patient.unique())]
                out["people"][test] = {"n": len(p), **{f"{c}_{k}": float(getattr(p[c], k)()) for c in ("sbp", "dbp") for k in ("mean", "std", "median")}, "within_person_sd_median": p[["sbp_sd", "dbp_sd"]].median().round(2).tolist(),
                                       "share_mean_sbp_at_least_140": float((p.sbp >= 140).mean()), "share_mean_sbp_below_100": float((p.sbp < 100).mean()), "share_above_source_mean": float((p.sbp > mean[src]).mean())}
                Y = scored(a.inputs, test, cfg)
                out["people"][test] |= {"constant_training_median": constant_error({c: Y[c] for c in p.index}, median[src]), "scored_values_median": float(np.median([len(Y[c]) for c in p.index])),
                                        "share_mean_dbp_above_source_mean": float((p.dbp > mean_dbp[src]).mean())}
                if test == "A":
                    C = pd.read_csv(one(a.inputs, "vitaldb_cases.csv"), encoding="utf-8-sig").set_index("caseid").loc[[int(c) for c in p.index]]
                    out["people"][test] |= {"age_quartiles": C.age.astype(str).str.replace(r"[^\d.]", "", regex=True).astype(float).quantile([.25, .5, .75]).tolist(), "women": int((C.sex == "F").sum()), "bmi_quartiles": C.bmi.quantile([.25, .5, .75]).tolist()}
    work_path(cfg, "reports", "paper_statistics.json").write_text(json.dumps(out))
    print("PAPER_JSON_START" + json.dumps(out, default=float) + "PAPER_JSON_END")
    print(out["checks"], "checks passed: the recomputed results equal the reported ones")


if __name__ == "__main__":
    main()
