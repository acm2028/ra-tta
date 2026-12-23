"""Phase 6: can PAT tell harmful updates from good ones, and better than the model's own checks?
Development patients only (plan 5.9, 7.4). Also: what kind of harm adaptation does.

Every update of phase 5's unconditional adaptation (best setting) is judged from data available at
that moment, then scored with hidden labels on the next 30 minutes. Two comparisons:
  step   the candidate against the model it replaces (the plan's harmful update)
  total  the candidate against the frozen model
and these ways to score:
  raw    as it is
  track  tracking error only, each model's own mean error over the 30 minutes removed (exploratory)
  direction  among updates that changed the error a lot, was the change bad? A score that only measures
         the size of a change can find 'harmful' updates without knowing harm from help (exploratory)
  cal    after one initial reference: the frozen model's mean error in the calibration period is
         removed from both models. Exploratory. It asks what PAT could do if the starting level were known,
         because PAT follows changes and carries no information about the absolute level.

    python scripts/15_verify_updates.py --seed 0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from importlib import util as _u  # noqa: E402

from ratta.config import load_config, work_path  # noqa: E402
from ratta.data.split import load_split  # noqa: E402
from ratta.tta import METHODS, Adapter, schedule  # noqa: E402
from ratta.verify import compare_auroc, witness_scores  # noqa: E402
from ratta.witness import center_scale, prepare, standardize  # noqa: E402

_s = _u.spec_from_file_location("p5", Path(__file__).with_name("14_unconditional_tta.py"))
p5 = _u.module_from_spec(_s)
_s.loader.exec_module(p5)

PAT = ("pat_rank", "pat_rank_absolute", "pat_direction", "amplitude", "pat_level")
CONTROL = ("hr_rank", "level_without_pat")
INTERNAL = ("dropout_variance", "dropout_disagreement", "source_disagreement", "anchor_shift", "alignment_loss")
SCORES = PAT + CONTROL + INTERNAL


def witnesses(D, W, cfg):
    """Per case: minute table with w_PAT = -z_PAT and z_HR, plus the PAT-to-mmHg slope learned from the OTHER patients."""
    C, M, cs = cfg.witness, {}, {}
    for c in D:
        f = W / "minutes" / f"{c}.parquet"
        m = prepare(pd.read_parquet(f), C) if f.exists() else None
        if m is not None and np.isfinite(center_scale(m, ["pat"])["pat"][0]):
            M[c], cs[c] = m, center_scale(m, ["pat", "hr"])
    mad = pd.DataFrame({k: {c: cs[c][k][1] for c in cs} for k in ("pat", "hr")})
    out, slope = {}, {}
    fl = lambda ids: {k: max(float(np.nanpercentile(mad.loc[ids, k], C.s_floor_pct)), 1e-9) for k in ("pat", "hr")}
    for c in M:
        Z = standardize(M[c], cs[c], fl([i for i in M if i != c]))
        out[c] = pd.DataFrame({"pat": -Z["pat"].values, "hr": Z["hr"].values, "online": M[c].online.values}, index=M[c].minute.values)
        t = out[c].assign(s=M[c].sbp.values - M[c].sbp[M[c].calibration].median()).query("online")[["pat", "s"]].dropna()
        slope[c] = float((t.pat * t.s).sum() / (t.pat ** 2).sum()) if len(t) >= 30 else np.nan
    return out, {c: float(np.nanmedian([slope[i] for i in slope if i != c])) for c in out}


def dropout_features(model, x, k):
    drop = [q for q in model.encoder.modules() if isinstance(q, nn.Dropout)]
    for q in drop:
        q.train()
    with torch.no_grad():
        z = [torch.cat([model.encoder(x[i:i + 2048]) for i in range(0, len(x), 2048)]) for _ in range(k)]
    model.eval()
    return z


def run_case(c, d, model, k, method, s, W, slope, cfg, mask, seed, z, zk, frozen):
    """All updates of one patient: label-free scores at decision time, outcomes afterwards."""
    V, H, sch, x = cfg.verification, 6 * cfg.harm.horizon_min, d["sch"], d["x"]
    A, F = (Adapter(model, k["ssa"], method, s["lr"], s["steps"], s["var_frac"], mask, seed) for _ in range(2))      # F stays frozen
    P, rows = frozen.copy(), []
    minute, sub = d["minute"], lambda a, i: None if a is None else a[i]
    cal = sch["calibration"]
    ok_cal = cal[np.isfinite(d["y"][cal]).all(1)]
    shift = (d["y"][ok_cal] - frozen[ok_cal]).mean(0) if len(ok_cal) >= 30 else np.full(2, np.nan)
    ver = np.flatnonzero(sch["role"] == 2)
    ends = [u["t"] for u in sch["updates"]][1:] + [len(x)]
    for u, e in zip(sch["updates"], ends):
        t = u["t"]
        vm = np.unique(minute[ver[ver < t]])[-V.t_v_min:]
        vi = ver[(ver < t) & np.isin(minute[ver], vm)]
        fut = np.arange(t, min(t + H, len(x)))
        idx = torch.as_tensor(np.concatenate([vi, cal, fut]), device=x.device)
        nv, nc = len(vi), len(cal)
        tv = idx[:nv]

        def look(a):
            p = a.predict(x[idx] if method == "ssa_a" else None, sub(z, idx))
            q = a.predict_dropout(x[tv], V.dropout_passes, [b[tv] for b in zk])[..., 0] if nv else np.zeros((1, 0))
            return {"v": p[:nv], "c": p[nv:nv + nc], "f": p[nv + nc:], "var": float(q.var(0).mean()) if nv else np.nan,
                    "dis": float(np.abs(q - p[:nv, 0]).mean()) if nv else np.nan,
                    "ssa": a.alignment(x[tv] if method == "ssa_a" else None, sub(z, tv)) if nv >= 32 else np.nan}

        old, src = look(A), look(F)
        b = torch.as_tensor(u["buffer"], device=x.device)
        A.update(x[b], sub(z, b))
        new = look(A)
        P[t:e] = A.predict(x[t:e] if method == "ssa_a" else None, sub(z, slice(t, e)))
        med = lambda q: pd.Series(q[:, 0]).groupby(minute[vi]).median()
        w = W.get(c)
        for pair, ref in (("step", old), ("total", src)):
            r = {"caseid": c, "t": t, "pair": pair, "dropout_variance": new["var"] - ref["var"], "dropout_disagreement": new["dis"] - ref["dis"],
                 "alignment_loss": new["ssa"] - ref["ssa"], "anchor_shift": float(np.abs(new["c"] - ref["c"])[:, 0].mean()),
                 "source_disagreement": float(np.abs(new["v"] - src["v"])[:, 0].mean() - np.abs(ref["v"] - src["v"])[:, 0].mean()) if nv else np.nan}
            if w is not None and nv:
                a = pd.DataFrame({"new": med(new["v"]), "ref": med(ref["v"])}).join(w[w.online.astype(bool)], how="left")
                g = a.dropna(subset=["pat"])
                r["witness_minutes"] = len(g)
                if len(g) >= V.n_min_minutes:
                    r |= witness_scores(g.index.values, g.new, g.ref, g.pat, V.deadband, "pat")
                    base, want = np.median(frozen[cal, 0]), slope[c] * g.pat.median()
                    r["pat_level"] = abs(g.new.median() - base - want) - abs(g.ref.median() - base - want)
                    r["level_without_pat"] = abs(g.new.median() - base) - abs(g.ref.median() - base)
                h = a.dropna(subset=["hr"])
                if len(h) >= V.n_min_minutes:
                    r |= witness_scores(h.index.values, h.new, h.ref, h.hr, V.deadband, "hr")
            o = d["ok"][fut]
            if o.sum() >= 60:
                y = d["y"][fut][o]
                for tag, sh in (("raw", 0.0), ("cal", shift)):
                    q = np.abs(new["f"][o] + sh - y).mean(0) - np.abs(ref["f"][o] + sh - y).mean(0)
                    r[f"sbp_{tag}"], r[f"dbp_{tag}"] = float(q[0]), float(q[1])
                en, er = new["f"][o] - y, ref["f"][o] - y
                r["sbp_track"] = float(np.abs(en[:, 0] - en[:, 0].mean()).mean() - np.abs(er[:, 0] - er[:, 0].mean()).mean())
                r["sbp_level_part"] = float(abs(en[:, 0].mean()) - abs(er[:, 0].mean()))
            rows.append(r)
    return P, rows, shift


def patients(D, P, F, shift, k):
    """What adaptation did to each patient, over the scored windows after the calibration period."""
    rows = []
    for c, d in D.items():
        m = d["ok"] & (np.arange(len(d["ok"])) >= (d["sch"]["start"] or 0))
        y, p, f = d["y"][m, 0], P[c][m, 0], F[c][m, 0]
        e, g = p - y, f - y
        rows.append({"caseid": c, "true_mean": y.mean(), "frozen_mean": f.mean(), "adapted_mean": p.mean(), "frozen_mae": np.abs(g).mean(),
                     "adapted_mae": np.abs(e).mean(), "change": np.abs(e).mean() - np.abs(g).mean(), "level_error_change": abs(e.mean()) - abs(g.mean()),
                     "tracking_change": np.abs(e - e.mean()).mean() - np.abs(g - g.mean()).mean(),
                     "frozen_mae_cal": np.abs(g + shift[c][0]).mean(), "adapted_mae_cal": np.abs(e + shift[c][0]).mean(),
                     "constant_cal_mae": np.abs(y - (F[c][d["sch"]["calibration"], 0].mean() + shift[c][0])).mean()})
    S = pd.DataFrame(rows).set_index("caseid")
    S["change_cal"] = S.adapted_mae_cal - S.frozen_mae_cal
    S["distance_from_source_mean"] = (S.true_mean - float(k["y_mean"][0])).abs()
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg, dev = load_config(a.config), "cuda" if torch.cuda.is_available() else "cpu"
    work, V = Path(cfg.paths.work_dir), cfg.verification
    split, five = load_split(work), json.loads((work / "reports" / f"phase5_seed{a.seed}.json").read_text())
    D = {}
    for c in split["raw_vitaldb_cases"]["dev"]:
        f = work / "streams" / f"{c}.npz"
        if f.exists():
            d = np.load(f)
            ok = (d["level"] >= 1) & np.isfinite(d["y"]).all(1)
            s = schedule(d["level"], cfg.tta)
            if ok.sum() >= 30 and s["updates"]:
                D[c] = {"x": torch.as_tensor(d["x"]).to(dev).float(), "y": d["y"], "ok": ok, "minute": d["minute"], "sch": s}
                if not np.array_equal(d["minute"], np.arange(len(ok)) // 6):
                    sys.exit(f"case {c}: minutes do not start at window 0")
    W, slope = witnesses(D, work, cfg)
    print(f"{len(D)} patients with updates, {len(W)} with a calibrated PAT witness; PAT slope {np.median(list(slope.values())):.1f} mmHg per unit", flush=True)
    out, md, h = {}, ["# Phase 6: can PAT tell harmful updates from good ones? (development patients)", ""], cfg.harm.h_mmhg
    for src, res in five.items():
        model, k = p5.load_model(work / "models" / f"{res['model']}.pt", split, dev)
        mask = (cfg.train.mask_frac, cfg.train.mask_patch)
        torch.manual_seed(a.seed)
        with torch.no_grad():
            Z = {c: torch.cat([model.encoder(d["x"][i:i + 2048]) for i in range(0, len(d["x"]), 2048)]) for c, d in D.items()}
            F = {c: (model.head(model.adapter(Z[c])) * model.y_sd + model.y_mean).cpu().numpy() for c in D}
        ZK = {c: dropout_features(model, d["x"], V.dropout_passes) for c, d in D.items()}
        out[src] = {}
        for m in METHODS:
            T0, s = time.time(), res["methods"][m]["best"]["setting"]
            R = {c: run_case(c, d, model, k, m, s, W, slope, cfg, mask, a.seed, Z[c], ZK[c], F[c]) for c, d in D.items()}
            U = pd.DataFrame([r for v in R.values() for r in v[1]])
            for q in SCORES:
                if q not in U:
                    U[q] = np.nan
            U.to_csv(work_path(cfg, "reports", f"verify_{src}_{m}_seed{a.seed}.csv"), index=False)
            S = patients(D, {c: v[0] for c, v in R.items()}, F, {c: v[2] for c, v in R.items()}, k)
            S.to_csv(work_path(cfg, "reports", f"verify_{src}_{m}_seed{a.seed}_patients.csv"))
            o = out[src][m] = {"setting": s, "patients": mechanism(S, h), "auroc": {}}
            md += [f"## {src} model, {p5.NAMES[m]} ({', '.join(f'{x} {y:g}' for x, y in s.items())})", ""] + mechanism_text(o["patients"], h)
            for pair in ("step", "total"):
                X, mm = U[U.pair == pair], cfg.harm.m_mmhg
                for tag, Q, col, lim in (("raw", X, "sbp_raw", mm), ("cal", X, "sbp_cal", mm), ("track", X, "sbp_track", cfg.harm.track_mmhg),
                                         ("direction", X[X.sbp_raw.abs() > mm], "sbp_raw", 0.0)):
                    o["auroc"][f"{pair}_{tag}"] = q = judge(Q, col, cfg, lim)
                    md += judge_text(pair, tag, q, cfg)
            print(f"{src} {m}: {len(U) // 2} updates, {time.time() - T0:.0f} s", flush=True)
            if m == "ssa_b" and src == "mimic":
                print(S.drop(columns=["distance_from_source_mean"]).sort_values("change").round(1).to_string(), flush=True)
    work_path(cfg, "reports", f"phase6_seed{a.seed}.json").write_text(json.dumps(out, indent=1, default=float))
    work_path(cfg, "reports", f"phase6_seed{a.seed}.md").write_text("\n".join(md))
    print("\n".join(md))
    plot(out, work / "reports")


def mechanism(S, h):
    bad, good = S.change > h, S.change < -h
    cor = lambda a, b: float(S[a].corr(S[b], method="spearman"))
    return {"n": len(S), "frozen_mae": S.frozen_mae.mean(), "adapted_mae": S.adapted_mae.mean(), "harmed": int(bad.sum()), "improved": int(good.sum()),
            "harmed_level_worse": int((bad & (S.level_error_change > h)).sum()), "harmed_tracking_worse": int((bad & (S.tracking_change > h)).sum()),
            "rho_change_level": cor("change", "level_error_change"), "rho_change_tracking": cor("change", "tracking_change"),
            "rho_change_distance": cor("change", "distance_from_source_mean"), "tracking_change": S.tracking_change.mean(),
            "spread_of_means": {q: float(S[f"{q}_mean"].std()) for q in ("true", "frozen", "adapted")},
            "cal": {"constant": S.constant_cal_mae.mean(), "frozen": S.frozen_mae_cal.mean(), "adapted": S.adapted_mae_cal.mean(),
                    "harmed": int((S.change_cal > h).sum()), "improved": int((S.change_cal < -h).sum())}}


def mechanism_text(p, h):
    c = p["cal"]
    return [f"- SBP MAE after calibration period: frozen {p['frozen_mae']:.2f}, adapted {p['adapted_mae']:.2f}; harmed {p['harmed']}, improved {p['improved']} of {p['n']} (more than {h:g} mmHg)",
            f"- Of the harmed: {p['harmed_level_worse']} with a worse level, {p['harmed_tracking_worse']} with worse tracking. Rank correlation of the MAE change with the change in level error "
            f"{p['rho_change_level']:.2f}, in tracking error {p['rho_change_tracking']:.2f}, and with the patient's distance from the source's mean SBP {p['rho_change_distance']:.2f}",
            f"- SD between patients of mean SBP: true {p['spread_of_means']['true']:.1f}, frozen {p['spread_of_means']['frozen']:.1f}, adapted {p['spread_of_means']['adapted']:.1f}",
            f"- With one initial reference: constant {c['constant']:.2f}, frozen {c['frozen']:.2f}, adapted {c['adapted']:.2f}; harmed {c['harmed']}, improved {c['improved']}", ""]


def judge(U, col, cfg, m):
    V = cfg.verification
    U = U[U[col].notna()] if col in U else U.iloc[:0]
    bad = U[col] > m
    r = {"scored": len(U), "harmful": int(bad.sum()), "harmful_patients": int(U.caseid[bad].nunique())}
    G = U.dropna(subset=list(SCORES)).copy()
    G["bad"] = G[col] > m
    r |= {"judged_by_all": len(G), "judged_harmful": int(G.bad.sum())}
    if G.bad.sum() >= V.min_events and G.caseid[G.bad].nunique() >= 5 and (~G.bad).sum() >= V.min_events:
        r["table"] = compare_auroc(G, SCORES, "bad", V.primary, cfg.seed).to_dict("records")
        r["rho_with_change"] = {s: float(G[s].corr(G[col], method="spearman")) for s in SCORES}
    return r


def judge_text(pair, tag, r, cfg):
    name = {"step": "candidate vs the model it replaces", "total": "candidate vs the frozen model"}[pair]
    how = {"raw": "as it is", "cal": "after one initial reference (exploratory)",
           "track": f"tracking only, each model's own mean error removed, harmful above {cfg.harm.track_mmhg:g} mmHg (exploratory)",
           "direction": f"only updates that changed the error by more than {cfg.harm.m_mmhg:g} mmHg: harmful or helpful? (exploratory)"}[tag]
    md = [f"**{name}, {how}:** {r['harmful']} of {r['scored']} updates harmful, from {r['harmful_patients']} patients; "
          f"{r['judged_by_all']} updates ({r['judged_harmful']} harmful) can be judged by every score", ""]
    if "table" not in r:
        return md + ["Too few harmful updates for an AUROC.", ""]
    kind = lambda s: "PAT" if s in PAT else "control" if s in CONTROL else "model-internal"
    md += [f"| Score | kind | AUROC (95% CI) | {cfg.verification.primary} minus this (95% CI) | rank correlation with the MAE change |", "|---|---|---|---|---|"]
    return md + [f"| {q['score']} | {kind(q['score'])} | {q['auroc']:.2f} ({q['ci'][0]:.2f}-{q['ci'][1]:.2f}) | {q['primary_minus_this']:+.2f} "
                 f"({q['difference_ci'][0]:+.2f} to {q['difference_ci'][1]:+.2f}) | {r['rho_with_change'][q['score']]:+.2f} |" for q in r["table"]] + [""]


def plot(out, R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T = [(f"{s} {m}: {k}", q["table"]) for s, v in out.items() for m, o in v.items() for k, q in o["auroc"].items() if "table" in q]
    if not T:
        T = [("no AUROC could be estimated", [])]
    n = len(T)
    fig, ax = plt.subplots(-(-n // 3), 3, figsize=(15, 3.6 * -(-n // 3)), squeeze=False)
    for x, (name, t) in zip(ax.flat, T):
        for i, q in enumerate(t):
            col = "tab:red" if q["score"] in PAT else "tab:gray" if q["score"] in CONTROL else "tab:blue"
            x.plot(q["ci"], [i, i], color=col); x.plot(q["auroc"], i, "o", color=col)
        x.set_yticks(range(len(t)), [q["score"] for q in t], fontsize=7)
        x.axvline(.5, color="k", lw=.7); x.set_xlim(0, 1); x.invert_yaxis(); x.set_title(name, fontsize=9)
    fig.suptitle("AUROC for harmful updates: PAT red, model-internal blue, controls gray")
    fig.tight_layout()
    fig.savefig(R / "phase6.png", dpi=100)


if __name__ == "__main__":
    main()
