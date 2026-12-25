"""Test D: people who wear the sensors for a day (Aurora-BP), and its preparation on hospital development patients.

A person is a series of short recordings, each with one cuff reading. Predictions are averaged over the windows of
a recording and compared with its cuff reading. Everything after the first update is scored. The unit is the person.

    --group select   hospital development patients cut down to the same pattern: which smaller update to use
    --group dev      the same patients with the chosen settings and all methods (rehearsal of the test's own code)
    --group final    Aurora-BP, once; stops while aurora.locked is empty in the config

--signals ppg: the ECG channel is set to zero for everybody, as in 15% of the training segments, and the source
statistics of SSA are computed again from training patients without their ECG. Quality is judged on the PPG alone.
--signals mixed (Aurora-BP only): updates learn only from windows with a proper ECG and PPG; every window with a good PPG
is read, with its ECG if that is proper and with the ECG channel at zero if not. Settings and statistics of `both`.

Scenarios: d (surgery models; tried on ICU patients) and d_icu (ICU models; tried on surgery patients).
Methods, harm and the cuff check are those of the final test (script 21).

    python scripts/23_wearable_test.py --group select
"""
from __future__ import annotations

import argparse
import itertools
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
from ratta.model import source_statistics  # noqa: E402
from ratta.tta import recording_schedule, run_stream  # noqa: E402

SOURCE = {"d": "vitaldb", "d_icu": "mimic"}
PRIMARY = {"d": "ssa_a", "d_icu": "ssa_b"}                                          # those of tests B and A
NAME = {"both": "ECG and PPG", "ppg": "PPG only", "mixed": "PPG, with the ECG only where it is proper"}
TITLE = {"select": "", "dev": "Rehearsal", "final": "TEST D"}
WHO = {"dev": {"d": "surgery models on ICU development patients, cut down", "d_icu": "ICU models on surgery development patients, cut down"},
       "final": {"d": "surgery models on people wearing the sensors for a day", "d_icu": "ICU models on people wearing the sensors for a day (extra)"}}


def load(name):
    s = util.spec_from_file_location("w" + name[:2], Path(__file__).with_name(name))
    m = util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def cut_down(d, A):
    """A hospital patient as spot recordings: A.recordings recordings of A.windows neighbouring windows, spread
    evenly. The reference of a recording is one number, the mean over its scored windows."""
    n, w = len(d["ok"]), A.windows
    s = np.unique(np.round(np.linspace(0, n - w, A.recordings)).astype(int))
    s = s[np.r_[True, np.diff(s) >= w]]
    i = (s[:, None] + np.arange(w)).ravel()
    rec, ok = np.repeat(np.arange(len(s)), w), d["ok"][i]
    y = np.stack([d["y"][i][(rec == r) & ok].mean(0) if ((rec == r) & ok).any() else np.full(2, np.nan) for r in range(len(s))])
    return {"x": d["x"][torch.as_tensor(i, device=d["x"].device)], "rec": rec, "clean": d["clean"][i], "ok": ok, "y": y.astype(np.float32)}


def blank_ecg(x):
    x = x.clone()
    x[:, 0] = 0
    return x


@torch.no_grad()
def statistics_without_ecg(model, source, cfg, split, dev, cache):
    """Source statistics of the features when no ECG is given, from the model's own training patients."""
    if source not in cache:
        T = load("10_train_frozen.py")
        cache.clear()
        cache[source] = torch.as_tensor((T.load_mimic if source == "mimic" else T.load_vitaldb)(cfg, split)[0][0]).to(dev)
    X = cache[source]
    return source_statistics(model, (blank_ecg(X[i:i + 2048].float()) for i in range(0, len(X), 2048)))


def hospital(W, scen, split, cfg, dev, ppg):
    if scen == "d":
        with np.load(W / "train" / "mimic.npz") as f:
            D = load("17_opposite_direction.py").patients({q: f[q] for q in ("subject", "segment", "t_s", "pulsedb", "own", "x")}, split, cfg, dev, "dev")[0]
    else:
        D = load("14_unconditional_tta.py").streams(W, split, cfg, dev, "dev")
    D = {c: cut_down(d, cfg.aurora) for c, d in D.items()}
    return {c: {**d, "x": blank_ecg(d["x"])} for c, d in D.items()} if ppg else D


def aurora(W, dev, signals):
    D = {}
    for f in sorted((W / "aurora").glob("*.npz")):
        d = np.load(f)
        x, clean, ok = torch.as_tensor(d["x"]).to(dev).float(), d["level" if signals != "ppg" else "level_ppg"] == 2, d["level" if signals == "both" else "level_ppg"] >= 1
        if signals != "both":                                                          # ppg: nobody's ECG; mixed: only a proper ECG
            x = torch.where(torch.as_tensor((signals == "mixed") & (d["level"] >= 1), device=dev)[:, None, None], x, blank_ecg(x))
        D[f.stem] = {"x": x, "rec": d["rec"], "clean": clean, "ok": ok, "y": d["y"]}
    return D


def by_recording(P, d):
    """Mean prediction over the usable windows of each recording; NaN without one."""
    n = len(d["y"])
    w = np.bincount(d["rec"], d["ok"], n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.stack([np.bincount(d["rec"], np.where(d["ok"], P[:, j], 0), n) / w for j in (0, 1)], 1)


def prepare(D, batch, A):
    """Schedule, scored recordings and the cuff reading before each update: the last usable recording before it."""
    out = {}
    for c, d in D.items():
        good = np.isfinite(d["y"]).all(1) & (np.bincount(d["rec"], d["ok"], len(d["y"])) > 0)
        u = recording_schedule(d["clean"], d["rec"], batch, batch // 2)
        if not u:
            continue
        first = [d["rec"][q["t"]] for q in u]                                          # recording in which update j comes into force
        before = [np.flatnonzero(good[:r]) for r in first]
        e = np.flatnonzero(good & (np.arange(len(good)) >= first[0]))
        if len(before[0]) and len(e) >= A.min_scored:
            Y = d["y"][d["rec"]]
            out[c] = {**d, "good": good, "sch": {"updates": u}, "eval": e, "Y": Y, "ends": [q["t"] for q in u] + [len(d["rec"])],
                      "refs": [np.flatnonzero((d["rec"] == b[-1]) & d["ok"]) for b in before]}
    return out


def select(D0, models, scen, cfg):
    """Mean error of every setting, on the recordings after the first update of the largest batch."""
    A, rows = cfg.aurora, []
    big = prepare(D0, max(A.batch), A)
    sets = {b: prepare({c: D0[c] for c in big}, b, A) for b in A.batch}
    ids = [c for c in big if all(c in s for s in sets.values())]
    for seed, (model, k) in models.items():
        for c in ids:
            x, e, y = big[c]["x"], big[c]["eval"], big[c]["y"]
            with torch.no_grad():
                z = model.encoder(x)
                F = by_recording((model.head(model.adapter(z)) * model.y_sd + model.y_mean).cpu().numpy(), big[c])[e]
            f = np.abs(F - y[e]).mean(0)
            rows.append({"patient": c, "seed": seed, "batch": 0, "method": "frozen", "lr": 0., "steps": 0, "var_frac": 0., "sbp": f[0], "dbp": f[1], "moved": 0.})
            for b in A.batch:
                for m, g in A.grid.items():
                    for v in itertools.product(*g.values()):
                        s = dict(zip(g, v))
                        P = run_stream(model, k["ssa"], x, sets[b][c]["sch"], m, s["lr"], s["steps"], s["var_frac"], mask=(cfg.train.mask_frac, cfg.train.mask_patch), seed=seed, z=z)[0]
                        P = by_recording(P, big[c])[e]
                        q = np.abs(P - y[e]).mean(0)
                        rows.append({"patient": c, "seed": seed, "batch": b, "method": m, **s, "sbp": q[0], "dbp": q[1], "moved": float(np.abs(P - F)[:, 0].mean())})
        print(f"  {scen} seed {seed}: {len(ids)} of {len(D0)} patients", flush=True)
    T, key = pd.DataFrame(rows), ["batch", "method", "lr", "steps", "var_frac"]
    P = T.groupby(["patient"] + key, as_index=False)[["sbp", "dbp", "moved"]].mean()
    P = P.merge(P[P.method == "frozen"][["patient", "sbp", "dbp"]], on="patient", suffixes=("", "_f"))
    P["harmed"] = ((P.sbp - P.sbp_f > cfg.harm.h_mmhg) | (P.dbp - P.dbp_f > cfg.harm.h_mmhg))
    P["error"], P["change"] = P.sbp + P.dbp, P.sbp + P.dbp - P.sbp_f - P.dbp_f
    G = P.groupby(key, as_index=False).agg(patients=("patient", "size"), error=("error", "mean"), change=("change", "mean"), harmed=("harmed", "mean"), moved=("moved", "mean"))
    G["updates"] = [0 if b == 0 else float(np.median([len(sets[b][c]["sch"]["updates"]) for c in ids])) for b in G.batch]
    return G


def pick(G, batch):
    out = {}
    for m in ("ssa_a", "ssa_b", "ssl", "bn"):
        r = G[(G.batch == batch) & (G.method == m)].sort_values("error", kind="stable").iloc[0]
        out[m] = {"lr": float(r.lr), "steps": int(r.steps), "var_frac": float(r.var_frac)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--group", choices=tuple(TITLE), required=True)
    ap.add_argument("--net", choices=("resnet", "inception"), default="resnet")
    ap.add_argument("--signals", choices=("both", "ppg", "mixed"), default="both")
    ap.add_argument("--scenario", nargs="+", choices=tuple(SOURCE), default=["d", "d_icu"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    cfg, dev, T0 = load_config(a.config), "cuda" if torch.cuda.is_available() else "cpu", time.time()
    W, A = Path(cfg.paths.work_dir), cfg.aurora
    ppg, tag, cache = a.signals == "ppg", "" if a.signals == "both" else f"_{a.signals}", {}
    if a.signals == "mixed" and a.group != "final":
        sys.exit("hospital patients have a proper ECG throughout: `mixed` exists only for Aurora-BP and uses the settings of `both`")
    choice = W / "reports" / f"wearable_choice{tag}.json"
    if a.group == "final" and A.locked is None:
        sys.exit("the rules of test D are not locked yet: aurora.locked is still empty")
    split, S14, S21 = load_split(W), load("14_unconditional_tta.py"), load("21_final_test.py")

    def models(scen):
        out = {}
        for s in a.seeds:
            m, k = S14.load_model(W / "models" / f"{SOURCE[scen]}_{cfg.final.models[a.net][SOURCE[scen]]}_seed{s}.pt", split, dev)
            assert k["source"] == SOURCE[scen]
            out[s] = (m, {**k, "ssa": statistics_without_ecg(m, k["source"], cfg, split, dev, cache)} if ppg else k)
        return out

    if a.group == "select":
        R, md = {}, [f"# Test D, preparation: which smaller update? Signals: {NAME[a.signals]}", ""]
        for scen in ("d", "d_icu"):                                                     # the batch is chosen on d first
            G = select(hospital(W, scen, split, cfg, dev, ppg), models(scen), scen, cfg)
            G.to_csv(work_path(cfg, "reports", f"wearable_select{tag}_{scen}.csv"), index=False)
            if scen == "d":
                q = G[G.method == PRIMARY["d"]].sort_values("error", kind="stable").iloc[0]
                R["batch"] = int(q.batch)
            R[scen] = pick(G, R["batch"])
            md += [f"## {WHO['dev'][scen]}: {int(G.patients.max())} patients, seeds {', '.join(map(str, a.seeds))}", "", "| batch | update | lr or weight | steps | updates | SBP + DBP error | change | harmed | SBP moved by | chosen |", "|" + "---|" * 10]
            for r in G.sort_values(["batch", "method", "lr", "steps"]).itertuples():
                c = r.batch == R["batch"] and r.method in R[scen] and R[scen][r.method]["steps"] == r.steps and R[scen][r.method]["lr"] == r.lr
                md.append(f"| {r.batch or '-'} | {r.method} | {r.lr:g} | {r.steps} | {r.updates:g} | {r.error:.2f} | {r.change:+.2f} | {r.harmed:.0%} | {r.moved:.1f} | {'yes' if c else ''} |")
            md.append("")
        choice.parent.mkdir(exist_ok=True)
        choice.write_text(json.dumps(R, indent=1))
        md += ["Chosen by the rules in the config:", "", "```", json.dumps(R), "```"]
        work_path(cfg, "reports", f"wearable_select{tag}.md").write_text("\n".join(md))
        print("\n".join(md), f"\n({time.time() - T0:.0f} s)")
        return

    L = json.loads(choice.read_text()) if a.group == "dev" else json.loads(json.dumps(A.locked))["both" if a.signals == "mixed" else a.signals]
    md = [f"# {TITLE[a.group]}: {a.net}, {NAME[a.signals]}, seeds {', '.join(map(str, a.seeds))}, batch {L['batch']}", ""]
    for scen in a.scenario:
        D0 = aurora(W, dev, a.signals) if a.group == "final" else hospital(W, scen, split, cfg, dev, ppg)
        D, rows = prepare(D0, L["batch"], A), []
        if not D:
            sys.exit(f"{scen}: nobody can be scored")
        info = pd.DataFrame({c: {"true_sbp": d["y"][d["good"], 0].mean(), "updates": len(d["refs"]), "scored": len(d["eval"])} for c, d in D.items()}).T
        print(f"{scen} {a.net}: {len(D)} of {len(D0)} people scored, {int(info.updates.sum())} updates per method, median {info.scored.median():g} scored recordings ({time.time() - T0:.0f} s)", flush=True)
        for seed, (model, k) in models(scen).items():
            for c, d in D.items():
                P = S21.one_patient(model, k, {**d, "y": d["Y"]}, L[scen], cfg, seed, np.zeros(2))
                P = {m: by_recording(v, d) for m, v in P.items() if "_noisy" not in m}
                F = P["frozen"][d["eval"]]
                for r in S21.errors({"eval": d["eval"], "y": d["y"]}, P, cfg):
                    rows.append({"patient": c, "seed": seed, **r, "moved": float(np.abs(P[r["method"]][d["eval"]] - F)[:, 0].mean())})
            print(f"  seed {seed}: {time.time() - T0:.0f} s", flush=True)
        T, name = pd.DataFrame(rows), f"wearable_{a.group}{tag}_{a.net}_{scen}"
        T.to_parquet(work_path(cfg, "reports", f"{name}.parquet"), index=False)
        J = S21.judge(T, info, cfg, scen, float(k["y_mean"][0]), S14.exact_ci)
        for m, v in T.groupby("method").moved.mean().items():
            J["methods"][m]["moved"] = float(v)
        md += S21.table(WHO[a.group][scen], J, {"found": len(D0), "readings_median": info.updates.median()}, PRIMARY[scen], cfg.final.gate_locked)
        md += ["Mean size of the change an update makes to SBP: " + ", ".join(f"{m} {J['methods'][m]['moved']:.1f} mmHg" for m in L[scen]) + ".", ""]
        work_path(cfg, "reports", f"{name}.json").write_text(json.dumps(J, indent=1))
        del D, D0
    work_path(cfg, "reports", f"wearable_{a.group}{tag}_{a.net}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
