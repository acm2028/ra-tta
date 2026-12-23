"""Scores that try to tell, without labels, whether a candidate update is harmful (plan 5.9, 7.4).
Every score is oriented so that a higher value means 'more likely harmful'."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr


def paired_changes(minute, *cols):
    """Changes between neighbouring verification minutes (two minutes apart)."""
    minute = np.asarray(minute)
    ok = np.diff(minute) == 2
    return [np.diff(np.asarray(c, float))[ok] for c in cols]


def rank_agreement(dy, dw):
    if len(dy) < 6 or np.ptp(dw) == 0:
        return np.nan
    return 0.0 if np.ptp(dy) == 0 else float(spearmanr(dy, dw)[0])      # a flat prediction follows nothing


def direction_agreement(dy, dw, dead):
    k = np.abs(dw) > dead
    return float((np.sign(dy[k]) == np.sign(dw[k])).mean()) if k.sum() >= 6 else np.nan


def witness_scores(minute, cand, ref, w, dead, name) -> dict:
    """Plan measures A, D and R from per-minute medians of the two models' SBP and of the witness."""
    dc, dr, dw = paired_changes(minute, cand, ref, w)
    ac, ar = rank_agreement(dc, dw), rank_agreement(dr, dw)
    mad = lambda v: np.median(np.abs(v - np.median(v))) if len(v) else np.nan
    out = {f"{name}_rank": ar - ac, f"{name}_rank_absolute": -ac,
           f"{name}_direction": direction_agreement(dr, dw, dead) - direction_agreement(dc, dw, dead)}
    if name == "pat":
        out["amplitude"] = abs(np.log(max(mad(dc), .05) / max(mad(dr), .05))) if len(dc) >= 6 else np.nan
    return out


def auroc(score, bad) -> float:
    score, bad = np.asarray(score, float), np.asarray(bad, bool)
    n1, n0 = bad.sum(), (~bad).sum()
    if not n1 or not n0:
        return np.nan
    return float((rankdata(score)[bad].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def compare_auroc(U: pd.DataFrame, scores, bad: str, primary: str, seed: int, n_boot=2000) -> pd.DataFrame:
    """AUROC per score with a patient-level bootstrap, and the primary score minus each other
    score on the same resamples. U holds only updates every score could judge."""
    rng = np.random.default_rng(seed)
    g = [d for _, d in U.groupby("caseid")]
    B = {s: [] for s in scores}
    X = [(d[list(scores)].values, d[bad].values) for d in g]
    for _ in range(n_boot):
        i = rng.integers(0, len(g), len(g))
        x, y = np.concatenate([X[k][0] for k in i]), np.concatenate([X[k][1] for k in i])
        if y.any() and not y.all():
            for j, s in enumerate(scores):
                B[s].append(auroc(x[:, j], y))
    q = lambda v: [float(t) for t in np.percentile(v, [2.5, 97.5])]
    rows = []
    for s in scores:
        d = np.array(B[primary]) - np.array(B[s])
        rows.append({"score": s, "auroc": auroc(U[s], U[bad]), "ci": q(B[s]), "primary_minus_this": auroc(U[primary], U[bad]) - auroc(U[s], U[bad]),
                     "difference_ci": q(d)})
    return pd.DataFrame(rows)
