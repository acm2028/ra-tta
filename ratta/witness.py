"""Witness variants 1-3 (plan 5.8) and per-patient concordance with SBP changes.

Works on the per-minute tables of phase 2. Everything is within-record. Direction
weights for variants 2-3 use reference SBP of OTHER development patients only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def prepare(M: pd.DataFrame, cfg_w) -> pd.DataFrame | None:
    """Clean one record and mark its calibration period (first t_cal_min qualifying
    minutes). None if fewer than n_cal_min minutes qualify (witness abstains)."""
    k = cfg_w["fiducial"]
    M = M.sort_values("minute").reset_index(drop=True)
    M["pat"] = M[f"pat_{k}"].where(~M.timing_flag.astype(bool))
    ok = M[f"n_{k}"] >= cfg_w["n_min_beats_per_minute"]
    if ok.sum() < cfg_w["n_cal_min"]:
        return None
    last = M.minute[ok].iloc[min(cfg_w["t_cal_min"], ok.sum()) - 1]
    M["calibration"] = (M.minute <= last) & ok
    M["online"] = M.minute > last
    return M


def center_scale(M: pd.DataFrame, feats) -> dict:
    c = M[M.calibration]
    out = {}
    for f in feats:
        x = c[f].dropna()
        m = x.median() if len(x) else np.nan
        out[f] = (float(m), float((x - m).abs().median()) if len(x) else np.nan)
    return out


def standardize(M: pd.DataFrame, cs: dict, floors: dict) -> pd.DataFrame:
    return pd.DataFrame({f: (M[f] - m) / max(s, floors[f]) if np.isfinite(m) else np.nan
                         for f, (m, s) in cs.items()}, index=M.index)


def concordance(minute, x, sbp, cfg_w) -> tuple[float, int]:
    """Spearman of consecutive-minute changes; NaN (not zero) with too few pairs or flat SBP."""
    minute, x, sbp = (np.asarray(v, float) for v in (minute, x, sbp))
    ok = np.isfinite(x) & np.isfinite(sbp)
    minute, x, sbp = minute[ok], x[ok], sbp[ok]
    adj = np.diff(minute) == 1
    dx, ds = np.diff(x)[adj], np.diff(sbp)[adj]
    if len(dx) < cfg_w["min_pairs"] or np.median(np.abs(ds)) < cfg_w["min_sbp_change"] or np.ptp(dx) == 0:
        return np.nan, int(len(dx))
    return float(spearmanr(dx, ds)[0]), int(len(dx))


def weights(R: pd.DataFrame, cfg_w) -> dict:
    """beta_k = median over patients of rho_k,p, kept only by the plan's keep rule."""
    out = {}
    for f in R.columns:
        r = R[f].dropna()
        if len(r) < cfg_w["min_patients_beta"]:
            continue
        b = float(r.median())
        if abs(b) >= cfg_w["beta_min"] and (np.sign(r) == np.sign(b)).mean() >= cfg_w["sign_match_min"]:
            out[f] = b
    return out


def combine(Z: pd.DataFrame, beta: dict, need: tuple = ()) -> pd.Series:
    """Weighted mean of standardized features; missing features are dropped and the
    rest rescaled if they carry at least half of the total weight."""
    if not beta or any(f not in beta for f in need):
        return pd.Series(np.nan, index=Z.index)
    b = pd.Series(beta)
    X = Z[b.index]
    have = X.notna().mul(b.abs(), axis=1).sum(axis=1)
    w = X.mul(b, axis=1).sum(axis=1, min_count=1) / have.where(have > 0)
    w = w.where(have >= 0.5 * b.abs().sum())
    for f in need:
        w = w.where(X[f].notna())
    return w


def bootstrap_median(x, n_boot: int, seed: int) -> tuple[float, float]:
    """95% percentile interval of the median, resampling patients."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = np.median(x[rng.integers(0, len(x), (n_boot, len(x)))], axis=1)
    return tuple(float(v) for v in np.percentile(b, [2.5, 97.5]))
