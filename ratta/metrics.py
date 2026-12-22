"""Per-subject BP error (plan 7.3): accuracy, offset and tracking kept apart."""
from __future__ import annotations

import numpy as np
import pandas as pd

OUT = ("sbp", "dbp")


def subject_metrics(y: np.ndarray, p: np.ndarray, ref: np.ndarray, minute: np.ndarray | None = None) -> dict:
    """y, p: (n, 2) reference and prediction in mmHg; ref: training-set medians."""
    r = {"n": len(y)}
    for j, o in enumerate(OUT):
        e = p[:, j] - y[:, j]
        r[f"{o}_mae"] = np.abs(e).mean()
        r[f"{o}_rmse"] = np.sqrt((e ** 2).mean())
        r[f"{o}_offset"] = e.mean()
        r[f"{o}_track_mae"] = np.abs(e - e.mean()).mean()
        r[f"{o}_ref_mae"] = np.abs(ref[j] - y[:, j]).mean()
        r[f"{o}_ref_track_mae"] = np.abs(y[:, j] - y[:, j].mean()).mean()      # a constant prediction
        r[f"{o}_change_rho"] = np.nan
        if minute is not None:
            m = pd.DataFrame({"m": minute, "y": y[:, j], "p": p[:, j]}).groupby("m").median()
            adj = np.diff(m.index.values) == 1
            if adj.sum() >= 30:
                r[f"{o}_change_rho"] = m.y.diff().iloc[1:][adj].corr(m.p.diff().iloc[1:][adj], method="spearman")
    return r


def summarize(S: pd.DataFrame, n_boot=5000, seed=0) -> dict:
    """Mean over subjects with a patient-level bootstrap interval; relative MAE < 1 beats the median reference."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(S), (n_boot, len(S)))
    out = {"subjects": len(S), "windows": int(S.n.sum())}
    ci = lambda b: [float(v) for v in np.percentile(b, [2.5, 97.5])]
    for o in OUT:
        a, r = S[f"{o}_mae"].values, S[f"{o}_ref_mae"].values
        t, c = S[f"{o}_track_mae"].values, S[f"{o}_ref_track_mae"].values
        out[o] = {"mae": float(a.mean()), "mae_ci": ci(a[idx].mean(1)), "reference_mae": float(r.mean()),
                  "relative_mae": float(a.mean() / r.mean()), "relative_mae_ci": ci(a[idx].mean(1) / r[idx].mean(1)),
                  "share_better_than_reference": float((a < r).mean()),
                  "abs_offset": float(S[f"{o}_offset"].abs().mean()), "tracking_mae": float(t.mean()),
                  "relative_tracking_mae": float(t.mean() / c.mean()), "relative_tracking_ci": ci(t[idx].mean(1) / c[idx].mean(1)),
                  "change_rho_median": float(S[f"{o}_change_rho"].median())}
    return out
