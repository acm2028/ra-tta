import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_opposite import script  # noqa: E402

S = script("25_paper_statistics.py")


def test_groups_merge_until_large_enough():
    x = np.r_[np.full(3, -35), np.full(20, -5), np.full(4, 5), np.full(30, 15), 40.]
    g, e = S.groups(x, [-np.inf, -30, -20, -10, 0, 10, 20, 30, np.inf])
    n = np.bincount(g)
    assert n.min() >= 10 and n.sum() == len(x) and e[0] == -np.inf and e[-1] == np.inf and sorted(e) == e
    assert all((x[g == k] >= e[k]).all() and (x[g == k] < e[k + 1]).all() for k in range(len(e) - 1))


def test_describe_on_known_changes():
    rng, n = np.random.default_rng(0), 60
    true = pd.DataFrame({"sbp": 120 + np.linspace(-40, 40, n), "dbp": 70.}, index=[f"p{i:02d}" for i in range(n)])
    far = (true.sbp - 120).abs().values
    rows = []
    for s in range(3):
        for i, c in enumerate(true.index):
            rows += [{"patient": c, "seed": s, "method": "frozen", "sbp_mae": 10., "dbp_mae": 5., "sbp_level": 8., "sbp_tracking": 5.},
                     {"patient": c, "seed": s, "method": "u", "sbp_mae": 10 + (4. if far[i] > 25 else -3.), "dbp_mae": 5 + (3. if i < 6 else 0.), "sbp_level": 8 + (4. if far[i] > 25 else -3.), "sbp_tracking": 5.}]
    q = S.describe(pd.DataFrame(rows), true, 120., "u", 65.)
    assert q["post_hoc_dbp"]["dbp_harmed"] == 6 and q["post_hoc_dbp"]["auroc_dbp_distance_for_dbp_harm"] is None and sum(r["n"] for r in q["post_hoc_dbp"]["by_signed_distance"]) == n
    assert S.constant_error({"a": np.array([[110., 60.], [130., 70.]]), "b": np.array([[120., 65.]])}, np.array([120., 60.])) == {"sbp_mae": 5., "dbp_mae": 5., "n": 2}
    k = int((far > 25).sum())
    assert q["harmed"] == k and q["harmed_both"] == 6 and q["harmed_sbp_only"] == k - 6 and q["harmed_dbp_only"] == 0 and q["improved"] == n - k and q["neither"] == 0
    assert q["auroc_distance_sbp"] == 1 and q["seeds"] == {"harmed_per_seed": [k] * 3, "in_every_seed": k, "in_at_least_one": k}
    assert sum(q["histogram"]["sbp"]) == n and q["histogram"]["sbp"][list(S.EDGES).index(4)] == k                     # the bin [4, 5)
    assert q["thresholds"]["3"][0] == pytest.approx(k / n) and q["thresholds"]["4"] == [0, 0] and q["post_hoc_level"]["spearman_error_change_with_level_change"] == pytest.approx(1)
    assert sum(r["n"] for r in q["by_signed_distance"]) == n and all(r["n"] >= 10 for r in q["by_signed_distance"]) and [r["sbp_harmed"] for r in q["third_of_distance"]][0] == 0
