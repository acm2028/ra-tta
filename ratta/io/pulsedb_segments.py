"""PulseDB per-patient segment files (v2_0, MATLAB v7.3): one struct array Subj_Wins
with one element per 10-s segment at 125 Hz. Fields are read only for the segments used."""
from __future__ import annotations

import re
from pathlib import Path

import h5py
import numpy as np

from ..signal.abp import window_targets
from ..signal.filters import model_input

BOX = "https://rutgers.box.com/shared/static/"
# 16 parts of PulseDB_MIMIC.zip, from https://github.com/pulselabteam/PulseDB (README, v2_0)
MIMIC_PARTS = [BOX + x for x in """
7l8n3tn9tr0602tdss1x7e3uliahlibp.001 zco48rvz5dog72970679foen6hct15c8.002 x22qpmelx6sz3wgkm5qyc0eis429361f.003
xj25sqnluiz6s4z8tzzm5phk00ohp6e8.004 dxus2lsoop02chaspnwipwrf0g4wmenr.005 rts6sj441laenm2sy1qcemg7ke4om3j6.006
vor4hjllld7a0c3nzef8uptbb4ut3koo.007 a2qg2p4ebyrooji3z88djlokji65tlf3.008 uh6kbiuqgnib5wakiv6o35gkpusyamc7.009
h6eyhkkx48pf3ce3th1clwj43hn98j5c.010 e93dp94hxpkas45yc59n289s2wvkafgi.011 iuvyuw7dmlxvbjvt53dj49wqn3gelqni.012
qxx6tjz8c3778601ib3icu6o1rranmc7.013 ip2ninwqj8437l9fyffjprnk90ptnx9k.014 yrtbo0lg8mjhaw624iw9bbhk1obbocwd.015
wmzndowgfa5xi3tvtqahxkld3ngdyjds.016""".split()]


def subject_id(member: str) -> str:
    return re.search(r"(p\d{6})\.mat$", member).group(1)


def even_order(n: int, k: int) -> np.ndarray:
    """k distinct indices spread evenly over 0..n-1 (all of them if n <= k)."""
    return np.arange(n) if n <= k else np.unique(np.linspace(0, n - 1, k).round().astype(int))


def read_subject(path: Path, n_keep: int, cfg) -> dict | None:
    """n_keep segments spread evenly over the patient's recordings, or None if fewer
    have a reliable BP target. The choice uses signal validity only, never BP level."""
    fs, L = cfg.window.fs_model, int(cfg.window.window_s * cfg.window.fs_model)
    with h5py.File(path, "r") as f:
        g = f["Subj_Wins"]
        ref = {k: g[k][()].ravel() for k in g}
        n = len(ref["SegSBP"])
        num = lambda k, i: float(np.asarray(f[ref[k][i]][()]).ravel()[0])
        txt = lambda k, i: "".join(chr(int(c)) for c in np.asarray(f[ref[k][i]][()]).ravel(order="F"))
        sig = lambda k, i: np.asarray(f[ref[k][i]][()], np.float64).ravel()
        if n < n_keep:
            return None
        rows, seen = [], set()
        k = cfg.mimic.n_candidates
        while True:
            for i in even_order(n, k):
                if i in seen:
                    continue
                seen.add(i)
                if "IncludeFlag" in ref and num("IncludeFlag", i) != 1:
                    continue
                e, p, a = sig("ECG_Raw", i), sig("PPG_Raw", i), sig("ABP_Raw", i)
                if min(len(e), len(p), len(a)) != L:
                    continue
                t = window_targets(a, fs, np.array([0]), L, cfg.targets)[0]
                if t["reject"] is None:
                    rows.append((int(i), e, p, t["sbp"], t["dbp"]))
            if len(rows) >= n_keep or len(seen) >= n:
                break
            k *= 2
        if len(rows) < n_keep:
            return None
        rows.sort(key=lambda r: r[0])
        rows = [rows[j] for j in even_order(len(rows), n_keep)]
        idx = [r[0] for r in rows]
        x, ok = model_input(np.stack([r[1] for r in rows]), np.stack([r[2] for r in rows]), cfg)
        if not ok.all():
            return None
        return {"x": x.astype(np.float16), "own": np.array([[r[3], r[4]] for r in rows], np.float32),
                "pulsedb": np.array([[num("SegSBP", i), num("SegDBP", i)] for i in idx], np.float32),
                "t_s": np.array([sig("T", i)[0] for i in idx], np.float64) if "T" in ref else np.full(len(idx), np.nan),
                "segment": np.array(idx, np.int32), "case": np.array([txt("CaseID", i) for i in idx]),
                "n_available": n, "n_checked": len(seen), "age": num("Age", idx[0]), "gender": txt("Gender", idx[0])}
