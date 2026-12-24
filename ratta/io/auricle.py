"""Auricle records (PhysioNet, version 1.0.1): one .dat with all channels at 1 kHz, WFDB format 32."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

LINE = re.compile(r"^(\S+)\s+(\d+)\s+([-\d.eE+]+)\(([-\d]+)\)/(\S+)\s.*\s(\S+)$")


def read_header(hea: Path) -> dict:
    rows = [r for r in Path(hea).read_text().splitlines() if r.strip() and not r.startswith("#")]
    name, n_sig, fs, n = rows[0].split()[:4]
    ch = []
    for r in rows[1:1 + int(n_sig)]:
        m = LINE.match(r)
        if not m or m[2] != "32":
            raise ValueError(f"{hea}: unexpected signal line: {r[:80]}")
        ch.append({"file": m[1], "gain": float(m[3]), "baseline": int(m[4]), "unit": m[5], "name": m[6]})
    if len(ch) != int(n_sig) or len({c["file"] for c in ch}) != 1:
        raise ValueError(f"{hea}: {len(ch)} of {n_sig} signals read, or more than one file")
    return {"name": name, "fs": float(fs), "n": int(n), "channels": ch}


def read_record(hea: Path, names: list[str]) -> tuple[dict, float]:
    """{channel: values in physical units}, NaN where the sample is marked invalid."""
    h = read_header(hea)
    k = {c["name"]: i for i, c in enumerate(h["channels"])}
    missing = [n for n in names if n not in k]
    if missing:
        raise KeyError(f"{hea}: no channel {missing}; there are {sorted(k)}")
    raw = np.memmap(Path(hea).with_name(h["channels"][0]["file"]), dtype="<i4", mode="r")
    if len(raw) != h["n"] * len(k):
        raise ValueError(f"{hea}: {len(raw)} values, expected {h['n']} x {len(k)}")
    raw, out = raw.reshape(h["n"], len(k)), {}
    for n in names:
        c, v = h["channels"][k[n]], np.array(raw[:, k[n]])
        out[n] = np.where(v == -2 ** 31, np.nan, (v.astype(np.float64) - c["baseline"]) / c["gain"])
    return out, h["fs"]
