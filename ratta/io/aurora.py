"""Aurora-BP (Microsoft, Zenodo record 19099166): tables and waveforms as described in the dataset's documentation.

The data are under a data use agreement: only the principal investigator and people under their direct supervision,
research only, no passing on, no joining with other data. Nothing read here may go to GitHub or into a log except
numbers summed over many people.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

FS = 500
COLUMNS = ["pid", "phase", "measurement", "date_time", "sbp", "dbp", "waveform_file_path", "waveforms_generated"]


def read_measurements(tsv, cfg) -> pd.DataFrame:
    """One row per measurement that has a waveform file and a plausible cuff reading, in time order per person."""
    M = pd.read_csv(tsv, sep="\t", dtype={"pid": str, "phase": str, "measurement": str, "date_time": str, "waveform_file_path": str})
    missing = [c for c in COLUMNS if c not in M]
    if missing:
        raise KeyError(f"{tsv}: no column {missing}; there are {list(M)}")
    M = M[COLUMNS].copy()
    four = M.date_time.dropna().str.match(r"\d{4}-").all()                    # the documentation says two digits, the file has four
    M["time"] = pd.to_datetime(M.date_time, format="%Y-%m-%d %H:%M:%S" if four else "%y-%m-%d %H:%M:%S")
    has = M.waveforms_generated.astype(float).eq(1) & M.waveform_file_path.notna()
    (a, b), (c, d) = cfg.targets.sbp_range, cfg.targets.dbp_range
    bp = M.sbp.between(a, b) & M.dbp.between(c, d) & (M.sbp - M.dbp >= cfg.targets.min_pulse_pressure)
    M.attrs["counts"] = {"measurements": len(M), "people": int(M.pid.nunique()), "with_waveform": int(has.sum()), "with_waveform_and_bp": int((has & bp).sum())}
    return M[has & bp].sort_values(["pid", "time", "measurement"], kind="stable").reset_index(drop=True)


class Waveforms:
    """Reads single files out of the archive, so nothing has to be unpacked."""

    def __init__(self, archive):
        self.dir = Path(archive).is_dir()
        self.z = None if self.dir else zipfile.ZipFile(archive)
        names = map(str, Path(archive).rglob("*.tsv")) if self.dir else (n for n in self.z.namelist() if n.endswith(".tsv"))
        self.members = {n.rsplit("/", 1)[-1]: n for n in names}

    def read(self, rel: str) -> dict:
        """{ecg, ppg} at 500 Hz; NaN where a sample is missing."""
        name = rel.replace("\\", "/").rsplit("/", 1)[-1]
        src = self.members[name] if self.dir else io.BytesIO(self.z.read(self.members[name]))
        T = pd.read_csv(src, sep="\t", usecols=["t", "ekg", "optical"], dtype=np.float64)
        dt = np.median(np.diff(T.t.values)) if len(T) > 1 else np.nan
        if len(T) > 1 and abs(dt * FS - 1) > .01:
            raise ValueError(f"a waveform file has a time step of {dt:.5f} s instead of {1 / FS}")
        return {"ecg": T.ekg.values, "ppg": T.optical.values}


def window_starts(n: int, L: int, k: int, min_step: int) -> np.ndarray:
    """Up to k windows of L samples, spread from the start of a recording to its end."""
    if n < L:
        return np.zeros(0, int)
    k = min(k, 1 + (n - L) // min_step)
    return np.round(np.linspace(0, n - L, k)).astype(int) if k > 1 else np.array([(n - L) // 2])
