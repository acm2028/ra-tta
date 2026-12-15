"""Lazy reader for PulseDB Subset files (MATLAB v7.3 = HDF5).

mat73.loadmat reads a whole file into RAM (the VitalDB training subset is many GB
in float64), so this module reads fields lazily with h5py and pulls the Signals
array in blocks. Nothing about field names or channel order is assumed: the
inspector reports them, and channel roles are checked from the data itself.

MATLAB stores arrays column-major, so an N x 3 x 1250 MATLAB array appears in
HDF5 as (1250, 3, N). `read_signals` returns (k, C, L) in MATLAB orientation.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import h5py
import numpy as np


def _mclass(obj) -> str:
    v = obj.attrs.get("MATLAB_class", b"")
    return v.decode() if isinstance(v, bytes) else str(v)


def _decode_char(arr: np.ndarray) -> str:
    a = np.asarray(arr).ravel(order="F")
    return "".join(chr(int(c)) for c in a if int(c) != 0)


@dataclass
class FieldInfo:
    name: str
    shape: tuple
    dtype: str
    matlab_class: str


class PulseDBSubset:
    def __init__(self, path: str | Path, group: str = "Subset"):
        self.path = Path(path)
        self.f = h5py.File(self.path, "r")
        if group not in self.f:
            tops = [k for k in self.f.keys() if not k.startswith("#")]
            raise KeyError(f"group '{group}' not in {self.path.name}; top-level keys: {tops}")
        self.g = self.f[group]
        self._n = None

    # ---------- inspection ----------
    def fields(self) -> list[FieldInfo]:
        out = []
        for k, ds in self.g.items():
            if isinstance(ds, h5py.Dataset):
                out.append(FieldInfo(k, tuple(ds.shape), str(ds.dtype), _mclass(ds)))
            else:
                out.append(FieldInfo(k, (), "group", _mclass(ds)))
        return out

    @property
    def n(self) -> int:
        """Number of segments: the most common long dimension across 1-D-like fields."""
        if self._n is None:
            cands = []
            for fi in self.fields():
                if len(fi.shape) == 2 and 1 in fi.shape:
                    cands.append(max(fi.shape))
            if not cands:
                raise ValueError("cannot infer segment count")
            vals, counts = np.unique(cands, return_counts=True)
            self._n = int(vals[np.argmax(counts)])
        return self._n

    # ---------- per-segment vectors ----------
    def read_vector(self, name: str):
        """Numeric field -> 1-D float array; cell/char field -> list[str]."""
        ds = self.g[name]
        mc = _mclass(ds)
        if ds.dtype == h5py.ref_dtype or mc == "cell":
            refs = np.asarray(ds[()]).ravel(order="F")
            out = []
            for r in refs:
                obj = self.f[r]
                val = obj[()]
                if _mclass(obj) == "char" or obj.dtype == np.uint16:
                    out.append(_decode_char(val))
                else:
                    v = np.asarray(val).ravel()
                    out.append(v[0] if v.size == 1 else v)
            return out
        arr = ds[()]
        if mc == "char":  # N x 1 char array (one character per segment)
            a = np.asarray(arr)
            if a.ndim == 2 and self.n in a.shape:
                a = a.reshape(-1) if 1 in a.shape else a
                return [chr(int(c)) for c in a]
            return [_decode_char(a)]
        return np.asarray(arr, dtype=np.float64).ravel(order="F")

    # ---------- signals ----------
    def _seg_axis(self, name: str) -> int:
        shape = self.g[name].shape
        axes = [i for i, s in enumerate(shape) if s == self.n]
        if len(axes) != 1:
            raise ValueError(f"cannot locate segment axis of {name} {shape} (n={self.n})")
        return axes[0]

    def signal_shape(self, name: str) -> tuple[int, int, int]:
        """(n, C, L) in MATLAB orientation."""
        ds = self.g[name]
        ax = self._seg_axis(name)
        mshape = list(reversed(ds.shape))              # MATLAB orientation
        mshape.pop(ds.ndim - 1 - ax)
        return (self.n, *mshape) if len(mshape) == 2 else (self.n, 1, mshape[0])

    def read_signals(self, name: str, idx: Sequence[int] | slice) -> np.ndarray:
        ds = self.g[name]
        ax = self._seg_axis(name)
        if isinstance(idx, slice):
            sel = [slice(None)] * ds.ndim
            sel[ax] = idx
            block = ds[tuple(sel)]
        else:
            idx = np.asarray(idx)
            order = np.argsort(idx)
            sorted_idx = idx[order]
            if np.any(np.diff(sorted_idx) == 0):
                raise ValueError("duplicate indices")
            sel = [slice(None)] * ds.ndim
            sel[ax] = sorted_idx.tolist()
            block = ds[tuple(sel)]
            inv = np.empty_like(order)
            inv[order] = np.arange(len(order))
            block = np.take(block, inv, axis=ax)
        block = block.T                                # MATLAB orientation
        block = np.moveaxis(block, ds.ndim - 1 - ax, 0)  # segments first -> (k, C, L)
        if block.ndim == 2:
            block = block[:, None, :]
        return block

    def iter_signal_blocks(self, name: str, block: int = 20000) -> Iterator[tuple[int, np.ndarray]]:
        for i0 in range(0, self.n, block):
            yield i0, self.read_signals(name, slice(i0, min(self.n, i0 + block)))

    def close(self):
        self.f.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


# ---------- auto-detection helpers (results must be confirmed in the report) ----------
_FIELD_HINTS = {
    "subject": ("subject", "subj", "caseid", "case_id", "patient"),
    "signals": ("signals", "signal"),
    "sbp": ("sbp",),
    "dbp": ("dbp",),
    "age": ("age",),
    "gender": ("gender", "sex"),
    "height": ("height",),
    "weight": ("weight",),
}


def guess_fields(infos: list[FieldInfo]) -> dict[str, str | None]:
    names = [fi.name for fi in infos]
    out = {}
    for role, hints in _FIELD_HINTS.items():
        hit = None
        for h in hints:
            exact = [n for n in names if n.lower() == h]
            part = [n for n in names if h in n.lower()]
            if exact:
                hit = exact[0]
                break
            if part:
                hit = sorted(part, key=len)[0]
                break
        out[role] = hit
    return out


def identify_channels(sig: np.ndarray) -> dict:
    """Guess channel roles from data: ABP is the channel whose typical level is
    40-200 (mmHg) with pulsatile range 20-120; ECG has the sharpest peaks
    (highest kurtosis); PPG is the rest. Returned for the report; confirm by eye."""
    from scipy.stats import kurtosis

    k, C, L = sig.shape
    stats = []
    for c in range(C):
        x = sig[:, c, :].astype(np.float64)
        med = float(np.nanmedian(x))
        rng = float(np.nanmedian(np.nanpercentile(x, 95, axis=1) - np.nanpercentile(x, 5, axis=1)))
        kurt = float(np.nanmedian(kurtosis(x, axis=1, nan_policy="omit")))
        stats.append({"channel": c, "median": med, "p95_p5_range": rng, "kurtosis": kurt})
    abp = [s["channel"] for s in stats if 40 <= s["median"] <= 200 and 15 <= s["p95_p5_range"] <= 150]
    rest = [s for s in stats if s["channel"] not in abp[:1]]
    ecg = max(rest, key=lambda s: s["kurtosis"])["channel"] if rest else None
    ppg = [s["channel"] for s in rest if s["channel"] != ecg]
    return {
        "stats": stats,
        "guess": {"abp": abp[0] if len(abp) == 1 else None, "ecg": ecg, "ppg": ppg[0] if len(ppg) == 1 else None},
        "abp_unambiguous": len(abp) == 1,
    }
