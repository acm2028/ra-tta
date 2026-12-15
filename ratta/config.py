"""Config loading. One YAML file holds every tunable value (plan starting values)."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "fasttrack.yaml"


class Cfg(dict):
    """dict with attribute access (cfg.paths.work_dir)."""

    def __getattr__(self, k: str) -> Any:
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Cfg(v) if isinstance(v, dict) and not isinstance(v, Cfg) else v

    def __setattr__(self, k: str, v: Any) -> None:
        self[k] = v


def _wrap(d):
    if isinstance(d, dict):
        return Cfg({k: _wrap(v) for k, v in d.items()})
    if isinstance(d, list):
        return [_wrap(v) for v in d]
    return d


def load_config(path: str | os.PathLike | None = None, overrides: dict | None = None) -> Cfg:
    path = Path(path or os.environ.get("RATTA_CONFIG", DEFAULT_CONFIG))
    with open(path) as f:
        raw = yaml.safe_load(f)
    # Environment overrides for paths: RATTA_WORK_DIR, RATTA_PULSEDB_VITALDB_DIR, ...
    for key in list(raw.get("paths", {})):
        env = os.environ.get("RATTA_" + key.upper())
        if env:
            raw["paths"][key] = env
    if overrides:
        raw = _deep_update(copy.deepcopy(raw), overrides)
    cfg = _wrap(raw)
    cfg["_source"] = str(path)
    return cfg


def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def config_hash(cfg: dict) -> str:
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    return hashlib.sha1(json.dumps(clean, sort_keys=True, default=str).encode()).hexdigest()[:10]


def work_path(cfg: Cfg, *parts: str) -> Path:
    p = Path(cfg.paths.work_dir).joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
