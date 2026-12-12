"""Configuration: study.yaml + the named domain / normalizer files + optional overrides."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml

KINDS = ("I", "W")
METHODS = ("direct", "iso")


def deep_merge(base: dict, over: dict | None) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def _read(p: Path) -> dict:
    if not p.exists():
        raise FileNotFoundError(f"config file not found: {p}")
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def load_config(path, overrides=None, root=None) -> dict:
    """study.yaml <- overrides. The domain / normalizer names are expanded into their own sections:
    cfg['domain_spec'], cfg['normalizer_spec'], cfg['ws_specs']."""
    path = Path(path).resolve()
    cfg = deep_merge(_read(path), overrides)
    cfg["_root"] = str(Path(root).resolve() if root else path.parent.parent)
    cdir = path.parent
    cfg["domain_spec"] = _read(cdir / "domains" / f"{cfg['domain']}.yaml")
    cfg["normalizer_spec"] = _read(cdir / "normalizers" / f"{cfg['normalizer']}.yaml")
    cfg["ws_specs"] = {w: _read(cdir / "watersheds" / f"{w}.yaml") for w in cfg["watersheds"]}
    for k in ("domain_spec", "normalizer_spec"):
        if overrides and k in overrides:
            cfg[k] = deep_merge(cfg[k], overrides[k])
    validate(cfg)
    return cfg


def validate(cfg: dict) -> None:
    errs = []
    if not cfg["precip"]["months"] or not set(cfg["precip"]["months"]) <= set(range(1, 13)):
        errs.append("precip.months must be a non-empty list of 1..12")
    c = cfg["catalog"]
    if int(c["duration_days"]) < 1 or int(c["n_storms"]) < 1:
        errs.append("catalog.duration_days and catalog.n_storms must be positive")
    if not set(c["kinds"]) <= set(KINDS):
        errs.append(f"catalog.kinds must be a subset of {KINDS}")
    if not set(cfg["sst"]["methods"]) <= set(METHODS):
        errs.append(f"sst.methods must be a subset of {METHODS}")
    n = cfg["normalizer_spec"]
    if n.get("kind") not in ("atlas14", "grid"):
        errs.append("normalizer kind must be 'atlas14' or 'grid'")
    if n.get("kind") == "atlas14" and int(n["duration_days"]) != int(c["duration_days"]):
        errs.append("normalizer duration_days must equal catalog.duration_days")
    if errs:
        raise ValueError("invalid configuration:\n  - " + "\n  - ".join(errs))


def resolve(cfg: dict, p) -> Path | None:
    """Absolute path; a key of cfg['paths'] or a path string (relative to the project root)."""
    if p is None:
        return None
    v = cfg["paths"].get(p, p) if isinstance(p, str) else p
    if v is None:
        return None
    v = Path(v)
    return v if v.is_absolute() else Path(cfg["_root"]) / v


def run_name(cfg: dict) -> str:
    """Folder name for cached results: <domain>__<normalizer>."""
    return f"{cfg['domain']}__{cfg['normalizer']}"


def out_dir(cfg: dict, *parts) -> Path:
    d = resolve(cfg, "outputs").joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def config_hash(cfg: dict, keys) -> str:
    sub = {k: cfg[k] for k in keys}
    return hashlib.sha256(json.dumps(sub, sort_keys=True, default=str).encode()).hexdigest()[:16]
