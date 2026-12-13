"""Config loading. Every hyperparameter comes from a TOML file; nothing is defaulted
in code, so a missing key is a KeyError rather than a silent magic number."""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path

TOY_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = TOY_ROOT / "configs" / "default.toml"
RESULTS_DIR = TOY_ROOT / "results"
FIGURES_DIR = TOY_ROOT / "figures"


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path is not None else DEFAULT_CONFIG
    with open(path, "rb") as fh:
        cfg = tomllib.load(fh)
    cfg["_path"] = str(path)
    return cfg


def target_hash(cfg: dict) -> str:
    """Short hash of the parts of the config that define pi: space, prior, reward, beta.

    Sampler and run settings are excluded, so the cached ground truth is reused across
    sampler changes but invalidated the moment the target moves.
    """
    keys = ("space", "prior", "reward", "target")
    blob = json.dumps({k: cfg[k] for k in keys}, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:12]
