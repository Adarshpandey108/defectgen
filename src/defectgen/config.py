"""Load YAML configs from configs/*.yaml."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR_ENV = "DEFECTGEN_CONFIG_DIR"
_MISSING = object()


class ConfigError(ValueError):
    """Raised when a config file or key is missing or malformed."""


def find_repo_root(start: Path | None = None) -> Path:
    """Return the first directory (walking up) that contains a `configs/` folder."""
    candidates = [Path.cwd(), Path(__file__).resolve()] if start is None else [start.resolve()]
    for origin in candidates:
        for parent in [origin, *origin.parents]:
            if (parent / "configs").is_dir():
                return parent
    raise ConfigError("Could not find a 'configs/' directory above the current path.")


def find_config_dir() -> Path:
    """Config dir from $DEFECTGEN_CONFIG_DIR, else `<repo root>/configs`."""
    env = os.environ.get(CONFIG_DIR_ENV)
    if env:
        return Path(env)
    return find_repo_root() / "configs"


def load_config(name_or_path: str | Path, config_dir: Path | None = None) -> dict[str, Any]:
    """Load a config by short name (`"data"`) or by explicit `.yaml` path."""
    path = Path(name_or_path)
    if path.suffix not in {".yaml", ".yml"}:
        path = (config_dir or find_config_dir()) / f"{name_or_path}.yaml"
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"Top level of {path} must be a mapping, got {type(data).__name__}")
    return data


def get(cfg: dict[str, Any], dotted_key: str, default: Any = _MISSING) -> Any:
    """Read `a.b.c` from a nested dict. Raises ConfigError if missing and no default."""
    node: Any = cfg
    for part in dotted_key.split("."):
        if not isinstance(node, dict) or part not in node:
            if default is _MISSING:
                raise ConfigError(f"Missing config key: {dotted_key}")
            return default
        node = node[part]
    return node
