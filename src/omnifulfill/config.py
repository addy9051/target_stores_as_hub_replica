"""Config loading and dotted-path overrides."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_override(cfg: dict, dotted_key: str, raw_value: str) -> dict:
    """Set cfg['a']['b'] = parsed(raw_value) for dotted_key 'a.b'.

    The value is parsed as YAML so '20' becomes int and 'true' becomes bool.
    Raises KeyError on unknown keys — overrides may not invent parameters.
    """
    keys = dotted_key.split(".")
    node = cfg
    for k in keys[:-1]:
        if k not in node:
            raise KeyError(f"Unknown config section '{k}' in '{dotted_key}'")
        node = node[k]
    if keys[-1] not in node:
        raise KeyError(f"Unknown config key '{keys[-1]}' in '{dotted_key}'")
    node[keys[-1]] = yaml.safe_load(raw_value)
    return cfg


def with_overrides(cfg: dict, overrides: dict[str, object]) -> dict:
    """Deep-copied config with {'a.b': value} overrides applied (for tests)."""
    out = copy.deepcopy(cfg)
    for dotted_key, value in overrides.items():
        keys = dotted_key.split(".")
        node = out
        for k in keys[:-1]:
            node = node[k]
        if keys[-1] not in node:
            raise KeyError(f"Unknown config key '{dotted_key}'")
        node[keys[-1]] = value
    return out
