"""Configuration loading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .engine import EngineConfig

DEFAULT_CONFIG_PATH = Path("config.json")


def load_config(path: str | Path | None = None) -> EngineConfig:
    """Load thresholds from JSON, falling back to built-in defaults.

    If ``path`` is None, a local ``config.json`` is used when present. Unknown
    keys are an error rather than silently ignored, so typos fail loudly.
    """
    payload: dict[str, Any] = {}
    if path is None:
        path = DEFAULT_CONFIG_PATH if DEFAULT_CONFIG_PATH.exists() else None
    if path is not None:
        config_path = Path(path).expanduser()
        if not config_path.is_file():
            raise FileNotFoundError(f"config file not found: {config_path}")
        payload = json.loads(config_path.read_text(encoding="utf-8"))

    if not isinstance(payload, dict):
        raise ValueError("config must be a JSON object")
    known = set(EngineConfig.__dataclass_fields__)
    unknown = sorted(set(payload) - known)
    if unknown:
        raise ValueError("unknown config key(s): " + ", ".join(unknown))
    return EngineConfig(**payload)