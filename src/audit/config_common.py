"""Shared configuration validation for independent audit entry points."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from src.utils.paths import PROJECT_ROOT


def load_mapping(
    path: Path,
    *,
    error_type: type[Exception],
    kind: str = "yaml",
    message: str | None = None,
) -> dict[str, Any]:
    """Load a mapping, retaining each caller's original error contract."""
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) if kind == "yaml" else json.load(handle)
    if not isinstance(payload, dict):
        raise error_type(message or f"{kind.upper()} root must be a mapping: {path}")
    return payload


def required_mapping(
    parent: Mapping[str, Any],
    key: str,
    *,
    error_type: type[Exception],
) -> Mapping[str, Any]:
    """Require a mapping-valued configuration key."""
    value = parent.get(key)
    if not isinstance(value, Mapping):
        raise error_type(f"Missing mapping {key!r}.")
    return value


def relative_project_path(value: Any, *, error_type: type[Exception], type_message: str) -> Path:
    """Resolve a path within the project using the original caller contract."""
    if not isinstance(value, str):
        raise error_type(type_message)
    path = Path(value)
    if path.is_absolute():
        raise error_type(f"Absolute path is forbidden: {value!r}")
    return PROJECT_ROOT / path
