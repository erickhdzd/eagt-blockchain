"""Reproducibility helpers."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch


@dataclass(frozen=True, slots=True)
class EnvironmentMetadata:
    """Runtime metadata stored with reproducibility artifacts."""

    python_version: str
    platform: str
    torch_version: str
    cuda_available: bool
    cuda_runtime: str | None
    cudnn_version: int | None
    gpu_name: str | None
    git_commit: str | None


def set_global_seed(seed: int, *, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch RNGs."""
    if seed < 0:
        raise ValueError("Seed must be non-negative.")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.use_deterministic_algorithms(True)
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    else:
        torch.use_deterministic_algorithms(False)


def stable_sha256(values: Iterable[str]) -> str:
    """Return a deterministic SHA-256 digest for a sequence of strings."""
    digest = hashlib.sha256()
    for value in values:
        encoded = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, byteorder="big", signed=False))
        digest.update(encoded)
    return digest.hexdigest()


def file_sha256(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 for a file."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        while chunk := file_handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def json_sha256(payload: Any) -> str:
    """Compute a deterministic SHA-256 digest of JSON-serializable data."""
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def get_git_commit(project_root: Path) -> str | None:
    """Return the current Git commit hash if the project is inside a Git repository."""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError, subprocess.CalledProcessError:
        return None

    commit = completed.stdout.strip()
    return commit or None


def collect_environment_metadata(project_root: Path) -> EnvironmentMetadata:
    """Collect the runtime environment relevant to reproducibility."""
    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else None

    cudnn_version = cast(Callable[[], int | None], torch.backends.cudnn.version)
    return EnvironmentMetadata(
        python_version=platform.python_version(),
        platform=platform.platform(),
        torch_version=torch.__version__,
        cuda_available=cuda_available,
        cuda_runtime=torch.version.cuda,
        cudnn_version=cudnn_version(),
        gpu_name=gpu_name,
        git_commit=get_git_commit(project_root),
    )


def metadata_as_dict(metadata: EnvironmentMetadata) -> dict[str, object]:
    """Convert immutable environment metadata to a JSON-compatible dictionary."""
    return asdict(metadata)
