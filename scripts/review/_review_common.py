"""Shared helpers for the review-stage analyses (no model training here).

These helpers never modify archived results. Every script that uses them
writes only under its own ``--out-dir``.
"""

from __future__ import annotations

import hashlib
import json
import platform
from collections.abc import Iterable, Mapping, Sequence
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

SPLITS: tuple[str, ...] = ("validation", "test_near", "test_far")
SEEDS: tuple[int, ...] = (42, 123, 2026, 2027, 2028)


def binary_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Threshold-free binary metrics plus prevalence-aware AP summaries."""
    prevalence = float(np.mean(y_true))
    ap = float(average_precision_score(y_true, scores))
    return {
        "n": float(y_true.size),
        "positives": float(np.sum(y_true)),
        "prevalence": prevalence,
        "ap": ap,
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "ap_lift": ap / prevalence if prevalence > 0 else float("nan"),
        # 0 = AP of a random ordering, 1 = perfect ordering. Descriptive only:
        # it still depends on prevalence and is not comparable across splits.
        "ap_normalized": (ap - prevalence) / (1.0 - prevalence) if prevalence < 1 else float("nan"),
    }


def f1_at(y_true: np.ndarray, predictions: np.ndarray) -> float:
    return float(f1_score(y_true, predictions, zero_division=0))


def weighted_average_precision(
    order: np.ndarray,
    y_sorted: np.ndarray,
    group_end: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Tie-aware AP for many bootstrap weight vectors at once.

    ``order`` sorts observations by descending score, ``y_sorted`` holds the
    labels in that order and ``group_end[i]`` is the last sorted index sharing
    the score of sorted index ``i`` (so tied scores share one precision value,
    as in scikit-learn). ``weights`` has shape (B, n) in original row order.
    Returns one AP value per bootstrap replicate.
    Weights must be finite and non-negative; a replicate whose positive weight
    is zero yields NaN.
    """
    if weights.ndim != 2 or weights.shape[1] != order.size:
        raise ValueError(f"weights must have shape (B, {order.size}); got {weights.shape}")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("weights must be finite and non-negative")
    w_sorted = weights[:, order]
    tp = np.cumsum(w_sorted * y_sorted, axis=1)
    total = np.cumsum(w_sorted, axis=1)
    precision = np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)
    precision_at_group = precision[:, group_end]
    positive_weight = w_sorted * y_sorted
    denom = positive_weight.sum(axis=1)
    numer = (positive_weight * precision_at_group).sum(axis=1)
    return np.asarray(np.divide(numer, denom, out=np.full_like(numer, np.nan), where=denom > 0))


def sorted_structure(
    scores: np.ndarray, y_true: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute descending order and tie groups for ``weighted_average_precision``."""
    order = np.argsort(-scores, kind="stable")
    s_sorted = scores[order]
    y_sorted = y_true[order].astype(np.float64)
    n = s_sorted.size
    is_end = np.ones(n, dtype=bool)
    is_end[:-1] = s_sorted[1:] != s_sorted[:-1]
    end_positions = np.flatnonzero(is_end)
    group_id = np.cumsum(np.r_[0, is_end[:-1].astype(np.int64)])
    group_end = end_positions[group_id]
    return order, y_sorted, group_end


def bootstrap_weights(
    rng: np.random.Generator,
    n_rows: int,
    replicates: int,
    blocks: np.ndarray | None,
) -> np.ndarray:
    """Multinomial resampling weights; optionally resample whole blocks (e.g. timesteps)."""
    if blocks is None:
        return rng.multinomial(n_rows, np.full(n_rows, 1.0 / n_rows), size=replicates).astype(
            np.float64
        )
    unique_blocks, inverse = np.unique(blocks, return_inverse=True)
    k = unique_blocks.size
    block_counts = rng.multinomial(k, np.full(k, 1.0 / k), size=replicates).astype(np.float64)
    return block_counts[:, inverse]


def summarize(
    frame: pd.DataFrame, keys: Sequence[str], value_columns: Sequence[str]
) -> pd.DataFrame:
    """Mean, sample SD, median, min and max across seeds."""
    grouped = frame.groupby(list(keys), sort=False)[list(value_columns)]
    parts = {
        "mean": grouped.mean(),
        "sd": grouped.std(ddof=1),
        "median": grouped.median(),
        "min": grouped.min(),
        "max": grouped.max(),
    }
    result = pd.concat(parts, axis=1)
    columns = result.columns
    if not isinstance(columns, pd.MultiIndex):
        raise TypeError("Expected MultiIndex columns")

    result.columns = [
        f"{column}_{stat}"
        for stat, column in zip(
            columns.get_level_values(0),
            columns.get_level_values(1),
            strict=True,
        )
    ]
    return result.reset_index()


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_files(paths: Iterable[Path], root: Path) -> dict[str, str]:
    """SHA-256 per file, keyed by its path relative to ``root``."""
    return {path.relative_to(root).as_posix(): sha256_file(path) for path in sorted(paths)}


def environment_versions(
    packages: Sequence[str] = ("numpy", "pandas", "scikit-learn", "matplotlib"),
) -> dict[str, str]:
    """Python and package versions for a run manifest."""
    versions = {"python": platform.python_version()}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def markdown_table(frame: pd.DataFrame, float_format: str = "{:.4f}") -> str:
    """Small dependency-free Markdown renderer (no ``tabulate`` needed)."""
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    rows = []
    for _, row in frame.iterrows():
        cells = []
        for value in row.tolist():
            if isinstance(value, float):
                cells.append(float_format.format(value))
            else:
                cells.append(str(value))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, rule, *rows])
