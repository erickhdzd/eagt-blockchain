"""Create and freeze the canonical deduplicated modeling index."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.utils.paths import PROJECT_ROOT
from src.utils.reproducibility import file_sha256


class ModelingIndexError(RuntimeError):
    """Raised when canonical modeling-index construction cannot be validated."""


@dataclass(frozen=True)
class ModelingSplitSummary:
    """Summary of one split after deterministic exact-duplicate removal."""

    split: str
    rows: int
    unique_wallets: int
    illicit_rows: int
    licit_rows: int
    unknown_rows: int
    labeled_rows: int
    illicit_fraction_labeled: float


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML mapping."""
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ModelingIndexError(f"YAML root must be a mapping: {path}")
    return payload


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON mapping."""
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ModelingIndexError(f"JSON root must be a mapping: {path}")
    return payload


def project_path(value: Any) -> Path:
    """Resolve a required project-root-relative path."""
    if not isinstance(value, str):
        raise ModelingIndexError("Expected a project-root-relative path string.")
    path = Path(value)
    if path.is_absolute():
        raise ModelingIndexError(f"Absolute path is forbidden: {value!r}")
    return PROJECT_ROOT / path


def required_mapping(
    parent: Mapping[str, Any],
    key: str,
) -> Mapping[str, Any]:
    """Return a required mapping from configuration."""
    value = parent.get(key)
    if not isinstance(value, Mapping):
        raise ModelingIndexError(f"Missing mapping {key!r}.")
    return value


def validate_deduplication_policy(
    config: Mapping[str, Any],
) -> tuple[list[str], str]:
    """Validate and return the frozen deterministic deduplication policy."""
    policy = required_mapping(config, "deduplication")

    raw_keys = policy.get("key_columns")
    if not isinstance(raw_keys, Sequence) or isinstance(raw_keys, (str, bytes)) or not raw_keys:
        raise ModelingIndexError("'deduplication.key_columns' must be a non-empty sequence.")

    key_columns = [str(value) for value in raw_keys]
    if key_columns != ["address", "timestep"]:
        raise ModelingIndexError("Canonical deduplication key must be ['address', 'timestep'].")

    keep = policy.get("keep")
    if keep != "first":
        raise ModelingIndexError(
            "Canonical deduplication policy must deterministically keep 'first'."
        )

    return key_columns, str(keep)


def validate_t11(
    report: Mapping[str, Any],
    policy: Mapping[str, Any],
) -> None:
    """Validate the T11 evidence required before freezing the modeling index."""
    if report.get("status") != "PASSED":
        raise ModelingIndexError("T11 validation status is not PASSED.")

    duplicate = report.get("duplicate_feature_diagnostics")
    if not isinstance(duplicate, Mapping):
        raise ModelingIndexError("T11 report lacks duplicate_feature_diagnostics mapping.")

    conflicts = int(duplicate.get("repeated_pairs_with_conflicting_full_feature_rows", -1))
    require_zero = bool(policy.get("require_zero_conflicting_feature_rows", True))
    if require_zero and conflicts != 0:
        raise ModelingIndexError(
            "Conflicting repeated address/timestep feature rows prevent freezing."
        )

    expected_duplicates = int(policy.get("expected_duplicate_excess_rows", -1))
    actual_duplicates = int(duplicate.get("duplicate_address_timestep_excess_rows", -2))
    if actual_duplicates != expected_duplicates:
        raise ModelingIndexError(
            "T11 duplicate excess-row count disagrees with frozen policy: "
            f"actual={actual_duplicates}, expected={expected_duplicates}."
        )

    exact_duplicates = int(duplicate.get("exact_full_row_duplicate_excess_rows", -3))
    if exact_duplicates != actual_duplicates:
        raise ModelingIndexError(
            "Not every repeated address/timestep excess row is an exact full-row duplicate."
        )


def load_source_assignments(path: Path) -> pd.DataFrame:
    """Load deterministic T10 assignment rows."""
    column_dtypes: dict[str, str] = {
        "row_id": "int64",
        "address": "string",
        "timestep": "int64",
        "split": "string",
        "label": "string",
        "is_labeled": "int64",
    }
    frame = pd.read_csv(path, dtype=column_dtypes)

    required = set(column_dtypes)
    missing = required.difference(frame.columns)
    if missing:
        raise ModelingIndexError(f"Source assignments are missing columns: {sorted(missing)}")
    if not frame["row_id"].is_unique:
        raise ModelingIndexError("Source assignment row_id values must be unique.")

    return frame


def deduplicate_assignments(
    assignments: pd.DataFrame,
    *,
    key_columns: Sequence[str],
) -> pd.DataFrame:
    """Remove repeated canonical keys while preserving first raw-order row."""
    missing = set(key_columns).difference(assignments.columns)
    if missing:
        raise ModelingIndexError(f"Deduplication columns are missing: {sorted(missing)}")

    ordered = assignments.sort_values("row_id", kind="stable")
    modeling = ordered.drop_duplicates(
        subset=list(key_columns),
        keep="first",
    ).copy()

    modeling.insert(
        0,
        "modeling_row_id",
        pd.Series(range(len(modeling)), index=modeling.index, dtype="int64"),
    )
    modeling = modeling.reset_index(drop=True)

    if modeling.duplicated(subset=list(key_columns)).any():
        raise ModelingIndexError(
            "Duplicate canonical keys remain after deterministic deduplication."
        )

    return modeling


def summarize_modeling_index(
    frame: pd.DataFrame,
) -> list[ModelingSplitSummary]:
    """Summarize the frozen modeling index by chronological split."""
    summaries: list[ModelingSplitSummary] = []

    for split in ("train", "validation", "test_near", "test_far"):
        subset = frame.loc[frame["split"] == split]
        illicit_rows = int((subset["label"] == "1").to_numpy(dtype=bool, na_value=False).sum())
        licit_rows = int((subset["label"] == "2").to_numpy(dtype=bool, na_value=False).sum())
        unknown_rows = int((subset["label"] == "3").to_numpy(dtype=bool, na_value=False).sum())
        labeled_rows = illicit_rows + licit_rows

        summaries.append(
            ModelingSplitSummary(
                split=split,
                rows=len(subset),
                unique_wallets=subset["address"].nunique(),
                illicit_rows=illicit_rows,
                licit_rows=licit_rows,
                unknown_rows=unknown_rows,
                labeled_rows=labeled_rows,
                illicit_fraction_labeled=(illicit_rows / labeled_rows if labeled_rows else 0.0),
            )
        )

    return summaries


def create_modeling_index(
    config_path: Path = (PROJECT_ROOT / "configs/experiments/modeling_index.yaml"),
) -> dict[str, Any]:
    """Create deterministic modeling assignments and freeze manifest."""
    config = load_yaml(config_path)
    source = required_mapping(config, "source")
    policy = required_mapping(config, "deduplication")
    outputs = required_mapping(config, "outputs")

    key_columns, _ = validate_deduplication_policy(config)

    split_config_path = project_path(source.get("split_config"))
    t11_path = project_path(source.get("t11_validation"))

    split_config = load_yaml(split_config_path)
    t11_report = load_json(t11_path)
    validate_t11(t11_report, policy)

    split_outputs = required_mapping(split_config, "outputs")
    source_assignments_path = project_path(split_outputs.get("assignments"))
    source_assignments = load_source_assignments(source_assignments_path)

    expected_raw_rows = int(policy.get("expected_raw_temporal_rows", len(source_assignments)))
    if len(source_assignments) != expected_raw_rows:
        raise ModelingIndexError(
            "Raw temporal assignment row count mismatch: "
            f"actual={len(source_assignments)}, expected={expected_raw_rows}."
        )

    modeling = deduplicate_assignments(
        source_assignments,
        key_columns=key_columns,
    )

    expected_modeling_rows = int(policy.get("expected_modeling_rows", len(modeling)))
    if len(modeling) != expected_modeling_rows:
        raise ModelingIndexError(
            "Modeling row count mismatch: "
            f"actual={len(modeling)}, expected={expected_modeling_rows}."
        )

    expected_duplicate_excess = int(
        policy.get(
            "expected_duplicate_excess_rows",
            len(source_assignments) - len(modeling),
        )
    )
    observed_duplicate_excess = len(source_assignments) - len(modeling)
    if observed_duplicate_excess != expected_duplicate_excess:
        raise ModelingIndexError(
            "Observed deduplication count differs from frozen expectation: "
            f"actual={observed_duplicate_excess}, "
            f"expected={expected_duplicate_excess}."
        )

    summaries = summarize_modeling_index(modeling)

    modeling_path = project_path(outputs.get("modeling_assignments"))
    summary_path = project_path(outputs.get("modeling_summary"))
    freeze_path = project_path(outputs.get("freeze_manifest"))

    modeling_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    freeze_path.parent.mkdir(parents=True, exist_ok=True)

    modeling.to_csv(modeling_path, index=False)
    pd.DataFrame([asdict(summary) for summary in summaries]).to_csv(
        summary_path,
        index=False,
    )

    split_windows = split_config.get("windows")
    if not isinstance(split_windows, Mapping):
        raise ModelingIndexError("Split configuration is missing windows mapping.")

    manifest: dict[str, Any] = {
        "status": "FROZEN",
        "name": str(config.get("name", "canonical_modeling_index")),
        "scientific_protocol": {
            "split_windows": dict(split_windows),
            "deduplication_key": key_columns,
            "deduplication_keep": "first",
            "raw_data_modified": False,
            "unknown_label_policy": (
                "Retained for graph context; excluded from primary supervised "
                "binary classification."
            ),
            "primary_supervised_labels": {
                "illicit": "1",
                "licit": "2",
            },
        },
        "counts": {
            "raw_temporal_rows": len(source_assignments),
            "modeling_rows": len(modeling),
            "exact_duplicate_rows_removed": observed_duplicate_excess,
        },
        "summaries": [asdict(summary) for summary in summaries],
        "source_hashes": {
            "split_config": file_sha256(split_config_path),
            "source_assignments": file_sha256(source_assignments_path),
            "t11_validation": file_sha256(t11_path),
        },
        "output_hashes": {
            "modeling_assignments": file_sha256(modeling_path),
            "modeling_summary": file_sha256(summary_path),
        },
        "outputs": {
            "modeling_assignments": str(modeling_path.relative_to(PROJECT_ROOT)),
            "modeling_summary": str(summary_path.relative_to(PROJECT_ROOT)),
            "freeze_manifest": str(freeze_path.relative_to(PROJECT_ROOT)),
        },
    }

    with freeze_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")

    return manifest


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Create and freeze the canonical Elliptic++ modeling index."
    )
    parser.add_argument(
        "--config",
        default="configs/experiments/modeling_index.yaml",
        help="Project-root-relative modeling-index configuration path.",
    )
    args = parser.parse_args()
    config_path = Path(args.config)
    if config_path.is_absolute():
        raise ModelingIndexError("Absolute configuration paths are forbidden.")

    manifest = create_modeling_index(PROJECT_ROOT / config_path)

    print("Canonical modeling index: FROZEN")
    print(f"Name: {manifest['name']}")
    counts = manifest["counts"]
    print(f"Raw temporal rows: {counts['raw_temporal_rows']}")
    print(f"Modeling rows: {counts['modeling_rows']}")
    print(f"Exact duplicate rows removed: {counts['exact_duplicate_rows_removed']}")
    for summary in manifest["summaries"]:
        print(
            f"{summary['split']}: rows={summary['rows']}, "
            f"unique_wallets={summary['unique_wallets']}, "
            f"illicit={summary['illicit_rows']}, "
            f"licit={summary['licit_rows']}, "
            f"unknown={summary['unknown_rows']}"
        )


if __name__ == "__main__":
    main()
