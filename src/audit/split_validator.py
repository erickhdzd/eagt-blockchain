"""Validate and characterize the canonical Elliptic++ temporal split."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from src.audit.config_common import load_mapping, relative_project_path
from src.audit.dataset_audit import find_column, resolve_project_path
from src.utils.paths import PROJECT_ROOT
from src.utils.reproducibility import file_sha256


class SplitValidationError(RuntimeError):
    """Raised when split validation detects a fatal inconsistency."""


def _load_yaml(path: Path) -> dict[str, Any]:
    return load_mapping(path, error_type=SplitValidationError)


def _load_json(path: Path) -> dict[str, Any]:
    return load_mapping(path, error_type=SplitValidationError, kind="json")


def _project_path(value: Any) -> Path:
    return relative_project_path(
        value,
        error_type=SplitValidationError,
        type_message="Expected a project-root-relative path string.",
    )


def _dataset_sections(
    dataset_config: Mapping[str, Any],
) -> tuple[Path, Mapping[str, Any], Mapping[str, Any]]:
    dataset = dataset_config.get("dataset")
    schema = dataset_config.get("schema")
    if not isinstance(dataset, Mapping):
        raise SplitValidationError("Missing canonical 'dataset' mapping.")
    if not isinstance(schema, Mapping):
        raise SplitValidationError("Missing canonical 'schema' mapping.")

    root_value = dataset.get("root")
    if not isinstance(root_value, str):
        raise SplitValidationError("Missing string 'dataset.root'.")
    root = resolve_project_path(root_value)

    features = schema.get("features")
    classes = schema.get("classes")
    if not isinstance(features, Mapping):
        raise SplitValidationError("Missing 'schema.features' mapping.")
    if not isinstance(classes, Mapping):
        raise SplitValidationError("Missing 'schema.classes' mapping.")
    return root, features, classes


def _read_assignments(path: Path) -> pd.DataFrame:
    required = {"row_id", "address", "timestep", "split", "label", "is_labeled"}
    column_dtypes: dict[str, str] = {
        "row_id": "int64",
        "address": "string",
        "timestep": "int64",
        "split": "string",
        "label": "string",
        "is_labeled": "int64",
    }
    frame = pd.read_csv(path, dtype=column_dtypes)
    missing = required.difference(frame.columns)
    if missing:
        raise SplitValidationError(
            f"Split assignments are missing required columns: {sorted(missing)}"
        )
    if not frame["row_id"].is_unique:
        raise SplitValidationError("row_id must be unique.")
    expected_ids = pd.RangeIndex(start=0, stop=len(frame), step=1)
    if not frame["row_id"].reset_index(drop=True).equals(pd.Series(expected_ids, dtype="int64")):
        raise SplitValidationError("row_id must be contiguous and deterministic.")
    return frame


def pair_overlap(
    left: set[str],
    right: set[str],
) -> dict[str, float | int]:
    common = left.intersection(right)
    return {
        "count": len(common),
        "fraction_of_left": len(common) / len(left) if left else 0.0,
        "fraction_of_right": len(common) / len(right) if right else 0.0,
    }


def _wallet_overlap_diagnostics(assignments: pd.DataFrame) -> dict[str, Any]:
    split_order = ("train", "validation", "test_near", "test_far")
    result: dict[str, Any] = {
        "pairwise_all_wallets": {},
        "pairwise_labeled_wallets": {},
        "per_split_wallet_novelty": {},
    }

    all_wallets: dict[str, set[str]] = {}
    labeled_wallets: dict[str, set[str]] = {}
    for split in split_order:
        split_frame = assignments.loc[assignments["split"] == split]
        all_wallets[split] = set(split_frame["address"].astype(str))
        labeled_wallets[split] = set(
            split_frame.loc[split_frame["is_labeled"] == 1, "address"].astype(str)
        )

    for index, left_name in enumerate(split_order):
        for right_name in split_order[index + 1 :]:
            key = f"{left_name}__{right_name}"
            result["pairwise_all_wallets"][key] = pair_overlap(
                all_wallets[left_name], all_wallets[right_name]
            )
            result["pairwise_labeled_wallets"][key] = pair_overlap(
                labeled_wallets[left_name], labeled_wallets[right_name]
            )

    prior_all: set[str] = set()
    prior_labeled: set[str] = set()
    for split in split_order:
        current_all = all_wallets[split]
        current_labeled = labeled_wallets[split]
        result["per_split_wallet_novelty"][split] = {
            "all_wallets": len(current_all),
            "all_wallets_seen_previously": len(current_all.intersection(prior_all)),
            "all_wallets_new": len(current_all.difference(prior_all)),
            "labeled_wallets": len(current_labeled),
            "labeled_wallets_seen_previously": len(current_labeled.intersection(prior_labeled)),
            "labeled_wallets_new": len(current_labeled.difference(prior_labeled)),
        }
        prior_all.update(current_all)
        prior_labeled.update(current_labeled)

    return result


def _first_appearance_diagnostics(assignments: pd.DataFrame) -> dict[str, Any]:
    first_timestep = assignments.groupby("address", sort=False)["timestep"].min()
    enriched = assignments[["address", "timestep", "split", "label", "is_labeled"]].copy()
    enriched["first_timestep"] = enriched["address"].map(first_timestep)
    enriched["is_first_appearance_period"] = enriched["timestep"] == enriched["first_timestep"]

    result: dict[str, Any] = {}
    for split in ("train", "validation", "test_near", "test_far"):
        frame = enriched.loc[enriched["split"] == split]
        labeled = frame.loc[frame["is_labeled"] == 1]
        unseen_at_split_start = frame.loc[frame["first_timestep"] >= int(frame["timestep"].min())]
        unseen_labeled = unseen_at_split_start.loc[unseen_at_split_start["is_labeled"] == 1]
        result[split] = {
            "rows": len(frame),
            "labeled_rows": len(labeled),
            "rows_from_wallets_first_seen_in_or_after_split": len(unseen_at_split_start),
            "labeled_rows_from_wallets_first_seen_in_or_after_split": len(unseen_labeled),
            "illicit_labeled_rows_from_wallets_first_seen_in_or_after_split": int(
                (unseen_labeled["label"] == "1").to_numpy(dtype=bool, na_value=False).sum()
            ),
            "licit_labeled_rows_from_wallets_first_seen_in_or_after_split": int(
                (unseen_labeled["label"] == "2").to_numpy(dtype=bool, na_value=False).sum()
            ),
        }
    return result


def _duplicate_feature_diagnostics(
    features_path: Path,
    features_schema: Mapping[str, Any],
    *,
    chunk_size: int,
) -> dict[str, Any]:
    header = pd.read_csv(features_path, nrows=0)
    columns = [str(column) for column in header.columns]

    address_candidates = features_schema.get("address_column_candidates", ["address"])
    timestep_candidates = features_schema.get(
        "timestep_column_candidates", ["time_step", "timestep", "Time step"]
    )
    if not isinstance(address_candidates, list):
        raise SplitValidationError("address_column_candidates must be a list.")
    if not isinstance(timestep_candidates, list):
        raise SplitValidationError("timestep_column_candidates must be a list.")

    address_column = find_column(
        columns, [str(value) for value in address_candidates], fallback_index=0
    )
    timestep_column = find_column(
        columns, [str(value) for value in timestep_candidates], fallback_index=1
    )

    pair_counts: Counter[tuple[str, int]] = Counter()
    full_row_hash_counts: Counter[int] = Counter()
    pair_to_row_hashes: dict[tuple[str, int], set[int]] = {}

    total_rows = 0
    for chunk in pd.read_csv(features_path, chunksize=chunk_size):
        timestep_series = pd.Series(
            pd.to_numeric(chunk[timestep_column], errors="raise"),
            index=chunk.index,
            dtype="int64",
        )
        addresses = chunk[address_column].astype(str)
        row_hashes = pd.util.hash_pandas_object(chunk, index=False).astype("uint64")

        for address, timestep, row_hash in zip(
            addresses.tolist(),
            timestep_series.tolist(),
            row_hashes.tolist(),
            strict=True,
        ):
            pair = (address, int(timestep))
            row_hash_value = int(row_hash)
            pair_counts[pair] += 1
            full_row_hash_counts[row_hash_value] += 1
            pair_to_row_hashes.setdefault(pair, set()).add(row_hash_value)
            total_rows += 1

    repeated_pairs = {pair: count for pair, count in pair_counts.items() if count > 1}
    repeated_pair_rows = sum(repeated_pairs.values())
    duplicate_excess_rows = sum(count - 1 for count in repeated_pairs.values())
    exact_duplicate_excess_rows = sum(
        count - 1 for count in full_row_hash_counts.values() if count > 1
    )
    conflicting_pairs = sum(
        1
        for pair, count in repeated_pairs.items()
        if count > 1 and len(pair_to_row_hashes[pair]) > 1
    )

    return {
        "total_rows": total_rows,
        "unique_address_timestep_pairs": len(pair_counts),
        "repeated_address_timestep_pairs": len(repeated_pairs),
        "rows_belonging_to_repeated_pairs": repeated_pair_rows,
        "duplicate_address_timestep_excess_rows": duplicate_excess_rows,
        "exact_full_row_duplicate_excess_rows": exact_duplicate_excess_rows,
        "repeated_pairs_with_conflicting_full_feature_rows": conflicting_pairs,
    }


def validate_split(
    split_config_path: Path = PROJECT_ROOT / "configs/experiments/temporal_split.yaml",
) -> dict[str, Any]:
    """Validate temporal split artifacts and write T11 diagnostics."""
    split_config = _load_yaml(split_config_path)
    dataset_config_value = split_config.get("dataset_config")
    if not isinstance(dataset_config_value, str):
        raise SplitValidationError("'dataset_config' must be a relative path.")

    dataset_config_path = _project_path(dataset_config_value)
    dataset_config = _load_yaml(dataset_config_path)
    root, features_schema, _ = _dataset_sections(dataset_config)

    outputs = split_config.get("outputs")
    if not isinstance(outputs, Mapping):
        raise SplitValidationError("Split configuration is missing 'outputs' mapping.")

    assignments_path = _project_path(outputs.get("assignments"))
    manifest_path = _project_path(outputs.get("manifest"))
    overlap_path = _project_path(outputs.get("overlap"))

    assignments = _read_assignments(assignments_path)
    manifest = _load_json(manifest_path)
    overlap = _load_json(overlap_path)

    features_file = features_schema.get("file")
    if not isinstance(features_file, str):
        raise SplitValidationError("Missing string 'schema.features.file'.")
    features_path = root / features_file

    expected = dataset_config.get("expected")
    if isinstance(expected, Mapping):
        expected_rows = int(expected.get("temporal_interactions", len(assignments)))
        if len(assignments) != expected_rows:
            raise SplitValidationError(
                f"Split row count mismatch: actual={len(assignments)}, expected={expected_rows}"
            )

    audit_config = dataset_config.get("audit")
    chunk_size = (
        int(audit_config.get("chunk_size", 100_000))
        if isinstance(audit_config, Mapping)
        else 100_000
    )

    duplicate_diagnostics = _duplicate_feature_diagnostics(
        features_path, features_schema, chunk_size=chunk_size
    )
    if duplicate_diagnostics["duplicate_address_timestep_excess_rows"] != overlap.get(
        "duplicate_address_timestep_rows"
    ):
        raise SplitValidationError(
            "Duplicate address/timestep count disagrees with T10 diagnostics."
        )

    report: dict[str, Any] = {
        "status": "PASSED",
        "split_name": manifest.get("name"),
        "artifact_hashes": {
            "assignments": file_sha256(assignments_path),
            "manifest": file_sha256(manifest_path),
            "overlap": file_sha256(overlap_path),
            "features": file_sha256(features_path),
        },
        "duplicate_feature_diagnostics": duplicate_diagnostics,
        "wallet_overlap_diagnostics": _wallet_overlap_diagnostics(assignments),
        "first_appearance_diagnostics": _first_appearance_diagnostics(assignments),
        "scientific_freeze_ready": (
            duplicate_diagnostics["repeated_pairs_with_conflicting_full_feature_rows"] == 0
        ),
    }

    output_path = (
        PROJECT_ROOT / "results/reproducibility/elliptic_pp_actors_t11_split_validation.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")

    return report


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Validate Elliptic++ chronological split semantics."
    )
    parser.add_argument(
        "--config",
        default="configs/experiments/temporal_split.yaml",
        help="Project-root-relative split configuration path.",
    )
    args = parser.parse_args()
    config_path = Path(args.config)
    if config_path.is_absolute():
        raise SplitValidationError("Absolute configuration paths are forbidden.")

    report = validate_split(PROJECT_ROOT / config_path)
    duplicate = report["duplicate_feature_diagnostics"]

    print("T11 split validation: PASSED")
    print(f"Repeated address/timestep pairs: {duplicate['repeated_address_timestep_pairs']}")
    print(
        "Duplicate address/timestep excess rows: "
        f"{duplicate['duplicate_address_timestep_excess_rows']}"
    )
    print(
        f"Exact full-row duplicate excess rows: {duplicate['exact_full_row_duplicate_excess_rows']}"
    )
    print(
        "Repeated pairs with conflicting full feature rows: "
        f"{duplicate['repeated_pairs_with_conflicting_full_feature_rows']}"
    )
    print(f"Scientific freeze ready: {report['scientific_freeze_ready']}")


if __name__ == "__main__":
    main()
