"""Generate deterministic chronological splits for Elliptic++ Actors."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.audit.dataset_audit import find_column, resolve_project_path
from src.utils.paths import PROJECT_ROOT
from src.utils.reproducibility import file_sha256


class TemporalSplitError(RuntimeError):
    """Raised when a temporal split violates the frozen split specification."""


@dataclass(frozen=True)
class SplitWindow:
    """Inclusive timestep window."""

    name: str
    start: int
    end: int

    def contains(self, timestep: int) -> bool:
        """Return whether a timestep belongs to this window."""
        return self.start <= timestep <= self.end

    @property
    def timesteps(self) -> tuple[int, ...]:
        """Return all timesteps covered by the window."""
        return tuple(range(self.start, self.end + 1))


@dataclass(frozen=True)
class SplitSummary:
    """Summary statistics for one chronological split."""

    split: str
    start_timestep: int
    end_timestep: int
    temporal_rows: int
    unique_wallets: int
    illicit_rows: int
    licit_rows: int
    unknown_rows: int
    labeled_rows: int
    illicit_fraction_labeled: float


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise TemporalSplitError(f"Configuration must be a YAML mapping: {path}")
    return payload


def build_windows(config: Mapping[str, Any]) -> tuple[SplitWindow, ...]:
    """Build and validate chronological windows from configuration."""
    raw_windows = config.get("windows")
    if not isinstance(raw_windows, Mapping):
        raise TemporalSplitError("Missing 'windows' mapping in split configuration.")

    windows: list[SplitWindow] = []
    for name in ("train", "validation", "test_near", "test_far"):
        raw = raw_windows.get(name)
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) != 2:
            raise TemporalSplitError(f"Window {name!r} must contain [start, end].")
        start, end = int(raw[0]), int(raw[1])
        if start > end:
            raise TemporalSplitError(f"Window {name!r} has start > end.")
        windows.append(SplitWindow(name=name, start=start, end=end))

    previous_end: int | None = None
    seen: set[int] = set()
    for window in windows:
        if previous_end is not None and window.start <= previous_end:
            raise TemporalSplitError("Temporal split windows overlap or are unordered.")
        overlap = seen.intersection(window.timesteps)
        if overlap:
            raise TemporalSplitError(f"Duplicate timesteps detected: {sorted(overlap)}")
        seen.update(window.timesteps)
        previous_end = window.end

    policy = config.get("policy", {})
    if not isinstance(policy, Mapping):
        raise TemporalSplitError("'policy' must be a mapping.")

    if bool(policy.get("require_complete_timestep_coverage", True)):
        first = int(policy.get("expected_first_timestep", 1))
        last = int(policy.get("expected_last_timestep", 49))
        expected = set(range(first, last + 1))
        if seen != expected:
            missing = sorted(expected - seen)
            extra = sorted(seen - expected)
            raise TemporalSplitError(
                f"Temporal coverage mismatch. Missing={missing}, extra={extra}"
            )

    return tuple(windows)


def split_for_timestep(timestep: int, windows: Sequence[SplitWindow]) -> str:
    """Map a timestep to exactly one configured split."""
    matches = [window.name for window in windows if window.contains(timestep)]
    if len(matches) != 1:
        raise TemporalSplitError(f"Timestep {timestep} maps to {len(matches)} splits: {matches}")
    return matches[0]


def _dataset_paths(dataset_config: Mapping[str, Any]) -> tuple[Path, Path]:
    """Resolve canonical Elliptic++ feature and class file paths."""
    dataset_section = dataset_config.get("dataset")
    if not isinstance(dataset_section, Mapping):
        raise TemporalSplitError(
            "Dataset configuration is missing the canonical 'dataset' mapping."
        )

    root_value = dataset_section.get("root")
    if not isinstance(root_value, str):
        raise TemporalSplitError("Dataset configuration is missing string 'dataset.root'.")
    root = resolve_project_path(root_value)

    schema = dataset_config.get("schema")
    if not isinstance(schema, Mapping):
        raise TemporalSplitError("Dataset configuration is missing the canonical 'schema' mapping.")

    features = schema.get("features")
    classes = schema.get("classes")
    if not isinstance(features, Mapping):
        raise TemporalSplitError("Dataset schema is missing 'features' mapping.")
    if not isinstance(classes, Mapping):
        raise TemporalSplitError("Dataset schema is missing 'classes' mapping.")

    features_file = features.get("file")
    classes_file = classes.get("file")
    if not isinstance(features_file, str):
        raise TemporalSplitError("Dataset schema is missing string 'schema.features.file'.")
    if not isinstance(classes_file, str):
        raise TemporalSplitError("Dataset schema is missing string 'schema.classes.file'.")

    return root / features_file, root / classes_file


def _read_class_map(
    path: Path,
    *,
    address_candidates: Sequence[str],
    class_candidates: Sequence[str],
) -> dict[str, str]:
    header = pd.read_csv(path, nrows=0)
    columns = [str(column) for column in header.columns]
    address_column = find_column(columns, address_candidates, fallback_index=0)
    class_column = find_column(columns, class_candidates, fallback_index=1)

    frame = pd.read_csv(path, usecols=[address_column, class_column], dtype=str)
    if frame[address_column].duplicated().any():
        raise TemporalSplitError("Duplicate wallet addresses found in class file.")
    return dict(zip(frame[address_column], frame[class_column], strict=True))


def _feature_schema(
    path: Path,
    dataset_config: Mapping[str, Any],
) -> tuple[str, str]:
    header = pd.read_csv(path, nrows=0)
    columns = [str(column) for column in header.columns]
    schema = dataset_config.get("schema", {})
    if not isinstance(schema, Mapping):
        raise TemporalSplitError("Dataset 'schema' must be a mapping.")

    features = schema.get("features", {})
    if not isinstance(features, Mapping):
        raise TemporalSplitError("Dataset feature schema must be a mapping.")

    address_candidates = features.get("address_column_candidates", ["address"])
    timestep_candidates = features.get(
        "timestep_column_candidates", ["time_step", "timestep", "Time step"]
    )
    if not isinstance(address_candidates, Sequence) or isinstance(address_candidates, (str, bytes)):
        raise TemporalSplitError("address_candidates must be a sequence.")
    if not isinstance(timestep_candidates, Sequence) or isinstance(
        timestep_candidates, (str, bytes)
    ):
        raise TemporalSplitError("timestep_candidates must be a sequence.")

    return (
        find_column(columns, [str(x) for x in address_candidates], fallback_index=0),
        find_column(columns, [str(x) for x in timestep_candidates], fallback_index=1),
    )


def _class_schema(dataset_config: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    schema = dataset_config.get("schema", {})
    if not isinstance(schema, Mapping):
        raise TemporalSplitError("Dataset 'schema' must be a mapping.")
    classes = schema.get("classes", {})
    if not isinstance(classes, Mapping):
        raise TemporalSplitError("Dataset class schema must be a mapping.")

    address = classes.get("address_column_candidates", ["address"])
    labels = classes.get("class_column_candidates", ["class", "label"])
    return [str(x) for x in address], [str(x) for x in labels]


def _safe_output_path(value: Any) -> Path:
    if not isinstance(value, str):
        raise TemporalSplitError("Output path must be a string.")
    path = Path(value)
    if path.is_absolute():
        raise TemporalSplitError(f"Absolute output path is forbidden: {value!r}")
    return PROJECT_ROOT / path


def generate_temporal_split(
    config_path: Path = PROJECT_ROOT / "configs/experiments/temporal_split.yaml",
) -> dict[str, Any]:
    """Generate split assignments, summaries, overlap diagnostics, and manifest."""
    split_config = _load_yaml(config_path)
    dataset_config_value = split_config.get("dataset_config")
    if not isinstance(dataset_config_value, str):
        raise TemporalSplitError("'dataset_config' must be a relative path.")
    dataset_config_path = _safe_output_path(dataset_config_value)
    dataset_config = _load_yaml(dataset_config_path)

    windows = build_windows(split_config)
    features_path, classes_path = _dataset_paths(dataset_config)
    class_address_candidates, class_candidates = _class_schema(dataset_config)
    class_map = _read_class_map(
        classes_path,
        address_candidates=class_address_candidates,
        class_candidates=class_candidates,
    )
    address_column, timestep_column = _feature_schema(features_path, dataset_config)

    audit_cfg = dataset_config.get("audit", {})
    chunk_size = (
        int(audit_cfg.get("chunk_size", 100_000)) if isinstance(audit_cfg, Mapping) else 100_000
    )

    labels_cfg = split_config.get("labels", {})
    if not isinstance(labels_cfg, Mapping):
        raise TemporalSplitError("'labels' must be a mapping.")
    illicit = str(labels_cfg.get("illicit", "1"))
    licit = str(labels_cfg.get("licit", "2"))
    unknown = str(labels_cfg.get("unknown", "3"))
    valid_labels = {illicit, licit, unknown}

    counters: dict[str, Counter[str]] = {window.name: Counter() for window in windows}
    wallets: dict[str, set[str]] = {window.name: set() for window in windows}

    outputs = split_config.get("outputs")
    if not isinstance(outputs, Mapping):
        raise TemporalSplitError("'outputs' must be a mapping.")
    assignments_path = _safe_output_path(outputs["assignments"])
    assignments_path.parent.mkdir(parents=True, exist_ok=True)

    total_rows = 0
    duplicate_address_timestep_rows = 0
    seen_pairs: set[tuple[str, int]] = set()

    with assignments_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row_id", "address", "timestep", "split", "label", "is_labeled"])

        for chunk in pd.read_csv(
            features_path,
            usecols=[address_column, timestep_column],
            dtype={address_column: str},
            chunksize=chunk_size,
        ):
            timestep_series = pd.Series(
                pd.to_numeric(chunk[timestep_column], errors="raise"),
                index=chunk.index,
                dtype="int64",
            )
            addresses = chunk[address_column].astype(str)

            for address, timestep in zip(addresses.tolist(), timestep_series.tolist(), strict=True):
                timestep_value = int(timestep)
                pair = (address, timestep_value)
                if pair in seen_pairs:
                    duplicate_address_timestep_rows += 1
                else:
                    seen_pairs.add(pair)

                label = class_map.get(address)
                if label is None:
                    raise TemporalSplitError(
                        f"Wallet {address!r} has no corresponding class label."
                    )
                if label not in valid_labels:
                    raise TemporalSplitError(
                        f"Unexpected class label {label!r} for wallet {address!r}."
                    )

                split = split_for_timestep(timestep_value, windows)
                is_labeled = label in {illicit, licit}
                writer.writerow(
                    [
                        total_rows,
                        address,
                        timestep_value,
                        split,
                        label,
                        int(is_labeled),
                    ]
                )
                counters[split][label] += 1
                wallets[split].add(address)
                total_rows += 1

    summaries: list[SplitSummary] = []
    for window in windows:
        counter = counters[window.name]
        illicit_rows = counter[illicit]
        licit_rows = counter[licit]
        labeled_rows = illicit_rows + licit_rows
        summaries.append(
            SplitSummary(
                split=window.name,
                start_timestep=window.start,
                end_timestep=window.end,
                temporal_rows=sum(counter.values()),
                unique_wallets=len(wallets[window.name]),
                illicit_rows=illicit_rows,
                licit_rows=licit_rows,
                unknown_rows=counter[unknown],
                labeled_rows=labeled_rows,
                illicit_fraction_labeled=(illicit_rows / labeled_rows if labeled_rows else 0.0),
            )
        )

    expected = dataset_config.get("expected", {})
    if isinstance(expected, Mapping):
        expected_rows = int(expected.get("temporal_interactions", total_rows))
        if total_rows != expected_rows:
            raise TemporalSplitError(
                f"Assignment row count mismatch: actual={total_rows}, expected={expected_rows}"
            )

    overlap: dict[str, Any] = {
        "duplicate_address_timestep_rows": duplicate_address_timestep_rows,
        "unique_address_timestep_pairs": len(seen_pairs),
        "pairwise_unique_wallet_overlap": {},
    }
    for left_index, left in enumerate(windows):
        for right in windows[left_index + 1 :]:
            common = wallets[left.name].intersection(wallets[right.name])
            key = f"{left.name}__{right.name}"
            overlap["pairwise_unique_wallet_overlap"][key] = {
                "count": len(common),
                "fraction_of_left": (
                    len(common) / len(wallets[left.name]) if wallets[left.name] else 0.0
                ),
                "fraction_of_right": (
                    len(common) / len(wallets[right.name]) if wallets[right.name] else 0.0
                ),
            }

    overlap["all_four_split_overlap"] = len(
        set.intersection(*(wallets[window.name] for window in windows))
    )

    summary_path = _safe_output_path(outputs["summary"])
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([asdict(summary) for summary in summaries]).to_csv(summary_path, index=False)

    overlap_path = _safe_output_path(outputs["overlap"])
    overlap_path.parent.mkdir(parents=True, exist_ok=True)
    with overlap_path.open("w", encoding="utf-8") as handle:
        json.dump(overlap, handle, indent=2, sort_keys=True)
        handle.write("\n")

    manifest_path = _safe_output_path(outputs["manifest"])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "name": str(split_config.get("name", "temporal_split")),
        "dataset": str(
            dataset_config["dataset"].get("name", "unknown")
            if isinstance(dataset_config.get("dataset"), Mapping)
            else "unknown"
        ),
        "windows": [asdict(window) for window in windows],
        "policy": split_config.get("policy", {}),
        "labels": dict(labels_cfg),
        "summaries": [asdict(summary) for summary in summaries],
        "source_files": {
            "features": {
                "path": str(features_path.relative_to(PROJECT_ROOT)),
                "sha256": file_sha256(features_path),
            },
            "classes": {
                "path": str(classes_path.relative_to(PROJECT_ROOT)),
                "sha256": file_sha256(classes_path),
            },
        },
        "outputs": {
            "assignments": str(assignments_path.relative_to(PROJECT_ROOT)),
            "summary": str(summary_path.relative_to(PROJECT_ROOT)),
            "overlap": str(overlap_path.relative_to(PROJECT_ROOT)),
        },
    }

    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")

    manifest["artifact_sha256"] = {
        "assignments": file_sha256(assignments_path),
        "summary": file_sha256(summary_path),
        "overlap": file_sha256(overlap_path),
        "manifest_without_artifact_hashes": file_sha256(manifest_path),
    }
    return manifest


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Generate deterministic Elliptic++ chronological splits."
    )
    parser.add_argument(
        "--config",
        default="configs/experiments/temporal_split.yaml",
        help="Project-root-relative split configuration path.",
    )
    args = parser.parse_args()
    config_path = Path(args.config)
    if config_path.is_absolute():
        raise TemporalSplitError("Absolute configuration paths are forbidden.")

    manifest = generate_temporal_split(PROJECT_ROOT / config_path)
    print("Temporal split generation: PASSED")
    print(f"Split: {manifest['name']}")
    overlap_path = PROJECT_ROOT / manifest["outputs"]["overlap"]
    with overlap_path.open("r", encoding="utf-8") as handle:
        overlap_diagnostics = json.load(handle)
    print(
        "Duplicate address/timestep rows retained: "
        f"{overlap_diagnostics['duplicate_address_timestep_rows']}"
    )
    for summary in manifest["summaries"]:
        print(
            f"{summary['split']}: T{summary['start_timestep']}-"
            f"T{summary['end_timestep']}, rows={summary['temporal_rows']}, "
            f"unique_wallets={summary['unique_wallets']}, "
            f"illicit={summary['illicit_rows']}, licit={summary['licit_rows']}, "
            f"unknown={summary['unknown_rows']}"
        )


if __name__ == "__main__":
    main()
