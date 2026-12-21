"""Read-only integrity, schema, graph, and temporal audit for Elliptic++ Actors."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.audit.config_common import load_mapping
from src.utils.paths import PROJECT_ROOT
from src.utils.reproducibility import file_sha256


class DatasetAuditError(RuntimeError):
    """Raised when a dataset fails a mandatory audit requirement."""


@dataclass(frozen=True, slots=True)
class FileIntegrityResult:
    """Integrity result for one raw file."""

    filename: str
    size_bytes: int
    expected_size_bytes: int
    sha256: str
    expected_sha256: str
    size_matches: bool
    sha256_matches: bool


@dataclass(frozen=True, slots=True)
class CsvSummary:
    """Basic CSV-level summary."""

    filename: str
    rows: int
    columns: int
    column_names: list[str]
    missing_values: int
    duplicate_rows: int


@dataclass(frozen=True, slots=True)
class GraphSummary:
    """Address-graph structural summary."""

    addr_addr_edges: int
    addr_tx_edges: int
    tx_addr_edges: int
    addr_tx_addr_edges_total: int
    addr_addr_self_loops: int
    addr_addr_duplicate_edges: int
    addr_tx_duplicate_edges: int
    tx_addr_duplicate_edges: int
    addresses_observed_in_any_edge: int
    isolated_wallets: int
    connected_components_addr_addr: int
    largest_component_size_addr_addr: int
    degree_min_addr_addr: int
    degree_median_addr_addr: float
    degree_mean_addr_addr: float
    degree_max_addr_addr: int


@dataclass(frozen=True, slots=True)
class DatasetAuditReport:
    """Complete Elliptic++ Actors audit report."""

    dataset_name: str
    integrity: list[FileIntegrityResult]
    csv_summaries: list[CsvSummary]
    unique_wallets: int
    temporal_interactions: int
    detected_feature_count: int
    time_steps: list[int]
    class_counts: dict[str, int]
    duplicate_class_addresses: int
    duplicate_address_timestep_rows: int
    feature_missing_values: int
    non_numeric_feature_values: int
    constant_features: list[str]
    graph: GraphSummary
    timestep_rows: list[dict[str, int]]


class _UnionFind:
    """Memory-efficient disjoint-set structure for address components."""

    def __init__(self, size: int) -> None:
        self.parent = np.arange(size, dtype=np.int64)
        self.rank = np.zeros(size, dtype=np.uint8)

    def find(self, value: int) -> int:
        """Return the representative of a set with path compression."""
        parent = self.parent
        root = value
        while int(parent[root]) != root:
            root = int(parent[root])
        while int(parent[value]) != value:
            next_value = int(parent[value])
            parent[value] = root
            value = next_value
        return root

    def union(self, left: int, right: int) -> None:
        """Union two sets by rank."""
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return

        rank = self.rank
        parent = self.parent
        if rank[left_root] < rank[right_root]:
            parent[left_root] = right_root
        elif rank[left_root] > rank[right_root]:
            parent[right_root] = left_root
        else:
            parent[right_root] = left_root
            rank[left_root] += 1


def _load_config(path: Path) -> dict[str, Any]:
    return load_mapping(
        path,
        error_type=DatasetAuditError,
        message="Dataset configuration must be a YAML mapping.",
    )


def resolve_project_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        raise DatasetAuditError(f"Absolute project path is forbidden in configuration: {value!r}.")
    return PROJECT_ROOT / path


def normalize_column_name(name: str) -> str:
    return " ".join(name.strip().lower().replace("_", " ").split())


def find_column(
    columns: Sequence[str],
    candidates: Sequence[str],
    *,
    fallback_index: int,
) -> str:
    normalized = {normalize_column_name(column): column for column in columns}
    for candidate in candidates:
        match = normalized.get(normalize_column_name(candidate))
        if match is not None:
            return match

    if fallback_index >= len(columns):
        raise DatasetAuditError(f"Unable to infer required column from columns: {list(columns)!r}.")
    return columns[fallback_index]


def resolve_feature_columns(
    feature_path: Path,
    address_candidates: Sequence[str],
    timestep_candidates: Sequence[str],
) -> tuple[list[str], str, str, list[str]]:
    """Resolve feature columns in their original CSV order."""
    columns = [str(column) for column in pd.read_csv(feature_path, nrows=0).columns]
    address = find_column(columns, address_candidates, fallback_index=0)
    timestep = find_column(columns, timestep_candidates, fallback_index=1)
    predictors = [column for column in columns if column not in {address, timestep}]
    return columns, address, timestep, predictors


def _integrity_results(
    dataset_root: Path,
    configured_files: Mapping[str, Any],
) -> list[FileIntegrityResult]:
    results: list[FileIntegrityResult] = []
    for filename, metadata in configured_files.items():
        path = dataset_root / filename
        if not path.is_file():
            raise DatasetAuditError(f"Required raw file is missing: {path}")

        expected_sha256 = str(metadata["sha256"]).lower()
        expected_size = int(metadata["size_bytes"])
        actual_size = path.stat().st_size
        actual_sha256 = file_sha256(path)

        result = FileIntegrityResult(
            filename=filename,
            size_bytes=actual_size,
            expected_size_bytes=expected_size,
            sha256=actual_sha256,
            expected_sha256=expected_sha256,
            size_matches=actual_size == expected_size,
            sha256_matches=actual_sha256.lower() == expected_sha256,
        )
        results.append(result)

        if not result.size_matches or not result.sha256_matches:
            raise DatasetAuditError(
                f"Raw-file integrity failure for {filename!r}: "
                f"size_matches={result.size_matches}, "
                f"sha256_matches={result.sha256_matches}."
            )
    return results


def _count_repeated_hashes(
    hashes: np.ndarray,
    seen: set[int],
) -> int:
    """Count previously observed hashes, updating the shared seen set."""
    duplicates = 0
    for row_hash in hashes:
        key = int(row_hash)
        if key in seen:
            duplicates += 1
        else:
            seen.add(key)
    return duplicates


def _csv_summary(path: Path, *, chunk_size: int) -> CsvSummary:
    header = pd.read_csv(path, nrows=0)
    rows = 0
    missing_values = 0
    duplicate_rows = 0
    seen_hashes: set[int] = set()

    for chunk in pd.read_csv(path, chunksize=chunk_size, low_memory=False):
        rows += len(chunk)
        missing_values += int(chunk.isna().to_numpy().sum())

        hashes = pd.util.hash_pandas_object(chunk, index=False).to_numpy(
            dtype=np.uint64,
            copy=False,
        )
        duplicate_rows += _count_repeated_hashes(hashes, seen_hashes)

    return CsvSummary(
        filename=path.name,
        rows=rows,
        columns=len(header.columns),
        column_names=[str(column) for column in header.columns],
        missing_values=missing_values,
        duplicate_rows=duplicate_rows,
    )


def _read_classes(
    path: Path,
    candidates: Mapping[str, Sequence[str]],
) -> tuple[dict[str, str], int, dict[str, int], list[str]]:
    frame = pd.read_csv(path, low_memory=False)
    columns = [str(column) for column in frame.columns]
    address_column = find_column(
        columns,
        candidates["address"],
        fallback_index=0,
    )
    class_column = find_column(
        columns,
        candidates["class"],
        fallback_index=1,
    )

    addresses = frame[address_column].astype(str)
    labels = frame[class_column].astype(str).str.strip()

    duplicate_addresses = int((addresses.duplicated()).to_numpy(dtype=bool, na_value=False).sum())
    if duplicate_addresses:
        raise DatasetAuditError(
            f"Class table contains {duplicate_addresses} duplicate wallet addresses."
        )

    mapping = dict(zip(addresses.tolist(), labels.tolist(), strict=True))
    counts = {str(key): int(value) for key, value in labels.value_counts().items()}
    return mapping, duplicate_addresses, counts, columns


def _audit_features(
    path: Path,
    *,
    class_map: Mapping[str, str],
    address_candidates: Sequence[str],
    timestep_candidates: Sequence[str],
    chunk_size: int,
) -> tuple[
    int,
    int,
    list[int],
    int,
    int,
    int,
    list[str],
    dict[int, Counter[str]],
]:
    columns, address_column, timestep_column, predictor_columns = resolve_feature_columns(
        path, address_candidates, timestep_candidates
    )
    official_feature_columns = [column for column in columns if column != address_column]

    rows = 0
    duplicate_address_timestep = 0
    missing_values = 0
    non_numeric_values = 0
    seen_pairs: set[int] = set()
    timesteps: set[int] = set()
    timestep_classes: dict[int, Counter[str]] = {}
    global_min = {column: math.inf for column in predictor_columns}
    global_max = {column: -math.inf for column in predictor_columns}
    observed_numeric = {column: False for column in predictor_columns}

    for chunk in pd.read_csv(path, chunksize=chunk_size, low_memory=False):
        rows += len(chunk)
        missing_values += int(chunk[predictor_columns].isna().to_numpy().sum())

        pair_hashes = pd.util.hash_pandas_object(
            chunk[[address_column, timestep_column]],
            index=False,
        ).to_numpy(dtype=np.uint64, copy=False)
        duplicate_address_timestep += _count_repeated_hashes(
            pair_hashes,
            seen_pairs,
        )

        timestep_series = pd.Series(
            pd.to_numeric(chunk[timestep_column], errors="raise"),
            index=chunk.index,
            dtype="int64",
        )
        addresses = chunk[address_column].astype(str)
        labels = addresses.map(class_map)
        if labels.isna().any():
            missing_class_count = int((labels.isna()).to_numpy(dtype=bool, na_value=False).sum())
            raise DatasetAuditError(
                f"{missing_class_count} feature rows reference addresses absent "
                "from wallets_classes.csv."
            )

        for timestep, label in zip(
            timestep_series.tolist(),
            labels.astype(str).tolist(),
            strict=True,
        ):
            timestep_int = int(timestep)
            timesteps.add(timestep_int)
            timestep_classes.setdefault(timestep_int, Counter())[label] += 1

        numeric = chunk[predictor_columns].apply(pd.to_numeric, errors="coerce")
        source_non_missing = chunk[predictor_columns].notna()
        non_numeric_values += int((numeric.isna() & source_non_missing).to_numpy().sum())

        chunk_min = numeric.min(axis=0, skipna=True)
        chunk_max = numeric.max(axis=0, skipna=True)
        for column in predictor_columns:
            minimum = chunk_min[column]
            maximum = chunk_max[column]
            if pd.notna(minimum):
                observed_numeric[column] = True
                global_min[column] = min(global_min[column], float(minimum))
                global_max[column] = max(global_max[column], float(maximum))

    constant_features = [
        column
        for column in predictor_columns
        if observed_numeric[column] and global_min[column] == global_max[column]
    ]

    return (
        rows,
        len(official_feature_columns),
        sorted(timesteps),
        duplicate_address_timestep,
        missing_values,
        non_numeric_values,
        constant_features,
        timestep_classes,
    )


def _edge_audit(
    path: Path,
    *,
    address_endpoint_indices: Sequence[int],
    chunk_size: int,
    address_to_index: Mapping[str, int],
    union_find: _UnionFind | None,
    degree: np.ndarray | None,
    addresses_seen: set[str],
) -> tuple[int, int, int]:
    header = pd.read_csv(path, nrows=0)
    columns = [str(column) for column in header.columns]
    if len(columns) < 2:
        raise DatasetAuditError(f"Edge file {path.name!r} has fewer than two columns.")

    rows = 0
    duplicate_edges = 0
    self_loops = 0
    seen_hashes: set[int] = set()

    for chunk in pd.read_csv(path, chunksize=chunk_size, low_memory=False):
        if len(chunk.columns) < 2:
            raise DatasetAuditError(f"Malformed edge chunk in {path.name!r}.")

        rows += len(chunk)
        first = chunk.iloc[:, 0].astype(str)
        second = chunk.iloc[:, 1].astype(str)

        hashes = pd.util.hash_pandas_object(chunk.iloc[:, :2], index=False).to_numpy(
            dtype=np.uint64,
            copy=False,
        )
        for edge_hash in hashes:
            key = int(edge_hash)
            if key in seen_hashes:
                duplicate_edges += 1
            else:
                seen_hashes.add(key)

        for endpoint_index in address_endpoint_indices:
            endpoint = first if endpoint_index == 0 else second
            addresses_seen.update(endpoint.tolist())

        if union_find is not None:
            self_loops += int((first == second).to_numpy(dtype=bool, na_value=False).sum())
            for source, target in zip(first.tolist(), second.tolist(), strict=True):
                source_index = address_to_index.get(source)
                target_index = address_to_index.get(target)
                if source_index is None or target_index is None:
                    continue
                union_find.union(source_index, target_index)
                if degree is not None:
                    degree[source_index] += 1
                    degree[target_index] += 1

    return rows, duplicate_edges, self_loops


def _component_statistics(union_find: _UnionFind) -> tuple[int, int]:
    counts: Counter[int] = Counter()
    for index in range(len(union_find.parent)):
        counts[union_find.find(index)] += 1
    if not counts:
        return 0, 0
    return len(counts), max(counts.values())


def _degree_statistics(degree: np.ndarray) -> tuple[int, float, float, int]:
    if degree.size == 0:
        return 0, 0.0, 0.0, 0
    return (
        int(degree.min()),
        float(np.median(degree)),
        float(np.mean(degree)),
        int(degree.max()),
    )


def build_timestep_rows(
    timesteps: Iterable[int],
    timestep_classes: Mapping[int, Counter[str]],
    *,
    illicit_label: str = "1",
    licit_label: str = "2",
    unknown_label: str = "3",
) -> list[dict[str, int]]:
    rows: list[dict[str, int]] = []
    for timestep in sorted(timesteps):
        counts = timestep_classes.get(timestep, Counter())
        rows.append(
            {
                "timestep": timestep,
                "nodes": int(sum(counts.values())),
                "illicit": int(counts.get(illicit_label, 0)),
                "licit": int(counts.get(licit_label, 0)),
                "unknown": int(counts.get(unknown_label, 0)),
            }
        )
    return rows


def _validate_expected(
    report: DatasetAuditReport,
    expected: Mapping[str, Any],
    *,
    strict: bool,
) -> None:
    checks = {
        "unique_wallets": (report.unique_wallets, int(expected["unique_wallets"])),
        "temporal_interactions": (
            report.temporal_interactions,
            int(expected["temporal_interactions"]),
        ),
        "addr_addr_edges": (
            report.graph.addr_addr_edges,
            int(expected["addr_addr_edges"]),
        ),
        "addr_tx_addr_edges": (
            report.graph.addr_tx_addr_edges_total,
            int(expected["addr_tx_addr_edges"]),
        ),
        "time_steps": (len(report.time_steps), int(expected["time_steps"])),
        "features": (report.detected_feature_count, int(expected["features"])),
    }

    failures = [
        f"{name}: actual={actual}, expected={expected_value}"
        for name, (actual, expected_value) in checks.items()
        if actual != expected_value
    ]

    expected_classes = {str(key): int(value) for key, value in expected["class_counts"].items()}
    if report.class_counts != expected_classes:
        failures.append(f"class_counts: actual={report.class_counts}, expected={expected_classes}")

    if strict and failures:
        raise DatasetAuditError("Dataset cardinality audit failed: " + "; ".join(failures))


def _write_outputs(
    report: DatasetAuditReport,
    *,
    json_path: Path,
    timestep_csv_path: Path,
) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    timestep_csv_path.parent.mkdir(parents=True, exist_ok=True)

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(asdict(report), handle, indent=2, sort_keys=True)
        handle.write("\n")

    fieldnames = ["timestep", "nodes", "illicit", "licit", "unknown"]
    with timestep_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(report.timestep_rows)


def audit_dataset(config_path: Path) -> DatasetAuditReport:
    """Run the complete read-only Elliptic++ Actors audit."""
    config = _load_config(config_path)
    dataset = config["dataset"]
    integrity_config = config["integrity"]
    expected = config["expected"]
    schema = config["schema"]
    audit = config["audit"]

    dataset_root = resolve_project_path(str(dataset["root"]))
    chunk_size = int(audit["chunk_size"])
    if chunk_size <= 0:
        raise DatasetAuditError("audit.chunk_size must be positive.")

    integrity = _integrity_results(dataset_root, integrity_config["files"])

    class_schema = schema["classes"]
    class_map, duplicate_class_addresses, class_counts, _ = _read_classes(
        dataset_root / str(class_schema["file"]),
        {
            "address": list(class_schema["address_column_candidates"]),
            "class": list(class_schema["class_column_candidates"]),
        },
    )

    address_to_index = {address: index for index, address in enumerate(class_map)}

    feature_schema = schema["features"]
    (
        temporal_interactions,
        feature_count,
        time_steps,
        duplicate_address_timestep_rows,
        feature_missing_values,
        non_numeric_feature_values,
        constant_features,
        timestep_classes,
    ) = _audit_features(
        dataset_root / str(feature_schema["file"]),
        class_map=class_map,
        address_candidates=list(feature_schema["address_column_candidates"]),
        timestep_candidates=list(feature_schema["timestep_column_candidates"]),
        chunk_size=chunk_size,
    )

    csv_summaries = [
        _csv_summary(dataset_root / filename, chunk_size=chunk_size)
        for filename in integrity_config["files"]
    ]

    addresses_seen: set[str] = set()
    union_find = _UnionFind(len(class_map))
    degree = np.zeros(len(class_map), dtype=np.int64)

    edge_schema = schema["edges"]
    addr_addr = edge_schema["addr_addr"]
    addr_addr_rows, addr_addr_duplicates, addr_addr_self_loops = _edge_audit(
        dataset_root / str(addr_addr["file"]),
        address_endpoint_indices=list(addr_addr["address_endpoint_indices"]),
        chunk_size=chunk_size,
        address_to_index=address_to_index,
        union_find=union_find,
        degree=degree,
        addresses_seen=addresses_seen,
    )

    addr_tx = edge_schema["addr_tx"]
    addr_tx_rows, addr_tx_duplicates, _ = _edge_audit(
        dataset_root / str(addr_tx["file"]),
        address_endpoint_indices=list(addr_tx["address_endpoint_indices"]),
        chunk_size=chunk_size,
        address_to_index=address_to_index,
        union_find=None,
        degree=None,
        addresses_seen=addresses_seen,
    )

    tx_addr = edge_schema["tx_addr"]
    tx_addr_rows, tx_addr_duplicates, _ = _edge_audit(
        dataset_root / str(tx_addr["file"]),
        address_endpoint_indices=list(tx_addr["address_endpoint_indices"]),
        chunk_size=chunk_size,
        address_to_index=address_to_index,
        union_find=None,
        degree=None,
        addresses_seen=addresses_seen,
    )

    connected_components, largest_component = _component_statistics(union_find)
    degree_min, degree_median, degree_mean, degree_max = _degree_statistics(degree)
    isolated_wallets = len(set(class_map).difference(addresses_seen))

    graph = GraphSummary(
        addr_addr_edges=addr_addr_rows,
        addr_tx_edges=addr_tx_rows,
        tx_addr_edges=tx_addr_rows,
        addr_tx_addr_edges_total=addr_tx_rows + tx_addr_rows,
        addr_addr_self_loops=addr_addr_self_loops,
        addr_addr_duplicate_edges=addr_addr_duplicates,
        addr_tx_duplicate_edges=addr_tx_duplicates,
        tx_addr_duplicate_edges=tx_addr_duplicates,
        addresses_observed_in_any_edge=len(addresses_seen),
        isolated_wallets=isolated_wallets,
        connected_components_addr_addr=connected_components,
        largest_component_size_addr_addr=largest_component,
        degree_min_addr_addr=degree_min,
        degree_median_addr_addr=degree_median,
        degree_mean_addr_addr=degree_mean,
        degree_max_addr_addr=degree_max,
    )

    timestep_rows = build_timestep_rows(time_steps, timestep_classes)

    report = DatasetAuditReport(
        dataset_name=str(dataset["name"]),
        integrity=integrity,
        csv_summaries=csv_summaries,
        unique_wallets=len(class_map),
        temporal_interactions=temporal_interactions,
        detected_feature_count=feature_count,
        time_steps=time_steps,
        class_counts=class_counts,
        duplicate_class_addresses=duplicate_class_addresses,
        duplicate_address_timestep_rows=duplicate_address_timestep_rows,
        feature_missing_values=feature_missing_values,
        non_numeric_feature_values=non_numeric_feature_values,
        constant_features=constant_features,
        graph=graph,
        timestep_rows=timestep_rows,
    )

    _validate_expected(
        report,
        expected,
        strict=bool(audit["strict_expected_counts"]),
    )

    output_json = resolve_project_path(str(audit["output_json"]))
    output_timestep_csv = resolve_project_path(str(audit["output_timestep_csv"]))
    _write_outputs(
        report,
        json_path=output_json,
        timestep_csv_path=output_timestep_csv,
    )
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit the raw Elliptic++ Actors dataset without modifying it."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/datasets/elliptic_pp_actors.yaml"),
        help="Project-root-relative dataset configuration path.",
    )
    return parser


def main() -> None:
    """CLI entry point."""
    args = _build_parser().parse_args()
    config_path = args.config
    if config_path.is_absolute():
        raise DatasetAuditError("--config must be project-root-relative.")

    report = audit_dataset(PROJECT_ROOT / config_path)
    print("Dataset audit: PASSED")
    print(f"Dataset: {report.dataset_name}")
    print(f"Unique wallets: {report.unique_wallets}")
    print(f"Temporal interactions: {report.temporal_interactions}")
    print(f"Detected features: {report.detected_feature_count}")
    print(f"Time steps: {len(report.time_steps)}")
    print(f"Class counts: {report.class_counts}")
    print(f"Address-address edges: {report.graph.addr_addr_edges}")
    print(f"Address-tx-address edges: {report.graph.addr_tx_addr_edges_total}")
    print(f"Isolated wallets: {report.graph.isolated_wallets}")
    print(f"Address-address connected components: {report.graph.connected_components_addr_addr}")


if __name__ == "__main__":
    main()
