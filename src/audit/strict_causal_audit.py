"""Audit the strict causal Elliptic++ representation before scientific freeze."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.audit.config_common import load_mapping, relative_project_path
from src.utils.paths import PROJECT_ROOT
from src.utils.reproducibility import file_sha256


class StrictCausalAuditError(RuntimeError):
    """Raised when the strict causal representation fails validation."""


@dataclass(frozen=True)
class AuditPaths:
    """Canonical input and output paths."""

    snapshots: Path
    temporal_edges: Path
    static_addraddr: Path
    summary: Path


def _load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML mapping."""
    return load_mapping(path, error_type=StrictCausalAuditError)


def _relative_path(value: Any) -> Path:
    """Resolve one project-root-relative path."""
    return relative_project_path(
        value,
        error_type=StrictCausalAuditError,
        type_message="Expected a project-root-relative path.",
    )


def _paths(config: dict[str, Any]) -> AuditPaths:
    """Resolve configured paths."""
    inputs = config.get("inputs")
    outputs = config.get("outputs")
    if not isinstance(inputs, dict) or not isinstance(outputs, dict):
        raise StrictCausalAuditError("Configuration requires 'inputs' and 'outputs' mappings.")
    return AuditPaths(
        snapshots=_relative_path(inputs.get("snapshots")),
        temporal_edges=_relative_path(inputs.get("temporal_edges")),
        static_addraddr=_relative_path(inputs.get("static_addraddr")),
        summary=_relative_path(outputs.get("summary")),
    )


def _require_files(paths: AuditPaths) -> None:
    """Fail closed when a required input is absent."""
    required = (
        paths.snapshots,
        paths.temporal_edges,
        paths.static_addraddr,
    )
    missing = [path for path in required if not path.exists()]
    if missing:
        rendered = ", ".join(str(path.relative_to(PROJECT_ROOT)) for path in missing)
        raise StrictCausalAuditError(f"Missing required input files: {rendered}")


def _expected_int(config: dict[str, Any], key: str) -> int:
    """Read one required integer from expected configuration."""
    expected = config.get("expected")
    if not isinstance(expected, dict):
        raise StrictCausalAuditError("Missing 'expected' mapping in audit config.")
    value = expected.get(key)
    if not isinstance(value, int):
        raise StrictCausalAuditError(f"Expected integer config value: expected.{key}")
    return value


def load_snapshots(
    path: Path,
    predictor_columns: list[str],
) -> pd.DataFrame:
    """Load the strict causal snapshots with exact required schema."""
    frame = pd.read_csv(path, dtype={"address": "string"})
    expected_columns = ["address", "timestep", *predictor_columns]
    columns = [str(column) for column in frame.columns]
    if columns != expected_columns:
        raise StrictCausalAuditError(
            f"Unexpected snapshot schema: {columns}; expected {expected_columns}."
        )

    integer_columns = ["timestep", *predictor_columns]
    for column in integer_columns:
        values = pd.to_numeric(frame[column], errors="raise")
        frame[column] = pd.Series(values, index=frame.index, dtype="int64")

    if frame.isna().any().any():
        raise StrictCausalAuditError("Missing values found in causal snapshots.")
    if (frame["address"].str.len() == 0).any():
        raise StrictCausalAuditError("Empty address found in causal snapshots.")
    return frame


def load_temporal_edges(path: Path) -> pd.DataFrame:
    """Load the reconstructed temporal address graph."""
    frame = pd.read_csv(
        path,
        dtype={
            "source": "string",
            "target": "string",
            "txId": "string",
        },
    )
    expected_columns = ["source", "target", "txId", "timestep", "is_self_loop"]
    columns = [str(column) for column in frame.columns]
    if columns != expected_columns:
        raise StrictCausalAuditError(
            f"Unexpected temporal-edge schema: {columns}; expected {expected_columns}."
        )

    timestep = pd.to_numeric(frame["timestep"], errors="raise")
    frame["timestep"] = pd.Series(timestep, index=frame.index, dtype="int64")

    self_loop_raw = frame["is_self_loop"]
    if self_loop_raw.dtype != bool:
        normalized = self_loop_raw.astype("string").str.lower()
        allowed = {"true", "false"}
        observed = set(normalized.dropna().unique())
        if not observed.issubset(allowed):
            raise StrictCausalAuditError("Temporal-edge is_self_loop contains non-boolean values.")
        frame["is_self_loop"] = normalized.eq("true")

    if frame.isna().any().any():
        raise StrictCausalAuditError("Missing values found in temporal edges.")
    return frame


def load_static_edges(path: Path) -> pd.DataFrame:
    """Load and normalize the official static address graph."""
    frame = pd.read_csv(path, dtype="string")
    columns = [str(column) for column in frame.columns]
    if len(columns) != 2:
        raise StrictCausalAuditError(
            f"Static AddrAddr edge list must contain exactly two columns: {columns}"
        )

    known_pairs = (
        ("address1", "address2"),
        ("input_address", "output_address"),
        ("source", "target"),
    )
    resolved: tuple[str, str] | None = None
    for source_col, target_col in known_pairs:
        if columns == [source_col, target_col]:
            resolved = (source_col, target_col)
            break

    if resolved is None:
        raise StrictCausalAuditError(f"Unsupported static AddrAddr columns: {columns}.")

    source_col, target_col = resolved
    normalized = frame.rename(columns={source_col: "source", target_col: "target"})[
        ["source", "target"]
    ]

    if normalized.isna().any().any():
        raise StrictCausalAuditError("Missing values found in static AddrAddr edges.")
    return normalized


def validate_snapshot_cardinality(
    snapshots: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, int]:
    """Validate snapshot rows, wallets, unique keys, and timesteps."""
    expected_rows = _expected_int(config, "causal_snapshots")
    expected_wallets = _expected_int(config, "unique_wallets")

    rows = len(snapshots)
    unique_wallets = int(snapshots["address"].nunique())
    duplicate_keys = int(snapshots.duplicated(["address", "timestep"], keep=False).sum())
    timesteps = sorted(int(value) for value in snapshots["timestep"].unique())

    expected = config["expected"]
    timestep_expected = expected.get("timesteps")
    if not isinstance(timestep_expected, dict):
        raise StrictCausalAuditError("Missing expected.timesteps mapping.")

    expected_min = int(timestep_expected["min"])
    expected_max = int(timestep_expected["max"])
    expected_count = int(timestep_expected["count"])

    failures: list[str] = []
    if rows != expected_rows:
        failures.append(f"snapshot rows={rows}, expected={expected_rows}")
    if unique_wallets != expected_wallets:
        failures.append(f"unique wallets={unique_wallets}, expected={expected_wallets}")
    if duplicate_keys != 0:
        failures.append(f"duplicate snapshot-key rows={duplicate_keys}")
    if len(timesteps) != expected_count:
        failures.append(f"timestep count={len(timesteps)}, expected={expected_count}")
    if timesteps:
        observed_min = timesteps[0]
        observed_max = timesteps[-1]
    else:
        observed_min = -1
        observed_max = -1

    if observed_min != expected_min or observed_max != expected_max:
        failures.append(
            f"timestep range={observed_min}-{observed_max}, expected={expected_min}-{expected_max}"
        )
    if timesteps != list(range(expected_min, expected_max + 1)):
        failures.append("timestep coverage is not contiguous")

    if failures:
        raise StrictCausalAuditError(
            "Snapshot cardinality validation failed: " + "; ".join(failures)
        )

    return {
        "rows": rows,
        "unique_wallets": unique_wallets,
        "duplicate_key_rows": duplicate_keys,
        "timestep_count": len(timesteps),
        "timestep_min": timesteps[0],
        "timestep_max": timesteps[-1],
    }


def validate_split_counts(
    snapshots: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, int]:
    """Validate frozen chronological split cardinalities."""
    windows = config.get("split_windows")
    expected = config.get("expected")
    if not isinstance(windows, dict) or not isinstance(expected, dict):
        raise StrictCausalAuditError("Audit config requires split_windows and expected mappings.")
    expected_rows = expected.get("split_rows")
    if not isinstance(expected_rows, dict):
        raise StrictCausalAuditError("Missing expected.split_rows mapping.")

    observed: dict[str, int] = {}
    for split_name, bounds in windows.items():
        if not isinstance(split_name, str) or not isinstance(bounds, list) or len(bounds) != 2:
            raise StrictCausalAuditError("Invalid split-window configuration.")
        start, end = int(bounds[0]), int(bounds[1])
        count = int(
            (snapshots["timestep"].between(start, end)).to_numpy(dtype=bool, na_value=False).sum()
        )
        observed[split_name] = count
        expected_count = expected_rows.get(split_name)
        if not isinstance(expected_count, int):
            raise StrictCausalAuditError(f"Missing expected split row count for {split_name}.")
        if count != expected_count:
            raise StrictCausalAuditError(
                f"Split {split_name} has {count} rows; expected {expected_count}."
            )
    return observed


def validate_snapshot_semantics(snapshots: pd.DataFrame) -> dict[str, int]:
    """Validate causal and algebraic snapshot invariants."""
    if (snapshots["timestep"] < 1).any():
        raise StrictCausalAuditError("Snapshot timestep below 1.")
    if snapshots["last_seen_timestep_so_far"].gt(snapshots["timestep"]).any():
        raise StrictCausalAuditError("Future last-seen timestep detected.")
    if snapshots["first_seen_timestep"].gt(snapshots["timestep"]).any():
        raise StrictCausalAuditError("Future first-seen timestep detected.")

    predictor_columns = [
        column for column in snapshots.columns if column not in {"address", "timestep"}
    ]
    if (snapshots[predictor_columns] < 0).any().any():
        raise StrictCausalAuditError("Negative causal predictor detected.")

    expected_incident = snapshots["sent_tx_count_so_far"] + snapshots["received_tx_count_so_far"]
    incident_mismatch = int(
        (snapshots["incident_tx_count_so_far"].ne(expected_incident))
        .to_numpy(dtype=bool, na_value=False)
        .sum()
    )
    if incident_mismatch:
        raise StrictCausalAuditError(
            f"Incident-count identity failed for {incident_mismatch} snapshots."
        )

    expected_lifetime = (
        snapshots["last_seen_timestep_so_far"] - snapshots["first_seen_timestep"] + 1
    ).where(
        snapshots["first_seen_timestep"] > 0,
        0,
    )
    lifetime_mismatch = int(
        (snapshots["lifetime_timesteps_so_far"].ne(expected_lifetime))
        .to_numpy(dtype=bool, na_value=False)
        .sum()
    )
    if lifetime_mismatch:
        raise StrictCausalAuditError(f"Lifetime identity failed for {lifetime_mismatch} snapshots.")

    zero_history = snapshots["first_seen_timestep"].eq(0)
    zero_history_columns = [
        "sent_tx_count_so_far",
        "received_tx_count_so_far",
        "incident_tx_count_so_far",
        "unique_sent_tx_count_so_far",
        "unique_received_tx_count_so_far",
        "active_timesteps_so_far",
        "last_seen_timestep_so_far",
        "lifetime_timesteps_so_far",
    ]
    zero_history_violations = int(
        (snapshots.loc[zero_history, zero_history_columns].ne(0).any(axis=1))
        .to_numpy(dtype=bool, na_value=False)
        .sum()
    )
    if zero_history_violations:
        raise StrictCausalAuditError(
            "Snapshots with no observed history contain non-zero causal values."
        )

    ordered = snapshots.sort_values(
        ["address", "timestep"],
        kind="stable",
    )
    grouped = ordered.groupby("address", sort=False)
    cumulative_columns = [
        "sent_tx_count_so_far",
        "received_tx_count_so_far",
        "incident_tx_count_so_far",
        "unique_sent_tx_count_so_far",
        "unique_received_tx_count_so_far",
        "active_timesteps_so_far",
        "last_seen_timestep_so_far",
        "lifetime_timesteps_so_far",
    ]
    non_monotonic: dict[str, int] = {}
    for column in cumulative_columns:
        count = int(
            (grouped[column].diff().dropna().lt(0)).to_numpy(dtype=bool, na_value=False).sum()
        )
        non_monotonic[column] = count
        if count:
            raise StrictCausalAuditError(
                f"Non-monotonic causal feature {column}: {count} decreases."
            )

    return {
        "incident_identity_mismatches": incident_mismatch,
        "lifetime_identity_mismatches": lifetime_mismatch,
        "zero_history_violations": zero_history_violations,
        "non_monotonic_total": sum(non_monotonic.values()),
    }


def validate_temporal_edges(
    temporal_edges: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, int]:
    """Validate temporal edge cardinality, time range, identity, and duplicates."""
    expected_rows = _expected_int(config, "temporal_address_edges")
    rows = len(temporal_edges)

    duplicate_rows = int(
        temporal_edges.duplicated(
            ["source", "target", "txId", "timestep"],
            keep=False,
        ).sum()
    )
    if rows != expected_rows:
        raise StrictCausalAuditError(f"Temporal edge rows={rows}; expected={expected_rows}.")
    if duplicate_rows:
        raise StrictCausalAuditError(f"Duplicate temporal-edge rows detected: {duplicate_rows}.")
    if not temporal_edges["timestep"].between(1, 49).all():
        raise StrictCausalAuditError("Temporal edge timestep outside 1-49.")

    expected_self_loop = temporal_edges["source"].eq(temporal_edges["target"])
    self_loop_mismatch = int(
        (temporal_edges["is_self_loop"].ne(expected_self_loop))
        .to_numpy(dtype=bool, na_value=False)
        .sum()
    )
    if self_loop_mismatch:
        raise StrictCausalAuditError(
            f"is_self_loop mismatch for {self_loop_mismatch} temporal edges."
        )

    return {
        "rows": rows,
        "duplicate_rows": duplicate_rows,
        "self_loop_edges": int(expected_self_loop.to_numpy(dtype=bool, na_value=False).sum()),
        "timestep_min": int(temporal_edges["timestep"].min()),
        "timestep_max": int(temporal_edges["timestep"].max()),
    }


def validate_static_equivalence(
    temporal_edges: pd.DataFrame,
    static_edges: pd.DataFrame,
) -> dict[str, int]:
    """Validate exact multiset equivalence with the official static AddrAddr list."""
    reconstructed = temporal_edges[["source", "target"]].copy()

    static_counts = (
        static_edges.groupby(["source", "target"], sort=False)
        .size()
        .rename("static_count")
        .reset_index()
    )
    reconstructed_counts = (
        reconstructed.groupby(["source", "target"], sort=False)
        .size()
        .rename("reconstructed_count")
        .reset_index()
    )

    comparison = static_counts.merge(
        reconstructed_counts,
        on=["source", "target"],
        how="outer",
        validate="one_to_one",
    )
    comparison[["static_count", "reconstructed_count"]] = (
        comparison[["static_count", "reconstructed_count"]].fillna(0).astype("int64")
    )

    mismatched_pairs = int(
        (comparison["static_count"].ne(comparison["reconstructed_count"]))
        .to_numpy(dtype=bool, na_value=False)
        .sum()
    )
    missing_from_reconstruction = int(
        (comparison["reconstructed_count"] == 0).to_numpy(dtype=bool, na_value=False).sum()
    )
    extra_in_reconstruction = int(
        (comparison["static_count"] == 0).to_numpy(dtype=bool, na_value=False).sum()
    )

    if mismatched_pairs:
        raise StrictCausalAuditError(
            "Temporal reconstruction is not multiset-equivalent to "
            f"AddrAddr_edgelist.csv: mismatched_pairs={mismatched_pairs}, "
            f"missing_pairs={missing_from_reconstruction}, "
            f"extra_pairs={extra_in_reconstruction}."
        )

    return {
        "static_rows": len(static_edges),
        "reconstructed_rows": len(reconstructed),
        "unique_static_pairs": len(static_counts),
        "unique_reconstructed_pairs": len(reconstructed_counts),
        "mismatched_pair_multiplicities": mismatched_pairs,
        "missing_pairs": missing_from_reconstruction,
        "extra_pairs": extra_in_reconstruction,
    }


def run_audit(config_path: Path) -> dict[str, Any]:
    """Run the complete strict causal representation audit."""
    config = _load_yaml(config_path)
    paths = _paths(config)
    _require_files(paths)

    schema = config.get("schema")
    if not isinstance(schema, dict):
        raise StrictCausalAuditError("Missing schema mapping.")
    predictor_columns = schema.get("predictor_columns")
    if (
        not isinstance(predictor_columns, list)
        or not predictor_columns
        or not all(isinstance(column, str) for column in predictor_columns)
    ):
        raise StrictCausalAuditError("Invalid schema.predictor_columns.")

    snapshots = load_snapshots(paths.snapshots, predictor_columns)
    temporal_edges = load_temporal_edges(paths.temporal_edges)
    static_edges = load_static_edges(paths.static_addraddr)

    snapshot_cardinality = validate_snapshot_cardinality(snapshots, config)
    split_counts = validate_split_counts(snapshots, config)
    snapshot_semantics = validate_snapshot_semantics(snapshots)
    temporal_edge_validation = validate_temporal_edges(temporal_edges, config)
    static_equivalence = validate_static_equivalence(
        temporal_edges,
        static_edges,
    )

    result = {
        "status": "PASSED",
        "scientific_freeze_ready": True,
        "name": str(
            config.get(
                "name",
                "elliptic_pp_strict_causal_audit_v1",
            )
        ),
        "snapshot_cardinality": snapshot_cardinality,
        "split_counts": split_counts,
        "snapshot_semantics": snapshot_semantics,
        "temporal_edges": temporal_edge_validation,
        "static_graph_equivalence": static_equivalence,
        "predictor_columns": predictor_columns,
        "input_hashes": {
            "snapshots": file_sha256(paths.snapshots),
            "temporal_edges": file_sha256(paths.temporal_edges),
            "static_addraddr": file_sha256(paths.static_addraddr),
        },
        "scientific_interpretation": {
            "strict_prediction_rule": (
                "Every causal snapshot uses structural transaction history "
                "observable at or before its timestep."
            ),
            "static_graph_role": (
                "AddrAddr_edgelist.csv is used only as an independent "
                "equivalence audit, never as the strict temporal graph source."
            ),
            "t12b_gate": "UNBLOCKED",
        },
    }

    paths.summary.parent.mkdir(parents=True, exist_ok=True)
    with paths.summary.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")

    return result


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Audit strict causal Elliptic++ snapshots and reconstructed temporal graph."
    )
    parser.add_argument(
        "--config",
        default="configs/experiments/strict_causal_audit.yaml",
        help="Project-root-relative audit configuration path.",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if config_path.is_absolute():
        raise StrictCausalAuditError("Absolute configuration paths are forbidden.")

    result = run_audit(PROJECT_ROOT / config_path)
    print("Strict causal representation audit: PASSED")
    print(f"Snapshots: {result['snapshot_cardinality']['rows']}")
    print(f"Unique wallets: {result['snapshot_cardinality']['unique_wallets']}")
    print(f"Temporal edges: {result['temporal_edges']['rows']}")
    print("Static graph equivalence: EXACT MULTISET MATCH")
    print(f"Frozen split rows: {result['split_counts']}")
    print("Scientific freeze ready: True")
    print("T12b gate: UNBLOCKED")


if __name__ == "__main__":
    main()
