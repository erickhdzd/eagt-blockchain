"""Build strict as-of-time Elliptic++ actor graph features."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.audit.config_common import load_mapping, relative_project_path
from src.utils.paths import PROJECT_ROOT
from src.utils.reproducibility import file_sha256


class StrictCausalBuilderError(RuntimeError):
    """Raised when strict causal reconstruction cannot be completed safely."""


@dataclass(frozen=True)
class BuilderPaths:
    """Canonical source and output paths."""

    wallets_features: Path
    addr_tx: Path
    tx_addr: Path
    tx_features: Path
    snapshots: Path
    temporal_edges: Path
    manifest: Path


def _load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML mapping."""
    return load_mapping(path, error_type=StrictCausalBuilderError)


def _relative_path(value: Any) -> Path:
    """Resolve a project-root-relative path."""
    return relative_project_path(
        value,
        error_type=StrictCausalBuilderError,
        type_message="Expected a project-root-relative path.",
    )


def _paths(config: dict[str, Any]) -> BuilderPaths:
    """Resolve configured paths."""
    inputs = config.get("inputs")
    outputs = config.get("outputs")
    if not isinstance(inputs, dict) or not isinstance(outputs, dict):
        raise StrictCausalBuilderError("Configuration requires 'inputs' and 'outputs' mappings.")
    return BuilderPaths(
        wallets_features=_relative_path(inputs.get("wallets_features")),
        addr_tx=_relative_path(inputs.get("addr_tx")),
        tx_addr=_relative_path(inputs.get("tx_addr")),
        tx_features=_relative_path(inputs.get("tx_features")),
        snapshots=_relative_path(outputs.get("snapshots")),
        temporal_edges=_relative_path(outputs.get("temporal_edges")),
        manifest=_relative_path(outputs.get("manifest")),
    )


def _require_files(paths: BuilderPaths) -> None:
    """Fail closed when a required source file is absent."""
    required = (
        paths.wallets_features,
        paths.addr_tx,
        paths.tx_addr,
        paths.tx_features,
    )
    missing = [path for path in required if not path.exists()]
    if missing:
        rendered = ", ".join(str(path.relative_to(PROJECT_ROOT)) for path in missing)
        raise StrictCausalBuilderError(f"Missing required source files: {rendered}")


def load_tx_time(tx_features_path: Path) -> pd.DataFrame:
    """Load the unique transaction-to-timestep mapping."""
    header = pd.read_csv(tx_features_path, nrows=0)
    columns = [str(column) for column in header.columns]
    if "txId" not in columns or "Time step" not in columns:
        raise StrictCausalBuilderError("txs_features.csv must contain 'txId' and 'Time step'.")

    frame = pd.read_csv(
        tx_features_path,
        usecols=["txId", "Time step"],
        dtype={"txId": "string"},
    )
    timestep = pd.to_numeric(frame["Time step"], errors="raise")
    frame["timestep"] = pd.Series(
        timestep,
        index=frame.index,
        dtype="int64",
    )
    frame = frame.drop(columns=["Time step"])

    if frame["txId"].duplicated().any():
        raise StrictCausalBuilderError(
            "Transaction identifiers are not unique in txs_features.csv."
        )
    if not frame["timestep"].between(1, 49).all():
        raise StrictCausalBuilderError("Transaction timestep outside 1-49.")
    return frame


def _resolve_two_column_edge(
    path: Path,
    expected_columns: tuple[str, str],
    address_aliases: tuple[str, ...],
) -> pd.DataFrame:
    """Load, validate, and normalize one bipartite edge file."""
    frame = pd.read_csv(path, dtype="string")
    columns = [str(column) for column in frame.columns]

    if len(columns) != 2:
        raise StrictCausalBuilderError(
            f"Unexpected column count in {path.name}: {columns}; expected exactly two columns."
        )

    tx_columns = [column for column in columns if column == "txId"]
    address_columns = [column for column in columns if column in address_aliases]

    if len(tx_columns) != 1 or len(address_columns) != 1:
        raise StrictCausalBuilderError(
            f"Unexpected columns in {path.name}: {columns}; expected exactly "
            f"one 'txId' column and one address column from "
            f"{list(address_aliases)}."
        )

    address_column = address_columns[0]
    canonical = frame.rename(columns={address_column: "address"})
    canonical = canonical[list(expected_columns)]

    if canonical.isna().any().any():
        raise StrictCausalBuilderError(f"Missing values found in {path.name}.")
    if (canonical["address"].str.len() == 0).any():
        raise StrictCausalBuilderError(f"Empty address found in {path.name}.")
    if (canonical["txId"].str.len() == 0).any():
        raise StrictCausalBuilderError(f"Empty transaction identifier found in {path.name}.")

    return canonical


def build_timestamped_bipartite_edges(
    addr_tx_path: Path,
    tx_addr_path: Path,
    tx_time: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach the unique transaction timestep to both actor edge directions."""
    addr_tx = _resolve_two_column_edge(
        addr_tx_path,
        ("address", "txId"),
        ("input_address", "address"),
    )
    tx_addr = _resolve_two_column_edge(
        tx_addr_path,
        ("txId", "address"),
        ("output_address", "address"),
    )

    send = addr_tx.merge(
        tx_time,
        on="txId",
        how="left",
        validate="many_to_one",
    )
    receive = tx_addr.merge(
        tx_time,
        on="txId",
        how="left",
        validate="many_to_one",
    )
    if send["timestep"].isna().any() or receive["timestep"].isna().any():
        raise StrictCausalBuilderError("At least one actor edge has no transaction timestep.")

    send["timestep"] = send["timestep"].astype("int64")
    receive["timestep"] = receive["timestep"].astype("int64")
    send = send.drop_duplicates(["address", "txId"], keep="first")
    receive = receive.drop_duplicates(["txId", "address"], keep="first")
    return send, receive


def build_temporal_address_edges(
    send: pd.DataFrame,
    receive: pd.DataFrame,
) -> pd.DataFrame:
    """Reconstruct timestamped address-to-address transaction paths."""
    left = send.rename(columns={"address": "source"})
    right = receive.rename(columns={"address": "target"})

    edges = left.merge(
        right[["txId", "target", "timestep"]],
        on=["txId", "timestep"],
        how="inner",
        validate="many_to_many",
    )
    edges = edges[["source", "target", "txId", "timestep"]]
    edges = edges.drop_duplicates(
        ["source", "target", "txId", "timestep"],
        keep="first",
    )
    edges["is_self_loop"] = edges["source"].eq(edges["target"])
    edges = edges.sort_values(
        ["timestep", "txId", "source", "target"],
        kind="stable",
        ignore_index=True,
    )
    return edges


def load_snapshot_keys(wallets_features_path: Path) -> pd.DataFrame:
    """Load only canonical address/timestep observation keys from actor features."""
    header = pd.read_csv(wallets_features_path, nrows=0)
    columns = [str(column) for column in header.columns]
    if "address" not in columns or "Time step" not in columns:
        raise StrictCausalBuilderError(
            "wallets_features.csv must contain 'address' and 'Time step'."
        )

    frame = pd.read_csv(
        wallets_features_path,
        usecols=["address", "Time step"],
        dtype={"address": "string"},
    )
    timestep = pd.to_numeric(frame["Time step"], errors="raise")
    frame["timestep"] = pd.Series(
        timestep,
        index=frame.index,
        dtype="int64",
    )
    frame = frame.drop(columns=["Time step"])
    frame = frame.drop_duplicates(
        ["address", "timestep"],
        keep="first",
    )
    if not frame["timestep"].between(1, 49).all():
        raise StrictCausalBuilderError("Actor timestep outside 1-49.")
    return frame.sort_values(
        ["address", "timestep"],
        kind="stable",
        ignore_index=True,
    )


def _events_by_address_timestep(
    send: pd.DataFrame,
    receive: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate incident transaction events for each address and timestep."""
    sent = (
        send.groupby(["address", "timestep"], sort=False)
        .agg(
            sent_tx_count=("txId", "size"),
            unique_sent_tx_count=("txId", "nunique"),
        )
        .reset_index()
    )
    received = (
        receive.groupby(["address", "timestep"], sort=False)
        .agg(
            received_tx_count=("txId", "size"),
            unique_received_tx_count=("txId", "nunique"),
        )
        .reset_index()
    )

    events = sent.merge(
        received,
        on=["address", "timestep"],
        how="outer",
        validate="one_to_one",
    )
    count_columns = [
        "sent_tx_count",
        "unique_sent_tx_count",
        "received_tx_count",
        "unique_received_tx_count",
    ]
    events[count_columns] = events[count_columns].fillna(0).astype("int64")
    events["incident_tx_count"] = events["sent_tx_count"] + events["received_tx_count"]
    return events.sort_values(
        ["address", "timestep"],
        kind="stable",
        ignore_index=True,
    )


def build_causal_snapshots(
    snapshot_keys: pd.DataFrame,
    send: pd.DataFrame,
    receive: pd.DataFrame,
) -> pd.DataFrame:
    """Build strictly causal cumulative structural features vectorially."""
    events = _events_by_address_timestep(send, receive).copy()
    events["address"] = events["address"].astype("string")

    keys = snapshot_keys.copy()
    keys["address"] = keys["address"].astype("string")
    keys = keys.sort_values(
        ["address", "timestep"],
        kind="stable",
        ignore_index=True,
    )

    events = events.sort_values(
        ["address", "timestep"],
        kind="stable",
        ignore_index=True,
    )

    grouped = events.groupby("address", sort=False)
    events["sent_tx_count_so_far"] = grouped["sent_tx_count"].cumsum()
    events["received_tx_count_so_far"] = grouped["received_tx_count"].cumsum()
    events["incident_tx_count_so_far"] = grouped["incident_tx_count"].cumsum()
    events["unique_sent_tx_count_so_far"] = grouped["unique_sent_tx_count"].cumsum()
    events["unique_received_tx_count_so_far"] = grouped["unique_received_tx_count"].cumsum()
    events["active_timesteps_so_far"] = grouped.cumcount() + 1
    events["first_seen_timestep"] = grouped["timestep"].transform("min")
    events["last_seen_timestep_so_far"] = events["timestep"]

    feature_columns = [
        "sent_tx_count_so_far",
        "received_tx_count_so_far",
        "incident_tx_count_so_far",
        "unique_sent_tx_count_so_far",
        "unique_received_tx_count_so_far",
        "active_timesteps_so_far",
        "first_seen_timestep",
        "last_seen_timestep_so_far",
    ]

    right = events[["address", "timestep", *feature_columns]].copy()

    snapshots = pd.merge_asof(
        keys.sort_values(["timestep", "address"], kind="stable"),
        right.sort_values(["timestep", "address"], kind="stable"),
        on="timestep",
        by="address",
        direction="backward",
        allow_exact_matches=True,
    )

    snapshots[feature_columns] = snapshots[feature_columns].fillna(0).astype("int64")
    snapshots["lifetime_timesteps_so_far"] = (
        (snapshots["last_seen_timestep_so_far"] - snapshots["first_seen_timestep"] + 1)
        .where(
            snapshots["first_seen_timestep"] > 0,
            0,
        )
        .astype("int64")
    )

    ordered = [
        "address",
        "timestep",
        "sent_tx_count_so_far",
        "received_tx_count_so_far",
        "incident_tx_count_so_far",
        "unique_sent_tx_count_so_far",
        "unique_received_tx_count_so_far",
        "active_timesteps_so_far",
        "first_seen_timestep",
        "last_seen_timestep_so_far",
        "lifetime_timesteps_so_far",
    ]
    snapshots = snapshots[ordered].sort_values(
        ["address", "timestep"],
        kind="stable",
        ignore_index=True,
    )

    if len(snapshots) != len(keys):
        raise StrictCausalBuilderError(
            "Strict causal snapshot row count changed during vectorized merge."
        )
    if snapshots.duplicated(["address", "timestep"]).any():
        raise StrictCausalBuilderError(
            "Strict causal snapshots contain duplicate observation keys."
        )

    return snapshots


def validate_causality(snapshots: pd.DataFrame) -> None:
    """Validate mechanical as-of-time invariants."""
    if (snapshots["last_seen_timestep_so_far"] > snapshots["timestep"]).any():
        raise StrictCausalBuilderError("Future last-seen timestep detected in causal snapshots.")
    if (snapshots["first_seen_timestep"] > snapshots["timestep"]).any():
        raise StrictCausalBuilderError("Future first-seen timestep detected in causal snapshots.")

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
    grouped = snapshots.groupby("address", sort=False)
    for column in cumulative_columns:
        differences = grouped[column].diff().dropna()
        if (differences < 0).any():
            raise StrictCausalBuilderError(f"Non-monotonic cumulative feature detected: {column}")


def run_builder(config_path: Path) -> dict[str, Any]:
    """Run strict causal feature and graph reconstruction."""
    total_start = time.perf_counter()

    config = _load_yaml(config_path)
    paths = _paths(config)
    _require_files(paths)

    stage_start = time.perf_counter()
    tx_time = load_tx_time(paths.tx_features)
    print(
        "Stage 1/7 transaction timestep mapping: COMPLETED "
        f"({time.perf_counter() - stage_start:.2f} s)",
        flush=True,
    )

    stage_start = time.perf_counter()
    send, receive = build_timestamped_bipartite_edges(
        paths.addr_tx,
        paths.tx_addr,
        tx_time,
    )
    print(
        "Stage 2/7 timestamped bipartite edges: COMPLETED "
        f"({time.perf_counter() - stage_start:.2f} s)",
        flush=True,
    )

    stage_start = time.perf_counter()
    temporal_edges = build_temporal_address_edges(send, receive)
    print(
        f"Stage 3/7 temporal address edges: COMPLETED ({time.perf_counter() - stage_start:.2f} s)",
        flush=True,
    )

    stage_start = time.perf_counter()
    snapshot_keys = load_snapshot_keys(paths.wallets_features)
    print(
        f"Stage 4/7 snapshot keys: COMPLETED ({time.perf_counter() - stage_start:.2f} s)",
        flush=True,
    )

    stage_start = time.perf_counter()
    snapshots = build_causal_snapshots(snapshot_keys, send, receive)
    print(
        "Stage 5/7 vectorized causal snapshots: COMPLETED "
        f"({time.perf_counter() - stage_start:.2f} s)",
        flush=True,
    )

    stage_start = time.perf_counter()
    validate_causality(snapshots)
    print(
        f"Stage 6/7 causality validation: PASSED ({time.perf_counter() - stage_start:.2f} s)",
        flush=True,
    )

    paths.snapshots.parent.mkdir(parents=True, exist_ok=True)
    paths.temporal_edges.parent.mkdir(parents=True, exist_ok=True)
    paths.manifest.parent.mkdir(parents=True, exist_ok=True)

    stage_start = time.perf_counter()
    snapshots.to_csv(paths.snapshots, index=False)
    temporal_edges.to_csv(paths.temporal_edges, index=False)
    print(
        f"Stage 7/7 output serialization: COMPLETED ({time.perf_counter() - stage_start:.2f} s)",
        flush=True,
    )

    feature_columns = [
        column for column in snapshots.columns if column not in {"address", "timestep"}
    ]
    manifest = {
        "status": "FROZEN_CANDIDATE",
        "name": str(
            config.get(
                "name",
                "elliptic_pp_strict_causal_actor_features_v1",
            )
        ),
        "protocol": {
            "prediction_history_rule": "Only transaction events with timestep <= t.",
            "original_actor_predictors_used": False,
            "transaction_features_used_as_predictors": False,
            "transaction_features_usage": (
                "txId and Time step are used only to timestamp actor-transaction edges."
            ),
            "static_addraddr_used": False,
            "edge_column_normalization": {
                "AddrTx_edgelist.csv": "input_address -> address",
                "TxAddr_edgelist.csv": "output_address -> address",
            },
            "temporal_edge_semantics": (
                "source address -> transaction at timestep -> target address"
            ),
            "self_loops_preserved": True,
            "snapshot_key_source": "address and Time step columns from wallets_features.csv only",
            "snapshot_builder": "vectorized_groupby_cumsum_merge_asof",
        },
        "counts": {
            "transactions": len(tx_time),
            "timestamped_addr_tx_edges": len(send),
            "timestamped_tx_addr_edges": len(receive),
            "temporal_address_edges": len(temporal_edges),
            "self_loop_edges": int(temporal_edges["is_self_loop"].sum()),
            "causal_snapshots": len(snapshots),
            "unique_snapshot_wallets": int(snapshots["address"].nunique()),
            "causal_predictor_count": len(feature_columns),
        },
        "causal_predictors": feature_columns,
        "outputs": {
            "snapshots": str(paths.snapshots.relative_to(PROJECT_ROOT)),
            "temporal_edges": str(paths.temporal_edges.relative_to(PROJECT_ROOT)),
        },
        "input_hashes": {
            "wallets_features": file_sha256(paths.wallets_features),
            "addr_tx": file_sha256(paths.addr_tx),
            "tx_addr": file_sha256(paths.tx_addr),
            "tx_features": file_sha256(paths.tx_features),
        },
        "output_hashes": {
            "snapshots": file_sha256(paths.snapshots),
            "temporal_edges": file_sha256(paths.temporal_edges),
        },
        "runtime_seconds": {
            "total": time.perf_counter() - total_start,
        },
    }

    with paths.manifest.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")

    return manifest


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Build strict as-of-time Elliptic++ actor structural features and graph."
    )
    parser.add_argument(
        "--config",
        default="configs/datasets/elliptic_pp_strict_causal.yaml",
        help="Project-root-relative builder configuration path.",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if config_path.is_absolute():
        raise StrictCausalBuilderError("Absolute configuration paths are forbidden.")

    manifest = run_builder(PROJECT_ROOT / config_path)
    counts = manifest["counts"]
    print("Strict causal actor builder: COMPLETED")
    print(f"Transactions: {counts['transactions']}")
    print(f"Timestamped AddrTx edges: {counts['timestamped_addr_tx_edges']}")
    print(f"Timestamped TxAddr edges: {counts['timestamped_tx_addr_edges']}")
    print(f"Temporal address edges: {counts['temporal_address_edges']}")
    print(f"Causal snapshots: {counts['causal_snapshots']}")
    print(f"Causal predictors: {counts['causal_predictor_count']}")
    print("Causality validation: PASSED")


if __name__ == "__main__":
    main()
