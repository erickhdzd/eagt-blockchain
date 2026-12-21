"""Audit causal recoverability of Elliptic++ Actors graph structure."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd

from src.audit.config_common import load_mapping, relative_project_path
from src.audit.config_common import required_mapping as require_config_mapping
from src.utils.paths import PROJECT_ROOT
from src.utils.reproducibility import file_sha256


class CausalGraphAuditError(RuntimeError):
    """Raised when causal graph recoverability cannot be validated."""


# Bind the audit-specific exception to the shared configuration utilities.
load_yaml = partial(load_mapping, error_type=CausalGraphAuditError)
required_mapping = partial(require_config_mapping, error_type=CausalGraphAuditError)
project_path = partial(
    relative_project_path,
    error_type=CausalGraphAuditError,
    type_message="Expected a project-root-relative path string.",
)


def inspect_csv(path: Path) -> dict[str, Any]:
    """Inspect CSV header and row count without loading the entire file at once."""
    if not path.exists():
        return {
            "exists": False,
            "path": str(path.relative_to(PROJECT_ROOT)),
        }

    header = pd.read_csv(str(path), nrows=0)
    rows = 0
    for chunk in pd.read_csv(str(path), chunksize=250_000):
        rows += len(chunk)

    return {
        "exists": True,
        "path": str(path.relative_to(PROJECT_ROOT)),
        "sha256": file_sha256(path),
        "columns": [str(column) for column in header.columns],
        "row_count": rows,
    }


def identify_transaction_columns(columns: list[str]) -> tuple[str | None, str | None]:
    """Identify transaction identifier and timestep columns conservatively."""
    normalized = {column.strip().lower(): column for column in columns}

    tx_column = None
    for candidate in ("txid", "tx_id", "transaction", "transaction_id"):
        if candidate in normalized:
            tx_column = normalized[candidate]
            break

    timestep_column = None
    for candidate in ("time step", "time_step", "timestep"):
        if candidate in normalized:
            timestep_column = normalized[candidate]
            break

    if tx_column is None and columns:
        tx_column = columns[0]
    if timestep_column is None and len(columns) >= 2:
        second = columns[1].strip().lower()
        if "time" in second or "step" in second:
            timestep_column = columns[1]

    return tx_column, timestep_column


def audit_transaction_time_mapping(
    transaction_feature_path: Path,
    addr_tx_path: Path,
    tx_addr_path: Path,
) -> dict[str, Any]:
    """Assess whether bipartite actor edges can be assigned causal timesteps."""
    if not transaction_feature_path.exists():
        return {
            "available": False,
            "reason": "Transaction feature file is not available locally.",
            "causal_bipartite_reconstruction_possible": False,
        }

    header = pd.read_csv(str(transaction_feature_path), nrows=0)
    columns = [str(column) for column in header.columns]
    tx_column, timestep_column = identify_transaction_columns(columns)

    if tx_column is None or timestep_column is None:
        return {
            "available": True,
            "columns": columns,
            "transaction_id_column": tx_column,
            "timestep_column": timestep_column,
            "causal_bipartite_reconstruction_possible": False,
            "reason": "Transaction ID or timestep column could not be resolved.",
        }

    tx_time = pd.read_csv(
        str(transaction_feature_path),
        usecols=[tx_column, timestep_column],
    )
    tx_time[tx_column] = tx_time[tx_column].astype("string")
    numeric_timestep = pd.to_numeric(tx_time[timestep_column], errors="raise")
    tx_time[timestep_column] = pd.Series(
        numeric_timestep,
        index=tx_time.index,
        dtype="int64",
    )

    if tx_time[tx_column].duplicated().any():
        raise CausalGraphAuditError(
            "Transaction feature file contains duplicate transaction identifiers."
        )
    if not tx_time[timestep_column].between(1, 49).all():
        raise CausalGraphAuditError("Transaction timestep values fall outside expected range 1-49.")

    known_tx = set(tx_time[tx_column].astype(str).tolist())
    edge_results: dict[str, Any] = {}

    for name, path in (("addr_tx", addr_tx_path), ("tx_addr", tx_addr_path)):
        edge_header = pd.read_csv(str(path), nrows=0)
        edge_columns = [str(column) for column in edge_header.columns]
        tx_candidates = [
            column
            for column in edge_columns
            if column.strip().lower() in {"txid", "tx_id", "transaction_id"}
        ]
        if not tx_candidates:
            if len(edge_columns) != 2:
                raise CausalGraphAuditError(f"Cannot resolve transaction column in {path}.")
            tx_edge_column = edge_columns[1] if name == "addr_tx" else edge_columns[0]
        else:
            tx_edge_column = tx_candidates[0]

        total = 0
        matched = 0
        unmatched_examples: list[str] = []

        for chunk in pd.read_csv(
            str(path),
            usecols=[tx_edge_column],
            chunksize=250_000,
        ):
            tx_values = chunk[tx_edge_column].astype(str)
            total += len(tx_values)
            mask = tx_values.isin(known_tx)
            matched += int(mask.to_numpy(dtype=bool, na_value=False).sum())
            if len(unmatched_examples) < 5:
                missing = tx_values.loc[~mask].head(5 - len(unmatched_examples))
                unmatched_examples.extend(missing.tolist())

        edge_results[name] = {
            "rows": total,
            "matched_transaction_ids": matched,
            "match_fraction": matched / total if total else None,
            "unmatched_examples": unmatched_examples,
        }

    complete = all(result["match_fraction"] == 1.0 for result in edge_results.values())

    return {
        "available": True,
        "transaction_id_column": tx_column,
        "timestep_column": timestep_column,
        "transaction_rows": len(tx_time),
        "transaction_timesteps": sorted(int(value) for value in tx_time[timestep_column].unique()),
        "edge_mapping": edge_results,
        "causal_bipartite_reconstruction_possible": complete,
    }


def derive_decision(
    addr_addr: Mapping[str, Any],
    addr_tx: Mapping[str, Any],
    tx_addr: Mapping[str, Any],
    transaction_mapping: Mapping[str, Any],
) -> dict[str, Any]:
    """Derive the causal graph reconstruction decision."""
    actor_edges_exist = all(bool(item.get("exists")) for item in (addr_addr, addr_tx, tx_addr))
    if not actor_edges_exist:
        return {
            "status": "MISSING_ACTOR_EDGE_FILES",
            "recommendation": (
                "Restore the canonical Elliptic++ Actors edge files before continuing."
            ),
        }

    addr_addr_columns = [str(value) for value in addr_addr.get("columns", [])]
    addr_tx_columns = [str(value) for value in addr_tx.get("columns", [])]
    tx_addr_columns = [str(value) for value in tx_addr.get("columns", [])]

    actor_edges_have_explicit_time = any(
        "time" in column.lower() or "step" in column.lower()
        for column in [
            *addr_addr_columns,
            *addr_tx_columns,
            *tx_addr_columns,
        ]
    )

    bipartite_possible = bool(transaction_mapping.get("causal_bipartite_reconstruction_possible"))

    if bipartite_possible:
        status = "CAUSAL_BIPARTITE_GRAPH_RECOVERABLE"
        recommendation = (
            "Timestamp AddrTx and TxAddr edges using the unique transaction "
            "timestep from txs_features.csv. Reconstruct causal address-address "
            "interactions from timestamped address->transaction->address paths. "
            "Do not use the static AddrAddr edge list as a strict temporal graph."
        )
    else:
        status = "TRANSACTION_TIME_MAPPING_REQUIRED"
        recommendation = (
            "The actor edge lists do not provide sufficient temporal metadata "
            "on their own. Acquire and validate Elliptic++ Transactions "
            "txs_features.csv so each txId can be mapped to its unique timestep."
        )

    return {
        "status": status,
        "actor_edge_files_have_explicit_timestep": actor_edges_have_explicit_time,
        "static_addraddr_allowed_in_strict_protocol": False,
        "timestamped_bipartite_edges_recoverable": bipartite_possible,
        "recommendation": recommendation,
    }


def run_audit(config_path: Path) -> dict[str, Any]:
    """Run causal recoverability audit."""
    config = load_yaml(config_path)
    inputs = required_mapping(config, "inputs")
    outputs = required_mapping(config, "outputs")

    addr_addr_path = project_path(inputs.get("addr_addr"))
    addr_tx_path = project_path(inputs.get("addr_tx"))
    tx_addr_path = project_path(inputs.get("tx_addr"))
    transaction_feature_path = project_path(inputs.get("transaction_features"))

    addr_addr = inspect_csv(addr_addr_path)
    addr_tx = inspect_csv(addr_tx_path)
    tx_addr = inspect_csv(tx_addr_path)

    transaction_mapping = audit_transaction_time_mapping(
        transaction_feature_path,
        addr_tx_path,
        tx_addr_path,
    )
    decision = derive_decision(
        addr_addr,
        addr_tx,
        tx_addr,
        transaction_mapping,
    )

    summary = {
        "status": "COMPLETED",
        "audit_name": str(
            config.get(
                "name",
                "elliptic_pp_causal_graph_reconstruction_audit",
            )
        ),
        "files": {
            "addr_addr": addr_addr,
            "addr_tx": addr_tx,
            "tx_addr": tx_addr,
            "transaction_features": {
                "exists": transaction_feature_path.exists(),
                "path": str(transaction_feature_path.relative_to(PROJECT_ROOT)),
                "sha256": (
                    file_sha256(transaction_feature_path)
                    if transaction_feature_path.exists()
                    else None
                ),
            },
        },
        "transaction_time_mapping": transaction_mapping,
        "decision": decision,
        "methodological_note": (
            "Static actor edges are not assigned artificial timestamps. "
            "Strict temporal reconstruction is permitted only when edge activation "
            "time is recoverable from source data."
        ),
    }

    summary_path = project_path(outputs.get("summary"))
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return summary


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Audit Elliptic++ graph files for strict causal temporal reconstruction."
    )
    parser.add_argument(
        "--config",
        default="configs/experiments/causal_graph_reconstruction_audit.yaml",
        help="Project-root-relative audit configuration path.",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if config_path.is_absolute():
        raise CausalGraphAuditError("Absolute configuration paths are forbidden.")

    summary = run_audit(PROJECT_ROOT / config_path)
    print("Causal graph reconstruction audit: COMPLETED")
    print(f"Decision: {summary['decision']['status']}")
    print(
        "Actor edges have explicit timestep: "
        f"{summary['decision']['actor_edge_files_have_explicit_timestep']}"
    )
    print(
        "Timestamped bipartite edges recoverable: "
        f"{summary['decision']['timestamped_bipartite_edges_recoverable']}"
    )
    print(summary["decision"]["recommendation"])


if __name__ == "__main__":
    main()
