"""Strict-causal heterogeneous address-transaction graph utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
import torch

from src.data.build_strict_causal_actors import (
    build_timestamped_bipartite_edges,
    load_tx_time,
)
from src.models.hgt import EDGE_TYPES, EdgeType
from src.training.strict_causal_common import StrictCausalTrainingError
from src.training.strict_causal_graph_common import (
    TemporalGraphData,
    node_ids_for_frame,
)

TRANSACTION_FEATURE_DIM: Final = 1


@dataclass(frozen=True, slots=True)
class TemporalHeteroGraphData:
    """Deterministic bipartite graph state indexed by causal timestep."""

    transaction_ids: tuple[str, ...]
    transaction_timesteps: np.ndarray
    send_address_nodes: np.ndarray
    send_transaction_nodes: np.ndarray
    send_timesteps: np.ndarray
    receive_transaction_nodes: np.ndarray
    receive_address_nodes: np.ndarray
    receive_timesteps: np.ndarray

    @property
    def transaction_count(self) -> int:
        """Return the total transaction node universe."""
        return len(self.transaction_ids)

    @property
    def max_timestep(self) -> int:
        """Return the largest transaction timestep."""
        return int(self.transaction_timesteps.max())


@dataclass(frozen=True, slots=True)
class HeterogeneousSnapshot:
    """One strict-causal heterogeneous graph snapshot."""

    timestep: int
    address_features: np.ndarray
    transaction_features: np.ndarray
    edge_index_dict: dict[EdgeType, torch.Tensor]

    @property
    def transaction_nodes(self) -> int:
        """Return active transaction nodes at this timestep."""
        return len(self.transaction_features)

    @property
    def message_passing_edges(self) -> int:
        """Return edges across all directed HGT relation types."""
        return sum(int(edge_index.shape[1]) for edge_index in self.edge_index_dict.values())


def _transaction_node_ids(
    values: pd.Series,
    transaction_to_node: dict[str, int],
    *,
    label: str,
) -> np.ndarray:
    """Map transaction identifiers to deterministic integer nodes."""
    mapped = values.astype(str).map(transaction_to_node)
    if mapped.isna().any():
        raise StrictCausalTrainingError(f"{label} contains unknown transaction identifiers.")
    return np.asarray(mapped, dtype=np.int64)


def load_temporal_hetero_graph_data(
    addr_tx_path: Path,
    tx_addr_path: Path,
    tx_features_path: Path,
    address_graph: TemporalGraphData,
) -> TemporalHeteroGraphData:
    """Load the exact timestamped actor-transaction incidence graph."""
    tx_time = load_tx_time(tx_features_path).sort_values(
        ["timestep", "txId"],
        kind="stable",
        ignore_index=True,
    )
    transaction_ids = tuple(tx_time["txId"].astype(str).tolist())
    transaction_to_node = {tx_id: node_id for node_id, tx_id in enumerate(transaction_ids)}
    transaction_timesteps = np.asarray(
        tx_time["timestep"],
        dtype=np.int64,
    )

    send, receive = build_timestamped_bipartite_edges(
        addr_tx_path,
        tx_addr_path,
        tx_time[["txId", "timestep"]],
    )
    send = send.sort_values(
        ["timestep", "txId", "address"],
        kind="stable",
        ignore_index=True,
    )
    receive = receive.sort_values(
        ["timestep", "txId", "address"],
        kind="stable",
        ignore_index=True,
    )

    send_address_nodes = node_ids_for_frame(send, address_graph)
    receive_address_nodes = node_ids_for_frame(receive, address_graph)
    send_transaction_nodes = _transaction_node_ids(
        send["txId"],
        transaction_to_node,
        label="AddrTx incidence",
    )
    receive_transaction_nodes = _transaction_node_ids(
        receive["txId"],
        transaction_to_node,
        label="TxAddr incidence",
    )

    send_timesteps = np.asarray(send["timestep"], dtype=np.int64)
    receive_timesteps = np.asarray(receive["timestep"], dtype=np.int64)
    if len(transaction_timesteps) == 0:
        raise StrictCausalTrainingError("Heterogeneous graph contains no transactions.")
    if len(send_timesteps) == 0 or len(receive_timesteps) == 0:
        raise StrictCausalTrainingError("Heterogeneous graph requires both incidence directions.")

    return TemporalHeteroGraphData(
        transaction_ids=transaction_ids,
        transaction_timesteps=transaction_timesteps,
        send_address_nodes=send_address_nodes,
        send_transaction_nodes=send_transaction_nodes,
        send_timesteps=send_timesteps,
        receive_transaction_nodes=receive_transaction_nodes,
        receive_address_nodes=receive_address_nodes,
        receive_timesteps=receive_timesteps,
    )


def _edge_tensor(
    sources: np.ndarray,
    targets: np.ndarray,
) -> torch.Tensor:
    """Build one contiguous int64 edge-index tensor."""
    stacked = np.stack(
        (
            np.asarray(sources, dtype=np.int64),
            np.asarray(targets, dtype=np.int64),
        ),
        axis=0,
    )
    return torch.from_numpy(stacked).contiguous()


def heterogeneous_snapshot_at(
    graph: TemporalHeteroGraphData,
    address_features: np.ndarray,
    timestep: int,
    *,
    add_reverse_relations: bool,
) -> HeterogeneousSnapshot:
    """Build one bipartite snapshot using only transactions through timestep."""
    if timestep < 1 or timestep > graph.max_timestep:
        raise StrictCausalTrainingError(
            "Requested heterogeneous timestep is outside the observed horizon."
        )
    if address_features.ndim != 2:
        raise StrictCausalTrainingError("Address feature matrix must be two-dimensional.")

    transaction_end = int(
        np.searchsorted(
            graph.transaction_timesteps,
            timestep,
            side="right",
        )
    )
    send_end = int(np.searchsorted(graph.send_timesteps, timestep, side="right"))
    receive_end = int(np.searchsorted(graph.receive_timesteps, timestep, side="right"))

    sends = _edge_tensor(
        graph.send_address_nodes[:send_end],
        graph.send_transaction_nodes[:send_end],
    )
    pays = _edge_tensor(
        graph.receive_transaction_nodes[:receive_end],
        graph.receive_address_nodes[:receive_end],
    )
    edges: dict[EdgeType, torch.Tensor] = {
        EDGE_TYPES[0]: sends,
        EDGE_TYPES[2]: pays,
    }
    if add_reverse_relations:
        edges[EDGE_TYPES[1]] = sends.flip(0).contiguous()
        edges[EDGE_TYPES[3]] = pays.flip(0).contiguous()
    else:
        raise StrictCausalTrainingError(
            "T16 v1 requires reverse relations for bidirectional context."
        )

    transaction_features = np.ones(
        (transaction_end, TRANSACTION_FEATURE_DIM),
        dtype=np.float32,
    )
    return HeterogeneousSnapshot(
        timestep=timestep,
        address_features=np.asarray(
            address_features,
            dtype=np.float32,
        ),
        transaction_features=transaction_features,
        edge_index_dict=edges,
    )


def move_heterogeneous_snapshot(
    snapshot: HeterogeneousSnapshot,
    *,
    device: torch.device,
) -> tuple[
    dict[str, torch.Tensor],
    dict[EdgeType, torch.Tensor],
]:
    """Copy one heterogeneous snapshot to a training/inference device."""
    x_dict = {
        "address": torch.from_numpy(np.asarray(snapshot.address_features, dtype=np.float32)).to(
            device
        ),
        "transaction": torch.from_numpy(
            np.asarray(snapshot.transaction_features, dtype=np.float32)
        ).to(device),
    }
    edge_index_dict = {
        edge_type: edge_index.to(
            device=device,
            dtype=torch.long,
        )
        for edge_type, edge_index in snapshot.edge_index_dict.items()
    }
    return x_dict, edge_index_dict
