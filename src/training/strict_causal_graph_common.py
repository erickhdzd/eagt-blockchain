"""Causal graph-state utilities shared by strict graph baselines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
import torch

from src.training.strict_causal_common import StrictCausalTrainingError

EDGE_COLUMNS: Final = ("source", "target", "timestep")


@dataclass(frozen=True, slots=True)
class TemporalGraphData:
    """Deterministic CPU representation of causal actor features and edges."""

    addresses: tuple[str, ...]
    address_to_node: dict[str, int]
    predictor_count: int
    snapshot_nodes: np.ndarray
    snapshot_timesteps: np.ndarray
    snapshot_values: np.ndarray
    edge_sources: np.ndarray
    edge_targets: np.ndarray
    edge_timesteps: np.ndarray

    @property
    def node_count(self) -> int:
        """Return the number of unique wallet nodes."""
        return len(self.addresses)

    @property
    def max_timestep(self) -> int:
        """Return the largest timestep observed in snapshots or edges."""
        snapshot_max = int(self.snapshot_timesteps.max())
        edge_max = int(self.edge_timesteps.max())
        return max(snapshot_max, edge_max)


class CausalFeatureState:
    """Mutable carry-forward feature state with no future observations."""

    def __init__(self, graph: TemporalGraphData) -> None:
        self._graph = graph
        self._features = np.zeros(
            (graph.node_count, graph.predictor_count),
            dtype=np.float32,
        )
        self._cursor = 0
        self._timestep = 0

    @property
    def timestep(self) -> int:
        """Return the latest applied causal timestep."""
        return self._timestep

    def advance_to(self, timestep: int) -> np.ndarray:
        """Apply snapshot updates through the requested timestep."""
        if timestep < self._timestep:
            raise StrictCausalTrainingError("Causal feature state cannot move backward in time.")
        if timestep > self._graph.max_timestep:
            raise StrictCausalTrainingError(
                "Requested timestep exceeds the observed graph horizon."
            )

        timesteps = self._graph.snapshot_timesteps
        end = int(np.searchsorted(timesteps, timestep, side="right"))
        if end > self._cursor:
            nodes = self._graph.snapshot_nodes[self._cursor : end]
            values = self._graph.snapshot_values[self._cursor : end]
            self._features[nodes] = values
            self._cursor = end
        self._timestep = timestep
        return self._features

    def snapshot(self, timestep: int) -> np.ndarray:
        """Advance and return an independent feature matrix copy."""
        return self.advance_to(timestep).copy()


def _address_universe(index_frame: pd.DataFrame) -> tuple[str, ...]:
    """Return deterministic unique addresses in canonical modeling order."""
    addresses = index_frame["address"].astype(str).drop_duplicates(keep="first").tolist()
    if not addresses:
        raise StrictCausalTrainingError("Modeling index contains no wallet addresses.")
    return tuple(addresses)


def _map_addresses(
    values: pd.Series,
    address_to_node: dict[str, int],
    *,
    label: str,
) -> np.ndarray:
    """Map an address Series to deterministic integer node identifiers."""
    mapped = values.astype(str).map(address_to_node)
    if mapped.isna().any():
        raise StrictCausalTrainingError(
            f"{label} contains addresses outside the frozen node universe."
        )
    return mapped.to_numpy(dtype=np.int64)


def load_temporal_graph_data(
    snapshot_path: Path,
    edge_path: Path,
    index_frame: pd.DataFrame,
    predictors: list[str],
) -> TemporalGraphData:
    """Load all causal feature updates and timestamped address edges."""
    if len(predictors) != 9:
        raise StrictCausalTrainingError(
            "Strict graph baselines require exactly nine causal predictors."
        )
    if not edge_path.is_file():
        raise StrictCausalTrainingError(f"Temporal graph edge file is missing: {edge_path.name}.")

    addresses = _address_universe(index_frame)
    address_to_node = {address: node_id for node_id, address in enumerate(addresses)}

    snapshots = pd.read_csv(snapshot_path, dtype={"address": "string"})
    expected_snapshot_columns = ["address", "timestep", *predictors]
    if [str(column) for column in snapshots.columns] != expected_snapshot_columns:
        raise StrictCausalTrainingError("Strict causal snapshot schema changed unexpectedly.")
    snapshots["timestep"] = pd.to_numeric(
        snapshots["timestep"],
        errors="raise",
    ).astype("int64")
    snapshots = snapshots.sort_values(
        ["timestep"],
        kind="stable",
        ignore_index=True,
    )
    snapshot_nodes = _map_addresses(
        snapshots["address"],
        address_to_node,
        label="Strict causal snapshots",
    )
    snapshot_values = snapshots[predictors].to_numpy(
        dtype=np.float32,
        copy=True,
    )
    if not np.isfinite(snapshot_values).all():
        raise StrictCausalTrainingError(
            "Strict causal snapshot features contain non-finite values."
        )
    snapshot_timesteps = snapshots["timestep"].to_numpy(dtype=np.int64)

    edges = pd.read_csv(
        edge_path,
        usecols=list(EDGE_COLUMNS),
        dtype={"source": "string", "target": "string"},
    )
    edges["timestep"] = pd.to_numeric(
        edges["timestep"],
        errors="raise",
    ).astype("int64")
    edges = edges.sort_values(
        ["timestep"],
        kind="stable",
        ignore_index=True,
    )
    edge_sources = _map_addresses(
        edges["source"],
        address_to_node,
        label="Temporal edge sources",
    )
    edge_targets = _map_addresses(
        edges["target"],
        address_to_node,
        label="Temporal edge targets",
    )
    edge_timesteps = edges["timestep"].to_numpy(dtype=np.int64)

    if len(snapshot_timesteps) == 0 or len(edge_timesteps) == 0:
        raise StrictCausalTrainingError("Causal graph inputs must contain snapshots and edges.")
    if (
        int(np.min(np.asarray(snapshot_timesteps, dtype=np.int64))) < 1
        or int(np.min(np.asarray(edge_timesteps, dtype=np.int64))) < 1
    ):
        raise StrictCausalTrainingError("Causal graph timesteps must be positive.")

    return TemporalGraphData(
        addresses=addresses,
        address_to_node=address_to_node,
        predictor_count=len(predictors),
        snapshot_nodes=snapshot_nodes,
        snapshot_timesteps=snapshot_timesteps,
        snapshot_values=snapshot_values,
        edge_sources=edge_sources,
        edge_targets=edge_targets,
        edge_timesteps=edge_timesteps,
    )


def edge_index_at(
    graph: TemporalGraphData,
    timestep: int,
    *,
    add_reverse_edges: bool,
    include_self_loops: bool,
) -> torch.Tensor:
    """Return the timestamp-censored edge index for one graph snapshot."""
    end = int(
        np.searchsorted(
            graph.edge_timesteps,
            timestep,
            side="right",
        )
    )
    sources = graph.edge_sources[:end]
    targets = graph.edge_targets[:end]

    if not include_self_loops:
        keep = sources != targets
        sources = sources[keep]
        targets = targets[keep]

    if add_reverse_edges:
        original_sources = sources
        sources = np.concatenate((original_sources, targets))
        targets = np.concatenate((targets, original_sources))

    stacked = np.stack((sources, targets), axis=0)
    return torch.from_numpy(np.asarray(stacked, dtype=np.int64)).contiguous()


def node_ids_for_frame(
    frame: pd.DataFrame,
    graph: TemporalGraphData,
) -> np.ndarray:
    """Map one labeled observation frame to graph node identifiers."""
    return _map_addresses(
        frame["address"],
        graph.address_to_node,
        label="Evaluation observations",
    )


def collapse_training_targets(
    train_frame: pd.DataFrame,
    graph: TemporalGraphData,
) -> tuple[np.ndarray, np.ndarray]:
    """Collapse repeated training observations to one static node target."""
    consistency = train_frame.groupby(
        "address",
        sort=False,
    )["target"].nunique()
    if int(consistency.max()) != 1:
        raise StrictCausalTrainingError("A training wallet has conflicting binary labels.")

    unique = train_frame.drop_duplicates(
        ["address"],
        keep="last",
    )
    node_ids = node_ids_for_frame(unique, graph)
    targets = unique["target"].to_numpy(dtype=np.int8)
    if np.unique(targets).size != 2:
        raise StrictCausalTrainingError("Collapsed training nodes must contain both classes.")
    return node_ids, targets
