"""Tests for strict-causal heterogeneous graph snapshots."""

from __future__ import annotations

import numpy as np

from src.training.strict_causal_hetero_graph_common import (
    TemporalHeteroGraphData,
    heterogeneous_snapshot_at,
)


def hetero_fixture() -> TemporalHeteroGraphData:
    """Create a tiny deterministic two-timestep bipartite graph."""
    return TemporalHeteroGraphData(
        transaction_ids=("tx1", "tx2"),
        transaction_timesteps=np.asarray([1, 2], dtype=np.int64),
        send_address_nodes=np.asarray([0, 1], dtype=np.int64),
        send_transaction_nodes=np.asarray([0, 1], dtype=np.int64),
        send_timesteps=np.asarray([1, 2], dtype=np.int64),
        receive_transaction_nodes=np.asarray([0, 1], dtype=np.int64),
        receive_address_nodes=np.asarray([1, 0], dtype=np.int64),
        receive_timesteps=np.asarray([1, 2], dtype=np.int64),
    )


def test_snapshot_censors_future_transactions_and_edges() -> None:
    """T1 cannot expose the T2 transaction node or incidence edges."""
    snapshot = heterogeneous_snapshot_at(
        hetero_fixture(),
        np.zeros((2, 9), dtype=np.float32),
        1,
        add_reverse_relations=True,
    )
    assert snapshot.transaction_nodes == 1
    assert snapshot.message_passing_edges == 4
    assert len(snapshot.edge_index_dict) == 4


def test_transaction_features_are_constant_and_noninformative() -> None:
    """T16 transaction nodes receive only the frozen constant-one feature."""
    snapshot = heterogeneous_snapshot_at(
        hetero_fixture(),
        np.zeros((2, 9), dtype=np.float32),
        2,
        add_reverse_relations=True,
    )
    assert snapshot.transaction_features.shape == (2, 1)
    assert np.array_equal(
        snapshot.transaction_features,
        np.ones((2, 1), dtype=np.float32),
    )
