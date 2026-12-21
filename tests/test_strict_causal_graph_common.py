"""Tests for strict causal graph-state reconstruction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.training.strict_causal_graph_common import (
    CausalFeatureState,
    TemporalGraphData,
    collapse_training_targets,
    edge_index_at,
)


def _graph() -> TemporalGraphData:
    """Create one deterministic two-node temporal graph."""
    return TemporalGraphData(
        addresses=("a", "b"),
        address_to_node={"a": 0, "b": 1},
        predictor_count=2,
        snapshot_nodes=np.asarray([0, 1, 0], dtype=np.int64),
        snapshot_timesteps=np.asarray([1, 1, 2], dtype=np.int64),
        snapshot_values=np.asarray(
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            dtype=np.float32,
        ),
        edge_sources=np.asarray([0, 1], dtype=np.int64),
        edge_targets=np.asarray([1, 0], dtype=np.int64),
        edge_timesteps=np.asarray([1, 2], dtype=np.int64),
    )


def test_feature_state_is_causal_and_carry_forward() -> None:
    """Future feature updates are unavailable before their timestep."""
    state = CausalFeatureState(_graph())
    at_one = state.snapshot(1)
    at_two = state.snapshot(2)

    assert np.array_equal(at_one[0], np.asarray([1.0, 2.0]))
    assert np.array_equal(at_two[0], np.asarray([5.0, 6.0]))
    assert np.array_equal(at_two[1], np.asarray([3.0, 4.0]))


def test_edge_index_is_time_censored_and_reversible() -> None:
    """Only edges available by t are exposed to GraphSAGE."""
    graph = _graph()
    edge_index = edge_index_at(
        graph,
        1,
        add_reverse_edges=True,
        include_self_loops=False,
    )
    assert edge_index.shape == (2, 2)
    pairs = set(
        zip(
            edge_index[0].tolist(),
            edge_index[1].tolist(),
            strict=True,
        )
    )
    assert pairs == {(0, 1), (1, 0)}


def test_training_targets_collapse_repeated_wallets() -> None:
    """Repeated observations become one consistent training node label."""
    frame = pd.DataFrame(
        {
            "address": ["a", "a", "b"],
            "target": [1, 1, 0],
        }
    )
    node_ids, targets = collapse_training_targets(frame, _graph())
    assert node_ids.tolist() == [0, 1]
    assert targets.tolist() == [1, 0]
