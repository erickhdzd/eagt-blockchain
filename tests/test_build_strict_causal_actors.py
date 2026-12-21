"""Tests for strict Elliptic++ causal actor reconstruction."""

from __future__ import annotations

import pandas as pd

from src.data.build_strict_causal_actors import (
    build_causal_snapshots,
    build_temporal_address_edges,
    validate_causality,
)


def _send() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "address": ["a", "a", "b"],
            "txId": ["tx1", "tx2", "tx2"],
            "timestep": [1, 3, 3],
        }
    )


def _receive() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "txId": ["tx1", "tx2", "tx2"],
            "address": ["b", "c", "a"],
            "timestep": [1, 3, 3],
        }
    )


def test_temporal_address_edges_preserve_transaction_time() -> None:
    edges = build_temporal_address_edges(_send(), _receive())
    assert set(edges["timestep"]) == {1, 3}
    assert not any(int(value) > 3 for value in edges["timestep"])


def test_snapshot_features_are_as_of_time() -> None:
    keys = pd.DataFrame(
        {
            "address": ["a", "a", "a", "b", "b"],
            "timestep": [1, 2, 3, 1, 3],
        }
    )
    snapshots = build_causal_snapshots(keys, _send(), _receive())
    a_rows = snapshots.loc[snapshots["address"] == "a"].set_index("timestep")

    assert a_rows.loc[1, "sent_tx_count_so_far"] == 1
    assert a_rows.loc[2, "sent_tx_count_so_far"] == 1
    assert a_rows.loc[3, "sent_tx_count_so_far"] == 2
    assert a_rows.loc[2, "last_seen_timestep_so_far"] == 1
    assert a_rows.loc[3, "last_seen_timestep_so_far"] == 3


def test_causality_validator_accepts_valid_snapshots() -> None:
    keys = pd.DataFrame(
        {
            "address": ["a", "a", "a"],
            "timestep": [1, 2, 3],
        }
    )
    snapshots = build_causal_snapshots(keys, _send(), _receive())
    validate_causality(snapshots)


def test_self_loop_is_explicitly_preserved() -> None:
    send = pd.DataFrame(
        {
            "address": ["a"],
            "txId": ["tx1"],
            "timestep": [1],
        }
    )
    receive = pd.DataFrame(
        {
            "txId": ["tx1"],
            "address": ["a"],
            "timestep": [1],
        }
    )
    edges = build_temporal_address_edges(send, receive)
    assert len(edges) == 1
    assert bool(edges.loc[0, "is_self_loop"]) is True
