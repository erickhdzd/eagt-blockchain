"""Tests for strict causal representation audit."""

from __future__ import annotations

import pandas as pd
import pytest

from src.audit.strict_causal_audit import (
    StrictCausalAuditError,
    validate_snapshot_semantics,
    validate_static_equivalence,
)


def _valid_snapshots() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "address": ["a", "a", "b"],
            "timestep": [1, 2, 2],
            "sent_tx_count_so_far": [1, 2, 0],
            "received_tx_count_so_far": [0, 1, 1],
            "incident_tx_count_so_far": [1, 3, 1],
            "unique_sent_tx_count_so_far": [1, 2, 0],
            "unique_received_tx_count_so_far": [0, 1, 1],
            "active_timesteps_so_far": [1, 2, 1],
            "first_seen_timestep": [1, 1, 2],
            "last_seen_timestep_so_far": [1, 2, 2],
            "lifetime_timesteps_so_far": [1, 2, 1],
        }
    )


def test_snapshot_semantics_accept_valid_frame() -> None:
    """Valid cumulative causal snapshots pass."""
    result = validate_snapshot_semantics(_valid_snapshots())
    assert result["incident_identity_mismatches"] == 0
    assert result["lifetime_identity_mismatches"] == 0
    assert result["non_monotonic_total"] == 0


def test_snapshot_semantics_reject_future_last_seen() -> None:
    """Future last-seen values fail closed."""
    frame = _valid_snapshots()
    frame.loc[0, "last_seen_timestep_so_far"] = 2
    with pytest.raises(StrictCausalAuditError, match="Future last-seen"):
        validate_snapshot_semantics(frame)


def test_snapshot_semantics_reject_incident_identity_error() -> None:
    """Incident count must equal sent plus received."""
    frame = _valid_snapshots()
    frame.loc[1, "incident_tx_count_so_far"] = 99
    with pytest.raises(StrictCausalAuditError, match="Incident-count identity"):
        validate_snapshot_semantics(frame)


def test_static_equivalence_accepts_multiset_match() -> None:
    """Static and reconstructed pair multiplicities must match exactly."""
    temporal = pd.DataFrame(
        {
            "source": ["a", "a", "b"],
            "target": ["b", "b", "c"],
            "txId": ["t1", "t2", "t3"],
            "timestep": [1, 2, 2],
            "is_self_loop": [False, False, False],
        }
    )
    static = pd.DataFrame(
        {
            "source": ["a", "b", "a"],
            "target": ["b", "c", "b"],
        }
    )
    result = validate_static_equivalence(temporal, static)
    assert result["mismatched_pair_multiplicities"] == 0


def test_static_equivalence_rejects_same_row_count_different_pairs() -> None:
    """Equal row counts alone are not sufficient."""
    temporal = pd.DataFrame(
        {
            "source": ["a", "b"],
            "target": ["b", "c"],
            "txId": ["t1", "t2"],
            "timestep": [1, 2],
            "is_self_loop": [False, False],
        }
    )
    static = pd.DataFrame(
        {
            "source": ["a", "x"],
            "target": ["b", "y"],
        }
    )
    with pytest.raises(StrictCausalAuditError, match="not multiset-equivalent"):
        validate_static_equivalence(temporal, static)
