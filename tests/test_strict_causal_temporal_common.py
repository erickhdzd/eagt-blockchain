"""Tests for strict-causal temporal sequence construction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.training.strict_causal_temporal_common import (
    CausalSequenceIndex,
    fit_sequence_standardization,
    standardize_sequence_batch,
)

PREDICTORS = tuple(f"f{index}" for index in range(9))


def snapshot_fixture() -> pd.DataFrame:
    """Create deterministic histories for two addresses."""
    rows: list[dict[str, object]] = []
    for address, timesteps in (("a", (1, 3, 5)), ("b", (2, 4))):
        for timestep in timesteps:
            row: dict[str, object] = {
                "address": address,
                "timestep": timestep,
            }
            for feature_index, name in enumerate(PREDICTORS):
                row[name] = float(timestep + feature_index + 1)
            rows.append(row)
    return pd.DataFrame(rows)


def test_sequence_at_never_uses_future_state() -> None:
    """T17 history at T3 must not contain the address state from T5."""
    index = CausalSequenceIndex(
        snapshot_fixture(),
        PREDICTORS,
    )
    sequence, valid = index.sequence_at("a", 3, sequence_length=4)
    assert valid.tolist() == [False, False, True, True]
    assert sequence[-1, 0] == 4.0
    assert 6.0 not in sequence[:, 0]


def test_sequence_window_keeps_most_recent_states() -> None:
    """A short sequence keeps the newest causal states only."""
    index = CausalSequenceIndex(
        snapshot_fixture(),
        PREDICTORS,
    )
    sequence, valid = index.sequence_at("a", 5, sequence_length=2)
    assert valid.tolist() == [True, True]
    assert sequence[:, 0].tolist() == [4.0, 6.0]


def test_batch_ends_every_observation_at_current_state() -> None:
    """Every observation sequence ends at its latest state <= prediction time."""
    index = CausalSequenceIndex(
        snapshot_fixture(),
        PREDICTORS,
    )
    observations = pd.DataFrame(
        {
            "address": ["a", "b"],
            "timestep": [3, 4],
        }
    )
    batch = index.batch_for_frame(observations, sequence_length=4)
    assert batch.valid_mask[:, -1].all()
    assert batch.values[0, -1, 0] == 4.0
    assert batch.values[1, -1, 0] == 5.0


def test_standardization_keeps_left_padding_exactly_zero() -> None:
    """Train-fitted scaling must not turn padding into artificial observations."""
    snapshots = snapshot_fixture()
    index = CausalSequenceIndex(
        snapshots,
        PREDICTORS,
    )
    observations = pd.DataFrame({"address": ["a"], "timestep": [3]})
    batch = index.batch_for_frame(observations, sequence_length=4)
    mean, scale = fit_sequence_standardization(
        snapshots,
        {"a", "b"},
        PREDICTORS,
        train_cutoff=4,
    )
    transformed = standardize_sequence_batch(
        batch,
        mean,
        scale,
    )
    assert np.all(transformed.values[~transformed.valid_mask] == 0.0)
    assert np.isfinite(transformed.values).all()
