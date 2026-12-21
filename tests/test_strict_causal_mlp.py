"""Tests for the T13 strict-causal MLP runner."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.training import strict_causal_mlp

PREDICTORS = [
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


def _frame(offset: float) -> pd.DataFrame:
    """Create a tiny nine-feature frame."""
    values = np.arange(18, dtype=float).reshape(2, 9) + offset
    return pd.DataFrame(values, columns=PREDICTORS)


def test_string_list_validation() -> None:
    """Predictor schema is preserved exactly."""
    assert (
        strict_causal_mlp.as_string_list(
            PREDICTORS,
            label="predictors",
        )
        == PREDICTORS
    )


def test_int_list_validation() -> None:
    """Frozen seed order is preserved exactly."""
    seeds = [42, 123, 2026, 2027, 2028]
    assert (
        strict_causal_mlp.as_int_list(
            seeds,
            label="seeds",
        )
        == seeds
    )


def test_scaler_is_fit_on_train_only() -> None:
    """Train standardization is centered without refitting future splits."""
    frames = {
        "train": _frame(0.0),
        "validation": _frame(100.0),
        "test_near": _frame(200.0),
        "test_far": _frame(300.0),
    }
    _, arrays = strict_causal_mlp.scaled_arrays(frames, PREDICTORS)
    assert np.allclose(
        arrays["train"].mean(axis=0),
        np.zeros(9),
        atol=1.0e-6,
    )
    assert not np.allclose(
        arrays["validation"].mean(axis=0),
        np.zeros(9),
        atol=1.0e-6,
    )
