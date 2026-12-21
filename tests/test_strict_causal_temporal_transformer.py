"""Tests for the T17 strict-causal Temporal Transformer runner."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pandas as pd
import pytest

from src.training.strict_causal_temporal_transformer import (
    StrictCausalTemporalTransformerError,
    load_t16_gate,
    protocol_from_config,
    run_strict_causal_temporal_transformer,
    training_address_universe,
)


def frozen_sections() -> tuple[
    dict[str, object],
    dict[str, object],
    dict[str, object],
    dict[str, object],
]:
    """Return minimal mappings for the frozen T17 protocol."""
    temporal = {
        "train_cutoff": 30,
        "validation_selection_timestep": 34,
        "sequence_length": 16,
        "history_scope": "same_address",
        "history_policy": "snapshots_lte_prediction_time",
        "truncation": "most_recent",
        "padding": "left_zero",
        "current_state_included": True,
        "future_snapshot_backfill": False,
    }
    preprocessing = {
        "standardize": True,
        "fit_on": "unique_train_address_states_lte_t30",
        "preserve_padding_zero": True,
    }
    model = {
        "input_dim": 9,
        "d_model": 64,
        "num_heads": 4,
        "num_layers": 2,
        "dim_feedforward": 128,
        "dropout": 0.20,
        "activation": "gelu",
        "positional_embedding": "learned",
        "readout": "final_valid_token",
        "causal_attention": True,
        "loss": "weighted_bce",
        "optimizer": "adamw",
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "batch_size": 2048,
        "max_epochs": 100,
        "patience": 12,
        "min_delta": 0.0001,
        "gradient_clip_norm": 5.0,
        "device": "auto",
    }
    calibration = {
        "ece_bins": 15,
        "ece_binning": "equal_width",
    }
    return temporal, preprocessing, model, calibration


def test_protocol_freezes_t17_architecture_and_temporal_policy() -> None:
    """Require the exact Phase-B architecture and causal temporal settings."""
    temporal, preprocessing, model, calibration = frozen_sections()
    protocol = protocol_from_config(
        temporal,
        preprocessing,
        model,
        calibration,
    )
    assert protocol.train_cutoff == 30
    assert protocol.validation_selection_timestep == 34
    assert protocol.sequence_length == 16
    assert protocol.input_dim == 9
    assert protocol.d_model == 64
    assert protocol.num_heads == 4
    assert protocol.num_layers == 2
    assert protocol.dim_feedforward == 128
    assert protocol.dropout == 0.20


def test_protocol_rejects_temporal_scientific_drift() -> None:
    """Changing sequence length must fail closed before model training."""
    temporal, preprocessing, model, calibration = frozen_sections()
    temporal["sequence_length"] = 32
    with pytest.raises(
        StrictCausalTemporalTransformerError,
        match=r"temporal\.sequence_length",
    ):
        protocol_from_config(
            temporal,
            preprocessing,
            model,
            calibration,
        )


def test_t16_gate_requires_the_independent_unblocked_audit(
    tmp_path: Path,
) -> None:
    """T17 starts only from a passed, frozen, independently unblocked T16."""
    gate_path = tmp_path / "t16.json"
    gate_path.write_text(
        json.dumps(
            {
                "status": "PASSED",
                "scientific_freeze_ready": True,
                "t17_gate": "UNBLOCKED",
            }
        ),
        encoding="utf-8",
    )
    payload = load_t16_gate(gate_path)
    assert payload["t17_gate"] == "UNBLOCKED"

    gate_path.write_text(
        json.dumps(
            {
                "status": "PASSED",
                "scientific_freeze_ready": True,
                "t17_gate": "BLOCKED",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        StrictCausalTemporalTransformerError,
        match="has not unblocked T17",
    ):
        load_t16_gate(gate_path)


def test_train_address_universe_includes_unlabeled_train_context() -> None:
    """Scaling uses all Train-address states, not only supervised addresses."""
    modeling_index = pd.DataFrame(
        {
            "address": ["labeled", "unknown", "future", "too_late"],
            "timestep": [10, 20, 31, 31],
            "split": ["train", "train", "validation", "train"],
            "is_labeled": [1, 0, 1, 0],
        }
    )
    addresses = training_address_universe(
        modeling_index,
        train_cutoff=30,
    )
    assert addresses == {"labeled", "unknown"}


def test_public_runner_uses_project_relative_default_config() -> None:
    """Keep the canonical T17 default path project-root-relative."""
    signature = inspect.signature(run_strict_causal_temporal_transformer)
    default = signature.parameters["config_path"].default
    assert isinstance(default, Path)
    assert not default.is_absolute()
    assert default.as_posix() == "configs/experiments/strict_causal_temporal_transformer.yaml"
