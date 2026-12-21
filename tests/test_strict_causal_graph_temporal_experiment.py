"""Tests for the frozen T18 experiment contract."""

from __future__ import annotations

import pytest

from src.training.strict_causal_graph_temporal_experiment import (
    StrictCausalGraphTemporalExperimentError,
    protocol_from_config,
)


def _sections() -> tuple[
    dict[str, object],
    dict[str, object],
    dict[str, object],
    dict[str, object],
    dict[str, object],
]:
    graph: dict[str, object] = {
        "train_cutoff": 30,
        "add_reverse_edges": True,
        "include_self_loops": True,
    }
    temporal: dict[str, object] = {
        "sequence_length": 16,
        "history_scope": "same_address",
        "history_policy": "snapshots_lte_prediction_time",
        "truncation": "most_recent",
        "padding": "left_zero",
        "current_state_included": True,
        "future_snapshot_backfill": False,
    }
    preprocessing: dict[str, object] = {
        "standardize": True,
        "fit_on": "unique_train_address_states_lte_t30",
        "preserve_padding_zero": True,
    }
    model: dict[str, object] = {
        "input_dim": 9,
        "graph_hidden_dims": [64, 32],
        "graph_dropout": 0.20,
        "temporal_d_model": 64,
        "temporal_num_heads": 4,
        "temporal_num_layers": 2,
        "temporal_dim_feedforward": 128,
        "temporal_dropout": 0.20,
        "fusion_hidden_dim": 64,
        "fusion_dropout": 0.20,
        "batch_size": 2048,
        "optimizer": "adamw",
        "loss": "weighted_bce",
        "candidate_learning_rates": [
            0.0003,
            0.001,
        ],
        "weight_decay": 0.0001,
        "max_epochs": 100,
        "patience": 12,
        "min_delta": 0.0001,
        "gradient_clip_norm": 5.0,
        "device": "auto",
    }
    calibration: dict[str, object] = {
        "ece_bins": 15,
        "ece_binning": "equal_width",
    }

    return (
        graph,
        temporal,
        preprocessing,
        model,
        calibration,
    )


def test_protocol_from_config_matches_frozen_t18() -> None:
    (
        graph,
        temporal,
        preprocessing,
        model,
        calibration,
    ) = _sections()

    protocol, ece_bins, device = protocol_from_config(
        graph,
        temporal,
        preprocessing,
        model,
        calibration,
    )

    assert protocol.input_dim == 9
    assert protocol.graph_hidden_dims == (
        64,
        32,
    )
    assert protocol.sequence_length == 16
    assert protocol.candidate_learning_rates == (
        3.0e-4,
        1.0e-3,
    )
    assert protocol.include_self_loops
    assert ece_bins == 15
    assert device == "auto"


def test_protocol_rejects_nonfrozen_learning_rates() -> None:
    (
        graph,
        temporal,
        preprocessing,
        model,
        calibration,
    ) = _sections()

    model["candidate_learning_rates"] = [0.001]

    with pytest.raises(
        StrictCausalGraphTemporalExperimentError,
        match="candidate_learning_rates",
    ):
        protocol_from_config(
            graph,
            temporal,
            preprocessing,
            model,
            calibration,
        )
