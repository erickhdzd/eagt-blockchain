"""Protocol tests for the T16 strict-causal HGT runner."""

from __future__ import annotations

import pytest

from src.training.strict_causal_hgt import (
    StrictCausalHGTError,
    protocol_from_config,
)


def test_protocol_accepts_frozen_t16_shape() -> None:
    """The frozen HGT topology uses T30/T34, 32 channels, two heads/layers."""
    protocol = protocol_from_config(
        {
            "train_cutoff": 30,
            "validation_selection_timestep": 34,
            "add_reverse_relations": True,
            "include_self_loops": False,
            "transaction_feature_policy": "constant_one",
        },
        {
            "hidden_channels": 32,
            "num_heads": 2,
            "num_layers": 2,
            "dropout": 0.2,
            "loss": "weighted_bce",
            "optimizer": "adamw",
        },
        {"ece_bins": 15},
    )
    assert protocol.hidden_channels == 32
    assert protocol.validation_timestep == 34


def test_protocol_rejects_transaction_predictor_change() -> None:
    """Raw or learned transaction input features are outside T16 v1."""
    with pytest.raises(
        StrictCausalHGTError,
        match="transaction features",
    ):
        protocol_from_config(
            {
                "train_cutoff": 30,
                "validation_selection_timestep": 34,
                "add_reverse_relations": True,
                "include_self_loops": False,
                "transaction_feature_policy": "raw_features",
            },
            {
                "hidden_channels": 32,
                "num_heads": 2,
                "num_layers": 2,
                "dropout": 0.2,
                "loss": "weighted_bce",
                "optimizer": "adamw",
            },
            {"ece_bins": 15},
        )
