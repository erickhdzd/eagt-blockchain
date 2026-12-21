"""Tests for T18 epoch-level graph-temporal training infrastructure."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from src.training.strict_causal_graph_temporal_training import (
    JointGraphTemporalProtocol,
    JointGraphTemporalTrainingError,
    build_joint_graph_temporal_model,
    validate_protocol,
)


def test_frozen_t18_protocol_is_valid() -> None:
    """The canonical T18 protocol passes strict validation."""
    protocol = JointGraphTemporalProtocol()

    validate_protocol(protocol)

    assert protocol.input_dim == 9
    assert protocol.graph_hidden_dims == (64, 32)
    assert protocol.sequence_length == 16
    assert protocol.temporal_d_model == 64
    assert protocol.fusion_hidden_dim == 64
    assert protocol.candidate_learning_rates == (
        3.0e-4,
        1.0e-3,
    )


def test_t18_model_has_expected_branch_and_fusion_contract() -> None:
    """The real GraphSAGE and Temporal Transformer integrate differentiably."""
    model = build_joint_graph_temporal_model(JointGraphTemporalProtocol())

    assert isinstance(
        model.graph_branch.classifier,
        nn.Identity,
    )
    assert isinstance(
        model.temporal_branch.classifier,
        nn.Identity,
    )

    graph_features = torch.randn(
        6,
        9,
        dtype=torch.float32,
    )
    edge_index = torch.tensor(
        [
            [0, 1, 2, 3, 4],
            [1, 2, 3, 4, 5],
        ],
        dtype=torch.long,
    )
    graph_node_ids = torch.tensor(
        [0, 2, 5],
        dtype=torch.long,
    )

    temporal_values = torch.randn(
        3,
        16,
        9,
        dtype=torch.float32,
    )
    valid_mask = torch.ones(
        3,
        16,
        dtype=torch.bool,
    )

    logits = model(
        graph_features,
        edge_index,
        graph_node_ids,
        temporal_values,
        valid_mask,
    )

    assert logits.shape == (3,)
    assert torch.isfinite(logits).all()


def test_real_t18_backward_reaches_all_components() -> None:
    """Actual T18 branches and fusion all receive gradients."""
    torch.manual_seed(42)

    model = build_joint_graph_temporal_model(JointGraphTemporalProtocol())

    graph_features = torch.randn(
        5,
        9,
        dtype=torch.float32,
    )
    edge_index = torch.tensor(
        [
            [0, 1, 2, 3],
            [1, 2, 3, 4],
        ],
        dtype=torch.long,
    )
    graph_node_ids = torch.tensor(
        [0, 2, 4],
        dtype=torch.long,
    )
    temporal_values = torch.randn(
        3,
        16,
        9,
        dtype=torch.float32,
    )
    valid_mask = torch.ones(
        3,
        16,
        dtype=torch.bool,
    )

    logits = model(
        graph_features,
        edge_index,
        graph_node_ids,
        temporal_values,
        valid_mask,
    )
    loss = logits.square().mean()
    loss.backward()

    graph_gradients = [
        parameter.grad for parameter in model.graph_branch.parameters() if parameter.requires_grad
    ]
    temporal_gradients = [
        parameter.grad
        for parameter in model.temporal_branch.parameters()
        if parameter.requires_grad
    ]
    fusion_gradients = [
        parameter.grad for parameter in model.fusion.parameters() if parameter.requires_grad
    ]

    assert graph_gradients
    assert temporal_gradients
    assert fusion_gradients

    assert all(gradient is not None for gradient in graph_gradients)
    assert all(gradient is not None for gradient in temporal_gradients)
    assert all(gradient is not None for gradient in fusion_gradients)


def test_protocol_rejects_changed_learning_rate_search() -> None:
    """The validation-only LR candidate set is scientifically frozen."""
    protocol = JointGraphTemporalProtocol(
        candidate_learning_rates=(
            1.0e-4,
            1.0e-3,
        )
    )

    with pytest.raises(
        JointGraphTemporalTrainingError,
        match="candidate learning rates",
    ):
        validate_protocol(protocol)


def test_protocol_rejects_noncausal_predictor_dimension() -> None:
    """T18 cannot silently return to the original noncausal actor features."""
    protocol = JointGraphTemporalProtocol(
        input_dim=55,
    )

    with pytest.raises(
        JointGraphTemporalTrainingError,
        match="exactly nine",
    ):
        validate_protocol(protocol)
