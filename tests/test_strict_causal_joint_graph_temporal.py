"""Tests for the differentiable T18 joint graph-temporal interface."""

from __future__ import annotations

import torch
from torch import nn

from src.training.strict_causal_joint_graph_temporal import (
    JointGraphTemporalBinaryClassifier,
)


class _ToyGraphBranch(nn.Module):
    """Small graph branch with the same public classifier contract as GraphSAGE."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(3, 32)
        self.classifier = nn.Linear(32, 1)

    def forward(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        del edge_index
        hidden = torch.relu(self.encoder(features))
        logits = self.classifier(hidden)
        return torch.as_tensor(logits).squeeze(-1)


class _ToyTemporalBranch(nn.Module):
    """Small temporal branch with the same public classifier contract as T17."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(3, 64)
        self.classifier = nn.Linear(64, 1)

    def forward(
        self,
        values: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        del valid_mask
        current = values[:, -1, :]
        hidden = torch.relu(self.encoder(current))
        logits = self.classifier(hidden)
        return torch.as_tensor(logits).squeeze(-1)


def _joint_model() -> JointGraphTemporalBinaryClassifier:
    """Build one deterministic lightweight joint model."""
    torch.manual_seed(42)
    return JointGraphTemporalBinaryClassifier(
        _ToyGraphBranch(),
        _ToyTemporalBranch(),
    )


def test_joint_forward_returns_one_logit_per_aligned_observation() -> None:
    """Joint inference preserves the requested graph-node/temporal row alignment."""
    model = _joint_model()

    graph_features = torch.randn(5, 3)
    edge_index = torch.empty(
        (2, 0),
        dtype=torch.long,
    )
    graph_node_ids = torch.tensor(
        [4, 1, 3],
        dtype=torch.long,
    )
    temporal_values = torch.randn(3, 4, 3)
    temporal_valid_mask = torch.ones(
        (3, 4),
        dtype=torch.bool,
    )

    logits = model(
        graph_features,
        edge_index,
        graph_node_ids,
        temporal_values,
        temporal_valid_mask,
    )

    assert logits.shape == (3,)
    assert torch.isfinite(logits).all()


def test_branch_binary_classifiers_are_replaced_by_identity() -> None:
    """Dedicated T18 branches expose differentiable embeddings instead of logits."""
    model = _joint_model()

    assert isinstance(
        model.graph_branch.classifier,
        nn.Identity,
    )
    assert isinstance(
        model.temporal_branch.classifier,
        nn.Identity,
    )


def test_graph_node_order_controls_fusion_row_order() -> None:
    """Changing selected graph-node order changes aligned fusion inputs."""
    model = _joint_model()
    model.eval()

    graph_features = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    edge_index = torch.empty(
        (2, 0),
        dtype=torch.long,
    )
    temporal_values = torch.ones(2, 4, 3)
    temporal_valid_mask = torch.ones(
        (2, 4),
        dtype=torch.bool,
    )

    first = model(
        graph_features,
        edge_index,
        torch.tensor([0, 1], dtype=torch.long),
        temporal_values,
        temporal_valid_mask,
    )
    second = model(
        graph_features,
        edge_index,
        torch.tensor([1, 0], dtype=torch.long),
        temporal_values,
        temporal_valid_mask,
    )

    assert not torch.equal(first, second)
