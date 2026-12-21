"""Tests for shared T18 differentiable timestep training primitives."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from src.training.joint_graph_temporal_training_common import (
    predict_joint_causal_timestep,
    train_joint_causal_timestep,
)
from src.training.strict_causal_common import StrictCausalTrainingError
from src.training.strict_causal_joint_graph_temporal import (
    JointGraphTemporalBinaryClassifier,
)
from src.training.strict_causal_temporal_common import TemporalSequenceBatch


class _ToyGraphBranch(nn.Module):
    """Minimal differentiable graph branch with a 32-D public classifier input."""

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
        logits: torch.Tensor = self.classifier(hidden)
        return logits.squeeze(-1)


class _ToyTemporalBranch(nn.Module):
    """Minimal differentiable temporal branch with a 64-D classifier input."""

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
        hidden = torch.relu(self.encoder(values[:, -1, :]))
        logits: torch.Tensor = self.classifier(hidden)
        return logits.squeeze(-1)


def _model() -> JointGraphTemporalBinaryClassifier:
    """Create one deterministic lightweight T18-compatible model."""
    torch.manual_seed(42)
    return JointGraphTemporalBinaryClassifier(
        _ToyGraphBranch(),
        _ToyTemporalBranch(),
    )


def _temporal_batch(count: int) -> TemporalSequenceBatch:
    """Create deterministic valid temporal observations."""
    generator = np.random.default_rng(42)
    return TemporalSequenceBatch(
        values=generator.normal(size=(count, 4, 3)).astype(np.float32),
        valid_mask=np.ones(
            (count, 4),
            dtype=np.bool_,
        ),
    )


def _parameter(
    module: nn.Module,
    name: str,
) -> nn.Parameter:
    """Return one named parameter through the public PyTorch module API."""
    parameters = dict(module.named_parameters())
    parameter = parameters.get(name)
    if parameter is None:
        raise AssertionError(f"Expected parameter {name!r} is missing.")
    return parameter


def test_microbatched_timestep_updates_all_three_components() -> None:
    """One timestep update changes graph, temporal, and fusion parameters."""
    model = _model()
    model.train()

    graph_before = (
        _parameter(
            model.graph_branch,
            "encoder.weight",
        )
        .detach()
        .clone()
    )
    temporal_before = (
        _parameter(
            model.temporal_branch,
            "encoder.weight",
        )
        .detach()
        .clone()
    )
    fusion_before = (
        _parameter(
            model.fusion,
            "projection.weight",
        )
        .detach()
        .clone()
    )

    generator = np.random.default_rng(7)
    graph_features = generator.normal(size=(6, 3)).astype(np.float32)
    node_ids = np.asarray(
        [0, 2, 3, 5, 1],
        dtype=np.int64,
    )
    targets = np.asarray(
        [0, 1, 0, 1, 0],
        dtype=np.int64,
    )

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1.0e-3,
        weight_decay=0.0,
    )

    loss = train_joint_causal_timestep(
        model,
        graph_features=graph_features,
        edge_index=torch.empty(
            (2, 0),
            dtype=torch.long,
        ),
        graph_node_ids=node_ids,
        temporal_batch=_temporal_batch(5),
        targets=targets,
        criterion=criterion,
        optimizer=optimizer,
        batch_size=2,
        gradient_clip_norm=5.0,
        device=torch.device("cpu"),
    )

    assert np.isfinite(loss)
    assert not torch.equal(
        graph_before,
        _parameter(
            model.graph_branch,
            "encoder.weight",
        ),
    )
    assert not torch.equal(
        temporal_before,
        _parameter(
            model.temporal_branch,
            "encoder.weight",
        ),
    )
    assert not torch.equal(
        fusion_before,
        _parameter(
            model.fusion,
            "projection.weight",
        ),
    )


def test_prediction_preserves_observation_count_and_probability_range() -> None:
    """Causal timestep inference returns one valid probability per observation."""
    model = _model()
    generator = np.random.default_rng(11)

    scores, elapsed = predict_joint_causal_timestep(
        model,
        graph_features=generator.normal(size=(5, 3)).astype(np.float32),
        edge_index=torch.empty(
            (2, 0),
            dtype=torch.long,
        ),
        graph_node_ids=np.asarray(
            [4, 0, 3],
            dtype=np.int64,
        ),
        temporal_batch=_temporal_batch(3),
        batch_size=2,
        device=torch.device("cpu"),
    )

    assert scores.shape == (3,)
    assert np.isfinite(scores).all()
    assert np.all(scores >= 0.0)
    assert np.all(scores <= 1.0)
    assert elapsed >= 0.0


def test_misaligned_graph_temporal_counts_are_rejected() -> None:
    """Training fails closed when structural and temporal rows do not align."""
    model = _model()
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1.0e-3,
    )

    with pytest.raises(
        StrictCausalTrainingError,
        match="Temporal and graph observation counts differ",
    ):
        train_joint_causal_timestep(
            model,
            graph_features=np.zeros(
                (4, 3),
                dtype=np.float32,
            ),
            edge_index=torch.empty(
                (2, 0),
                dtype=torch.long,
            ),
            graph_node_ids=np.asarray(
                [0, 1, 2],
                dtype=np.int64,
            ),
            temporal_batch=_temporal_batch(2),
            targets=np.asarray(
                [0, 1, 0],
                dtype=np.int64,
            ),
            criterion=criterion,
            optimizer=optimizer,
            batch_size=2,
            gradient_clip_norm=5.0,
            device=torch.device("cpu"),
        )
