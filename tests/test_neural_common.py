"""Tests for reusable neural baseline utilities."""

from __future__ import annotations

import numpy as np
import torch

from src.training.neural_common import (
    BinaryFocalLoss,
    TabularMLP,
    class_positive_weight,
    parameter_count,
    resolve_torch_device,
)


def test_tabular_mlp_forward_shape() -> None:
    """MLP returns one logit per row."""
    model = TabularMLP(
        input_dim=9,
        hidden_dims=[16, 8],
        dropout=0.1,
    )
    features = torch.zeros((5, 9), dtype=torch.float32)
    logits = model(features)
    assert logits.shape == (5,)


def test_positive_weight_is_negative_positive_ratio() -> None:
    """Weighted BCE ratio uses Train labels only."""
    targets = np.array([0, 0, 0, 1], dtype=np.int8)
    assert class_positive_weight(targets) == 3.0


def test_focal_loss_is_finite() -> None:
    """Focal loss remains finite for ordinary logits."""
    loss_fn = BinaryFocalLoss()
    logits = torch.tensor([-1.0, 1.0], dtype=torch.float32)
    targets = torch.tensor([0.0, 1.0], dtype=torch.float32)
    loss = loss_fn(logits, targets)
    assert torch.isfinite(loss)


def test_parameter_count_is_positive() -> None:
    """Trainable parameter counter returns a positive integer."""
    model = TabularMLP(
        input_dim=9,
        hidden_dims=[8],
        dropout=0.0,
    )
    assert parameter_count(model) > 0


def test_cpu_device_resolution() -> None:
    """Explicit CPU selection remains available on every machine."""
    assert resolve_torch_device("cpu").type == "cpu"
