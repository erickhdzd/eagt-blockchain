"""Tests for the T14 GraphSAGE architecture."""

from __future__ import annotations

import torch

from src.models.graphsage import GraphSAGEBinaryClassifier


def test_graphsage_forward_shape() -> None:
    """GraphSAGE returns one logit for every node."""
    model = GraphSAGEBinaryClassifier(
        input_dim=9,
        hidden_dims=[8, 4],
        dropout=0.0,
    )
    features = torch.zeros((3, 9), dtype=torch.float32)
    edge_index = torch.tensor(
        [[0, 1, 2, 1], [1, 0, 1, 2]],
        dtype=torch.long,
    )
    logits = model(features, edge_index)
    assert logits.shape == (3,)
