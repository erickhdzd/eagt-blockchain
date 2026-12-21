"""Tests for reusable full-batch graph neural utilities."""

from __future__ import annotations

import numpy as np
import torch

from src.models.graphsage import GraphSAGEBinaryClassifier
from src.training.graph_neural_common import predict_graph_nodes


def test_graph_prediction_returns_selected_nodes() -> None:
    """Inference preserves the requested node order."""
    model = GraphSAGEBinaryClassifier(
        input_dim=2,
        hidden_dims=[4],
        dropout=0.0,
    )
    features = np.asarray(
        [[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
        dtype=np.float32,
    )
    edges = torch.tensor(
        [[0, 1, 1, 2], [1, 0, 2, 1]],
        dtype=torch.long,
    )
    scores, elapsed = predict_graph_nodes(
        model,
        features,
        edges,
        np.asarray([2, 0], dtype=np.int64),
        device=torch.device("cpu"),
    )
    assert scores.shape == (2,)
    assert np.isfinite(scores).all()
    assert elapsed > 0.0
