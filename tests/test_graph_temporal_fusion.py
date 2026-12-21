"""Tests for the T18 graph-temporal fusion head."""

from __future__ import annotations

import pytest
import torch

from src.models.graph_temporal_fusion import (
    GraphTemporalFusionError,
    GraphTemporalFusionHead,
)


def test_graph_temporal_fusion_returns_one_logit_per_row() -> None:
    """Require the frozen 32+64 dimensional fusion interface."""
    model = GraphTemporalFusionHead(
        graph_dim=32,
        temporal_dim=64,
        hidden_dim=64,
        dropout=0.20,
    )
    graph = torch.randn(5, 32)
    temporal = torch.randn(5, 64)

    logits = model(graph, temporal)

    assert logits.shape == (5,)
    assert bool(torch.isfinite(logits).all())


def test_graph_temporal_fusion_rejects_misaligned_batches() -> None:
    """Reject graph and temporal embeddings with different row counts."""
    model = GraphTemporalFusionHead()

    with pytest.raises(GraphTemporalFusionError):
        model(
            torch.randn(4, 32),
            torch.randn(5, 64),
        )
