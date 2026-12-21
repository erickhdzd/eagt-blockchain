"""Fusion head for the T18 strict-causal graph-temporal baseline."""

from __future__ import annotations

import torch
from torch import nn


class GraphTemporalFusionError(RuntimeError):
    """Raised when graph-temporal fusion inputs or dimensions are invalid."""


class GraphTemporalFusionHead(nn.Module):
    """Fuse causal graph and temporal embeddings for binary classification."""

    def __init__(
        self,
        *,
        graph_dim: int = 32,
        temporal_dim: int = 64,
        hidden_dim: int = 64,
        dropout: float = 0.20,
    ) -> None:
        """Initialize the frozen lightweight T18 fusion head."""
        super().__init__()
        if graph_dim <= 0 or temporal_dim <= 0 or hidden_dim <= 0:
            raise GraphTemporalFusionError("Fusion dimensions must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise GraphTemporalFusionError("Fusion dropout must lie in [0, 1).")

        self.graph_dim = graph_dim
        self.temporal_dim = temporal_dim
        self.projection = nn.Linear(
            graph_dim + temporal_dim,
            hidden_dim,
        )
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        graph_embeddings: torch.Tensor,
        temporal_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """Return one binary logit for each aligned observation."""
        self._validate_embeddings(
            graph_embeddings,
            temporal_embeddings,
        )
        fused = torch.cat(
            (graph_embeddings, temporal_embeddings),
            dim=1,
        )
        hidden = self.projection(fused)
        hidden = self.activation(hidden)
        hidden = self.dropout(hidden)
        logits: torch.Tensor = self.classifier(hidden)
        return logits.squeeze(-1)

    def _validate_embeddings(
        self,
        graph_embeddings: torch.Tensor,
        temporal_embeddings: torch.Tensor,
    ) -> None:
        """Validate branch embedding shapes before fusion."""
        if graph_embeddings.ndim != 2 or temporal_embeddings.ndim != 2:
            raise GraphTemporalFusionError(
                "Graph and temporal embeddings must be rank-two tensors."
            )
        if graph_embeddings.shape[0] != temporal_embeddings.shape[0]:
            raise GraphTemporalFusionError("Graph and temporal batch sizes must match.")
        if graph_embeddings.shape[1] != self.graph_dim:
            raise GraphTemporalFusionError("Unexpected graph embedding dimension.")
        if temporal_embeddings.shape[1] != self.temporal_dim:
            raise GraphTemporalFusionError("Unexpected temporal embedding dimension.")
