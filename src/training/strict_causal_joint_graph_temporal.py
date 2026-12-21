"""Differentiable joint graph-temporal interface for the T18 baseline."""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

from src.models.graph_temporal_fusion import GraphTemporalFusionHead
from src.training.strict_causal_common import StrictCausalTrainingError

GRAPH_EMBEDDING_DIM = 32
TEMPORAL_EMBEDDING_DIM = 64
FUSION_EMBEDDING_DIM = 96


def _classifier_as_linear(
    model: nn.Module,
    *,
    branch_name: str,
    expected_in_features: int,
) -> nn.Linear:
    """Return and validate the public binary classifier of one T18 branch."""
    classifier = getattr(model, "classifier", None)

    if not isinstance(classifier, nn.Linear):
        raise StrictCausalTrainingError(
            f"{branch_name} branch must expose a public nn.Linear classifier."
        )
    if classifier.in_features != expected_in_features:
        raise StrictCausalTrainingError(
            f"{branch_name} classifier input dimension must be {expected_in_features}."
        )
    if classifier.out_features != 1:
        raise StrictCausalTrainingError(f"{branch_name} classifier must produce one binary logit.")

    return classifier


def convert_binary_branch_to_encoder(
    model: nn.Module,
    *,
    branch_name: str,
    expected_embedding_dim: int,
) -> nn.Module:
    """Convert a dedicated binary branch instance into a differentiable encoder.

    The operation modifies only the supplied model instance. It does not alter
    the frozen GraphSAGE or Temporal Transformer class implementations.
    """
    _classifier_as_linear(
        model,
        branch_name=branch_name,
        expected_in_features=expected_embedding_dim,
    )

    model.classifier = nn.Identity()
    return model


class JointGraphTemporalBinaryClassifier(nn.Module):
    """Jointly train graph, temporal, and fusion parameters for T18."""

    def __init__(
        self,
        graph_branch: nn.Module,
        temporal_branch: nn.Module,
        *,
        graph_dim: int = GRAPH_EMBEDDING_DIM,
        temporal_dim: int = TEMPORAL_EMBEDDING_DIM,
        fusion_hidden_dim: int = 64,
        dropout: float = 0.20,
    ) -> None:
        """Own dedicated branch instances and expose one binary prediction model."""
        super().__init__()

        if graph_dim != GRAPH_EMBEDDING_DIM:
            raise StrictCausalTrainingError("T18 graph embedding dimension is frozen to 32.")
        if temporal_dim != TEMPORAL_EMBEDDING_DIM:
            raise StrictCausalTrainingError("T18 temporal embedding dimension is frozen to 64.")
        if fusion_hidden_dim != 64:
            raise StrictCausalTrainingError("T18 fusion hidden dimension is frozen to 64.")
        if dropout != 0.20:
            raise StrictCausalTrainingError("T18 fusion dropout is frozen to 0.20.")

        self.graph_branch = convert_binary_branch_to_encoder(
            graph_branch,
            branch_name="Graph",
            expected_embedding_dim=graph_dim,
        )
        self.temporal_branch = convert_binary_branch_to_encoder(
            temporal_branch,
            branch_name="Temporal",
            expected_embedding_dim=temporal_dim,
        )
        self.fusion = GraphTemporalFusionHead(
            graph_dim=graph_dim,
            temporal_dim=temporal_dim,
            hidden_dim=fusion_hidden_dim,
            dropout=dropout,
        )

    def forward(
        self,
        graph_features: torch.Tensor,
        edge_index: torch.Tensor,
        graph_node_ids: torch.Tensor,
        temporal_values: torch.Tensor,
        temporal_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return logits while preserving gradients through both causal branches."""
        if graph_node_ids.ndim != 1:
            raise StrictCausalTrainingError("Graph node IDs must be one-dimensional.")
        if graph_node_ids.dtype != torch.long:
            raise StrictCausalTrainingError("Graph node IDs must use torch.long.")
        if graph_node_ids.numel() == 0:
            raise StrictCausalTrainingError("Joint graph-temporal batch cannot be empty.")

        graph_all = self.graph_branch(
            graph_features,
            edge_index,
        )
        if graph_all.ndim != 2:
            raise StrictCausalTrainingError("Graph encoder must return rank-two embeddings.")
        if graph_all.shape[1] != GRAPH_EMBEDDING_DIM:
            raise StrictCausalTrainingError("Graph encoder must return 32-D embeddings.")
        if torch.any(graph_node_ids < 0):
            raise StrictCausalTrainingError("Graph node IDs cannot be negative.")
        if torch.any(graph_node_ids >= graph_all.shape[0]):
            raise StrictCausalTrainingError("Graph node ID exceeds the causal graph node range.")

        graph_selected = graph_all.index_select(
            0,
            graph_node_ids,
        )

        temporal = self.temporal_branch(
            temporal_values,
            temporal_valid_mask,
        )
        if temporal.ndim != 2:
            raise StrictCausalTrainingError("Temporal encoder must return rank-two embeddings.")
        if temporal.shape[1] != TEMPORAL_EMBEDDING_DIM:
            raise StrictCausalTrainingError("Temporal encoder must return 64-D embeddings.")
        if graph_selected.shape[0] != temporal.shape[0]:
            raise StrictCausalTrainingError("Graph and temporal batch row counts differ.")

        logits = self.fusion(
            graph_selected,
            temporal,
        )

        if logits.ndim != 1:
            raise StrictCausalTrainingError(
                "T18 joint model must return one-dimensional binary logits."
            )
        if logits.shape[0] != graph_selected.shape[0]:
            raise StrictCausalTrainingError(
                "T18 joint logit count differs from the aligned batch size."
            )
        if not torch.isfinite(logits).all():
            raise StrictCausalTrainingError("T18 joint model produced non-finite logits.")

        return cast(torch.Tensor, logits)
