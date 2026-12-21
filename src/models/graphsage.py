"""GraphSAGE model used by strict-causal graph experiments."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from importlib import import_module
from typing import Any

import torch
from torch import nn

SAGEConv: Any = import_module("torch_geometric.nn").SAGEConv


class GraphSAGEModelError(RuntimeError):
    """Raised when the GraphSAGE architecture is invalid."""


def _edge_chunks(
    edge_index: torch.Tensor,
    chunk_size: int,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield source and target indices in bounded contiguous edge chunks."""
    edge_count = edge_index.shape[1]
    for start in range(0, edge_count, chunk_size):
        stop = min(start + chunk_size, edge_count)
        yield edge_index[0, start:stop], edge_index[1, start:stop]


class _ChunkedMeanAggregation(torch.autograd.Function):
    """Exact chunked mean aggregation from source nodes into target nodes."""

    @staticmethod
    def forward(
        ctx: Any,
        source_hidden: torch.Tensor,
        edge_index: torch.Tensor,
        target_count: int,
        chunk_size: int,
    ) -> torch.Tensor:
        aggregated = source_hidden.new_zeros((target_count, source_hidden.shape[1]))
        degree = source_hidden.new_zeros((target_count,))
        for source_nodes, target_nodes in _edge_chunks(edge_index, chunk_size):
            aggregated.index_add_(
                0,
                target_nodes,
                source_hidden.index_select(0, source_nodes),
            )
            degree.index_add_(
                0,
                target_nodes,
                torch.ones(
                    target_nodes.shape[0],
                    dtype=source_hidden.dtype,
                    device=source_hidden.device,
                ),
            )

        degree = degree.clamp_min(1.0)
        ctx.save_for_backward(edge_index, degree)
        ctx.chunk_size = chunk_size
        ctx.source_count = source_hidden.shape[0]
        return aggregated / degree.unsqueeze(1)

    @staticmethod
    def backward(
        ctx: Any,
        *grad_outputs: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None, None]:
        if len(grad_outputs) != 1:
            raise GraphSAGEModelError(
                "Chunked mean aggregation expects exactly one output gradient."
            )
        grad_output = grad_outputs[0]
        edge_index, degree = ctx.saved_tensors
        chunk_size: int = ctx.chunk_size
        source_count: int = ctx.source_count
        grad_source = grad_output.new_zeros((source_count, grad_output.shape[1]))
        for source_nodes, target_nodes in _edge_chunks(edge_index, chunk_size):
            target_gradient = grad_output.index_select(0, target_nodes)
            target_degree = degree.index_select(0, target_nodes).unsqueeze(1)
            grad_source.index_add_(
                0,
                source_nodes,
                target_gradient / target_degree,
            )

        return grad_source, None, None, None


class GraphSAGEBinaryClassifier(nn.Module):
    """Homogeneous mean-aggregation GraphSAGE binary node classifier."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int],
        dropout: float,
        *,
        edge_chunk_size: int | None = None,
        output_dim: int = 1,
    ) -> None:
        super().__init__()
        dimensions_valid = (
            input_dim > 0 and bool(hidden_dims) and all(dim > 0 for dim in hidden_dims)
        )
        if not dimensions_valid:
            raise GraphSAGEModelError("GraphSAGE dimensions must be positive.")
        if dropout < 0.0 or dropout >= 1.0:
            raise GraphSAGEModelError("GraphSAGE dropout must lie in [0, 1).")
        if edge_chunk_size is not None and edge_chunk_size < 1:
            raise GraphSAGEModelError("GraphSAGE edge chunk size must be positive.")
        if output_dim < 1:
            raise GraphSAGEModelError("GraphSAGE output dimension must be positive.")

        self.edge_chunk_size = edge_chunk_size
        self.output_dim = output_dim
        self.convolutions = nn.ModuleList()
        previous_dim = input_dim
        for hidden_dim in hidden_dims:
            self.convolutions.append(
                SAGEConv(
                    previous_dim,
                    hidden_dim,
                    aggr="mean",
                )
            )
            previous_dim = hidden_dim

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(previous_dim, output_dim)

    @staticmethod
    def validate_convolution(convolution: nn.Module) -> None:
        """Validate assumptions shared by exact GraphSAGE execution paths."""
        if not isinstance(convolution, SAGEConv):
            raise GraphSAGEModelError("GraphSAGE convolution stack contains an unexpected module.")
        if convolution.project:
            raise GraphSAGEModelError("Chunked GraphSAGE does not support project=True.")
        if convolution.normalize:
            raise GraphSAGEModelError("Chunked GraphSAGE requires normalize=False.")
        if not convolution.root_weight:
            raise GraphSAGEModelError("Chunked GraphSAGE requires root_weight=True.")

    @staticmethod
    def finish_convolution(
        convolution: nn.Module,
        aggregated: torch.Tensor,
        root_hidden: torch.Tensor,
    ) -> torch.Tensor:
        """Apply the learned neighbor and root projections to exact aggregates."""
        neighbor_projection = convolution.get_submodule("lin_l")
        root_projection = convolution.get_submodule("lin_r")
        neighbor_output: torch.Tensor = neighbor_projection(aggregated)
        root_output: torch.Tensor = root_projection(root_hidden)
        return neighbor_output + root_output

    def _chunked_mean_convolution(
        self,
        convolution: nn.Module,
        hidden: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Apply exact homogeneous mean GraphSAGE using bounded edge chunks."""
        self.validate_convolution(convolution)
        chunk_size = self.edge_chunk_size
        if chunk_size is None:
            output: torch.Tensor = convolution(hidden, edge_index)
            return output

        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise GraphSAGEModelError("GraphSAGE edge_index must have shape [2, num_edges].")
        if edge_index.dtype != torch.long:
            raise GraphSAGEModelError("GraphSAGE edge_index must use torch.long.")
        aggregated = _ChunkedMeanAggregation.apply(
            hidden,
            edge_index,
            hidden.shape[0],
            chunk_size,
        )
        return self.finish_convolution(convolution, aggregated, hidden)

    def _targeted_mean_convolution(
        self,
        convolution: nn.Module,
        source_hidden: torch.Tensor,
        root_hidden: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Apply exact mean GraphSAGE only for the requested target roots."""
        self.validate_convolution(convolution)
        chunk_size = (
            max(int(edge_index.shape[1]), 1)
            if self.edge_chunk_size is None
            else self.edge_chunk_size
        )
        aggregated = _ChunkedMeanAggregation.apply(
            source_hidden,
            edge_index,
            root_hidden.shape[0],
            chunk_size,
        )
        return self.finish_convolution(convolution, aggregated, root_hidden)

    def forward_targeted_two_layer(
        self,
        features: torch.Tensor,
        layer1_edge_index: torch.Tensor,
        layer1_root_positions: torch.Tensor,
        layer2_edge_index: torch.Tensor,
        layer2_root_positions: torch.Tensor,
    ) -> torch.Tensor:
        """Return exact two-layer logits for one target without N2-only outputs."""
        if len(self.convolutions) != 2:
            raise GraphSAGEModelError(
                "Targeted GraphSAGE execution requires exactly two convolution layers."
            )
        layer1_roots = features.index_select(0, layer1_root_positions)
        hidden = self._targeted_mean_convolution(
            self.convolutions[0],
            features,
            layer1_roots,
            layer1_edge_index,
        )
        hidden = torch.relu(hidden)
        hidden = self.dropout(hidden)

        layer2_root = hidden.index_select(0, layer2_root_positions)
        hidden = self._targeted_mean_convolution(
            self.convolutions[1],
            hidden,
            layer2_root,
            layer2_edge_index,
        )
        hidden = torch.relu(hidden)
        hidden = self.dropout(hidden)
        logits: torch.Tensor = self.classifier(hidden)
        if self.output_dim == 1:
            return logits.squeeze(-1)
        return logits

    def forward(
        self,
        features: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Return logits for every graph node."""
        hidden = features
        for convolution in self.convolutions:
            hidden = self._chunked_mean_convolution(
                convolution,
                hidden,
                edge_index,
            )
            hidden = torch.relu(hidden)
            hidden = self.dropout(hidden)
        logits: torch.Tensor = self.classifier(hidden)
        if self.output_dim == 1:
            return logits.squeeze(-1)
        return logits
