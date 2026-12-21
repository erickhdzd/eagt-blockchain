"""HGT model for the T16 strict-causal heterogeneous structural baseline."""

from __future__ import annotations

from typing import Final

import torch
from torch import nn

from src.models._pyg_compat import HGTConv

NodeType = str
EdgeType = tuple[str, str, str]

NODE_TYPES: Final[tuple[str, ...]] = ("address", "transaction")
EDGE_TYPES: Final[tuple[EdgeType, ...]] = (
    ("address", "sends", "transaction"),
    ("transaction", "sent_by", "address"),
    ("transaction", "pays", "address"),
    ("address", "receives_from", "transaction"),
)


class HGTModelError(RuntimeError):
    """Raised when the frozen HGT architecture is invalid."""


class HGTBinaryClassifier(nn.Module):
    """Two-type HGT that emits binary logits only for address nodes."""

    def __init__(
        self,
        *,
        address_input_dim: int,
        transaction_input_dim: int,
        hidden_channels: int,
        num_heads: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        dimensions = (
            address_input_dim,
            transaction_input_dim,
            hidden_channels,
            num_heads,
            num_layers,
        )
        if any(value < 1 for value in dimensions):
            raise HGTModelError("HGT dimensions must be positive.")
        if hidden_channels % num_heads != 0:
            raise HGTModelError("hidden_channels must be divisible by num_heads.")
        if not 0.0 <= dropout < 1.0:
            raise HGTModelError("HGT dropout must lie in [0, 1).")

        self.projections = nn.ModuleDict(
            {
                "address": nn.Linear(
                    address_input_dim,
                    hidden_channels,
                ),
                "transaction": nn.Linear(
                    transaction_input_dim,
                    hidden_channels,
                ),
            }
        )
        metadata = (list(NODE_TYPES), list(EDGE_TYPES))
        self.convolutions = nn.ModuleList(
            HGTConv(
                hidden_channels,
                hidden_channels,
                metadata,
                heads=num_heads,
            )
            for _ in range(num_layers)
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_channels, 1)

    def forward(
        self,
        x_dict: dict[NodeType, torch.Tensor],
        edge_index_dict: dict[EdgeType, torch.Tensor],
    ) -> torch.Tensor:
        """Return one binary logit for every address node."""
        hidden = {
            node_type: torch.relu(self.projections[node_type](features))
            for node_type, features in x_dict.items()
        }
        for convolution in self.convolutions:
            updated = convolution(hidden, edge_index_dict)
            hidden = {
                node_type: self.dropout(torch.relu(features))
                for node_type, features in updated.items()
            }
        address_hidden = hidden.get("address")
        if address_hidden is None:
            raise HGTModelError("HGT forward pass did not return address embeddings.")
        logits: torch.Tensor = self.classifier(address_hidden)
        return logits.squeeze(-1)
