"""Lightweight causal Temporal Transformer for strict-causal actor states."""

from __future__ import annotations

import torch
from torch import nn


class TemporalTransformerBinaryClassifier(nn.Module):
    """Encode one address history and return a malicious-class logit."""

    def __init__(
        self,
        *,
        input_dim: int,
        sequence_length: int,
        d_model: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.20,
    ) -> None:
        """Initialize the frozen T17 lightweight architecture."""
        super().__init__()
        if input_dim <= 0 or sequence_length <= 0:
            raise ValueError("Input dimension and sequence length must be positive.")
        if d_model <= 0 or d_model % num_heads != 0:
            raise ValueError("d_model must be positive and divisible by num_heads.")
        if num_layers <= 0 or dim_feedforward <= 0:
            raise ValueError("Transformer depth and feed-forward width must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1).")

        self.sequence_length = sequence_length
        self.num_heads = num_heads
        self.input_projection = nn.Linear(input_dim, d_model)
        self.position_embedding = nn.Parameter(torch.zeros(1, sequence_length, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize learned positional embeddings deterministically by module seed."""
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)

    def forward(
        self,
        sequences: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return one logit per sequence using only causal self-attention."""
        if sequences.ndim != 3:
            raise ValueError("sequences must have shape [B, L, F].")
        if valid_mask.ndim != 2:
            raise ValueError("valid_mask must have shape [B, L].")
        if sequences.shape[:2] != valid_mask.shape:
            raise ValueError("Sequence and validity-mask dimensions disagree.")
        if sequences.shape[1] != self.sequence_length:
            raise ValueError("Unexpected temporal sequence length.")
        if valid_mask.dtype != torch.bool:
            raise ValueError("valid_mask must be Boolean.")
        if not bool(valid_mask[:, -1].all()):
            raise ValueError("Each sequence must end in a valid current token.")

        hidden = self.input_projection(sequences)
        hidden = hidden + self.position_embedding

        attention_mask = self._attention_mask(valid_mask)
        encoded = self.encoder(
            hidden,
            mask=attention_mask,
        )
        current_state = encoded[:, -1, :]
        logits: torch.Tensor = self.classifier(self.dropout(current_state))
        return logits.squeeze(-1)

    def _attention_mask(self, valid_mask: torch.Tensor) -> torch.Tensor:
        """Build a causal per-sample mask without fully masked query rows."""
        batch_size, length = valid_mask.shape
        causal_blocked = torch.triu(
            torch.ones(
                (length, length),
                dtype=torch.bool,
                device=valid_mask.device,
            ),
            diagonal=1,
        )
        invalid_keys = (
            (~valid_mask)
            .unsqueeze(1)
            .expand(
                batch_size,
                length,
                length,
            )
        )
        blocked = causal_blocked.unsqueeze(0) | invalid_keys

        padded_queries = (~valid_mask).unsqueeze(2)
        diagonal = torch.eye(
            length,
            dtype=torch.bool,
            device=valid_mask.device,
        ).unsqueeze(0)
        padded_self = padded_queries & diagonal
        blocked = blocked & ~padded_self

        return blocked.repeat_interleave(self.num_heads, dim=0)
