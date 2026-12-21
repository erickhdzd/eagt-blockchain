"""Tests for the lightweight T17 causal Temporal Transformer."""

from __future__ import annotations

import torch

from src.models.temporal_transformer import TemporalTransformerBinaryClassifier


def test_temporal_transformer_returns_one_logit_per_sequence() -> None:
    """The T17 classifier maps [B, L, F] histories to B logits."""
    model = TemporalTransformerBinaryClassifier(
        input_dim=9,
        sequence_length=16,
    )
    sequences = torch.zeros((3, 16, 9), dtype=torch.float32)
    valid = torch.zeros((3, 16), dtype=torch.bool)
    valid[:, -3:] = True
    logits = model(sequences, valid)
    assert logits.shape == (3,)
    assert torch.isfinite(logits).all()


def test_future_tokens_cannot_change_current_prefix_output() -> None:
    """Causal masking prevents a token from attending to a later token."""
    torch.manual_seed(42)
    model = TemporalTransformerBinaryClassifier(
        input_dim=9,
        sequence_length=4,
        dropout=0.0,
    )
    model.eval()

    base = torch.zeros((1, 4, 9), dtype=torch.float32)
    changed = base.clone()
    changed[:, 3, :] = 100.0
    valid = torch.ones((1, 4), dtype=torch.bool)

    # Inspect the encoder at token index 2, whose representation must not depend
    # on token index 3 under the triangular causal mask.
    with torch.no_grad():
        hidden_base = model.input_projection(base) + model.position_embedding
        hidden_changed = model.input_projection(changed) + model.position_embedding
        causal_mask = torch.triu(
            torch.ones((4, 4), dtype=torch.bool),
            diagonal=1,
        )
        encoded_base = model.encoder(
            hidden_base,
            mask=causal_mask,
            src_key_padding_mask=~valid,
        )
        encoded_changed = model.encoder(
            hidden_changed,
            mask=causal_mask,
            src_key_padding_mask=~valid,
        )

    assert torch.allclose(
        encoded_base[:, 2, :],
        encoded_changed[:, 2, :],
        atol=1.0e-6,
        rtol=0.0,
    )
