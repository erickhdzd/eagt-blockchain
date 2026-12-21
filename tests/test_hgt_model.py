"""Tests for the T16 HGT model."""

from __future__ import annotations

import pytest

from src.models.hgt import HGTBinaryClassifier, HGTModelError


def test_hgt_rejects_incompatible_heads() -> None:
    """Hidden width must be divisible by the number of attention heads."""
    with pytest.raises(HGTModelError, match="divisible"):
        HGTBinaryClassifier(
            address_input_dim=9,
            transaction_input_dim=1,
            hidden_channels=31,
            num_heads=2,
            num_layers=2,
            dropout=0.2,
        )


def test_hgt_rejects_invalid_dropout() -> None:
    """Dropout outside the half-open unit interval is invalid."""
    with pytest.raises(HGTModelError, match="dropout"):
        HGTBinaryClassifier(
            address_input_dim=9,
            transaction_input_dim=1,
            hidden_channels=32,
            num_heads=2,
            num_layers=2,
            dropout=1.0,
        )
