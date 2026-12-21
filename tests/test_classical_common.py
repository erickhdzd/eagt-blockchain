"""Tests for shared classical-model utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.training.classical_common import (
    chronological_novel_wallets,
    select_threshold,
)


def test_shared_threshold_selection() -> None:
    """Shared threshold selection maximizes malicious-class F1."""
    y_true = np.array([0, 0, 1, 1], dtype=np.int8)
    scores = np.array([0.1, 0.4, 0.6, 0.9], dtype=np.float64)
    assert select_threshold(y_true, scores) == pytest.approx(0.6)


def test_shared_novel_wallets() -> None:
    """Novel wallets are computed against every earlier split."""
    frame = pd.DataFrame(
        {
            "address": ["a", "b", "a", "c", "d", "c", "e"],
            "split": [
                "train",
                "train",
                "validation",
                "validation",
                "test_near",
                "test_far",
                "test_far",
            ],
        }
    )
    result = chronological_novel_wallets(frame)
    assert result["validation"] == {"c"}
    assert result["test_near"] == {"d"}
    assert result["test_far"] == {"e"}
