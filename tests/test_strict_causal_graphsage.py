"""Static protocol tests for the T14 strict-causal GraphSAGE runner."""

from __future__ import annotations

from src.training import strict_causal_graphsage


def test_string_list_preserves_frozen_predictors() -> None:
    """T14 keeps the exact nine predictor names without coercion."""
    predictors = [f"feature_{index}" for index in range(9)]
    assert (
        strict_causal_graphsage._string_list(
            predictors,
            label="predictors",
        )
        == predictors
    )


def test_integer_list_requires_non_empty_list() -> None:
    """GraphSAGE hidden dimensions use a validated frozen list."""
    assert strict_causal_graphsage._int_list(
        [64, 32],
        label="hidden_dims",
    ) == [64, 32]
