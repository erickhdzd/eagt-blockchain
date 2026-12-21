"""Tests for split-validation helper behavior."""

from __future__ import annotations

from src.audit.split_validator import pair_overlap


def test_pair_overlap_counts_and_denominators() -> None:
    left = {"a", "b", "c"}
    right = {"b", "c", "d", "e"}
    result = pair_overlap(left, right)

    assert result["count"] == 2
    assert result["fraction_of_left"] == 2 / 3
    assert result["fraction_of_right"] == 2 / 4


def test_pair_overlap_handles_empty_sets() -> None:
    result = pair_overlap(set(), {"a"})
    assert result["count"] == 0
    assert result["fraction_of_left"] == 0.0
    assert result["fraction_of_right"] == 0.0
