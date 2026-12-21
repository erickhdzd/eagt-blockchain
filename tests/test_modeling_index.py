"""Tests for canonical modeling-index construction."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.modeling_index import (
    ModelingIndexError,
    deduplicate_assignments,
    summarize_modeling_index,
    validate_deduplication_policy,
)


def test_validate_deduplication_policy() -> None:
    config: dict[str, object] = {
        "deduplication": {
            "key_columns": ["address", "timestep"],
            "keep": "first",
        }
    }
    keys, keep = validate_deduplication_policy(config)
    assert keys == ["address", "timestep"]
    assert keep == "first"


def test_validate_deduplication_policy_rejects_noncanonical_key() -> None:
    config: dict[str, object] = {
        "deduplication": {
            "key_columns": ["address"],
            "keep": "first",
        }
    }
    with pytest.raises(ModelingIndexError):
        validate_deduplication_policy(config)


def test_deduplicate_assignments_keeps_first_raw_order_row() -> None:
    frame = pd.DataFrame(
        {
            "row_id": [2, 0, 1, 3],
            "address": ["b", "a", "a", "c"],
            "timestep": [2, 1, 1, 3],
            "split": ["train", "train", "train", "validation"],
            "label": ["2", "1", "1", "3"],
            "is_labeled": [1, 1, 1, 0],
        }
    )

    result = deduplicate_assignments(
        frame,
        key_columns=["address", "timestep"],
    )

    assert len(result) == 3
    assert result["row_id"].tolist() == [0, 2, 3]
    assert result["modeling_row_id"].tolist() == [0, 1, 2]
    assert not result.duplicated(subset=["address", "timestep"]).any()


def test_summarize_modeling_index_counts_labels() -> None:
    frame = pd.DataFrame(
        {
            "modeling_row_id": [0, 1, 2, 3],
            "row_id": [0, 1, 2, 3],
            "address": ["a", "b", "c", "d"],
            "timestep": [1, 2, 31, 42],
            "split": ["train", "train", "validation", "test_far"],
            "label": ["1", "2", "3", "1"],
            "is_labeled": [1, 1, 0, 1],
        }
    )

    summaries = summarize_modeling_index(frame)
    train = next(summary for summary in summaries if summary.split == "train")
    validation = next(summary for summary in summaries if summary.split == "validation")

    assert train.rows == 2
    assert train.illicit_rows == 1
    assert train.licit_rows == 1
    assert train.labeled_rows == 2
    assert train.illicit_fraction_labeled == 0.5
    assert validation.unknown_rows == 1
