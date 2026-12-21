"""Unit tests for dataset-audit helpers."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from src.audit.dataset_audit import (
    DatasetAuditError,
    build_timestep_rows,
    find_column,
    normalize_column_name,
    resolve_project_path,
)


def testnormalize_column_name() -> None:
    assert normalize_column_name(" Time_Step ") == "time step"


def test_find_column_matches_normalized_candidate() -> None:
    columns = ["address", "Time step", "f1"]
    result = find_column(
        columns,
        ["timestep", "time_step", "time step"],
        fallback_index=1,
    )
    assert result == "Time step"


def test_find_column_uses_fallback_when_alias_is_absent() -> None:
    columns = ["wallet_id", "period", "f1"]
    assert find_column(columns, ["address"], fallback_index=0) == "wallet_id"


def test_find_column_rejects_invalid_fallback() -> None:
    with pytest.raises(DatasetAuditError):
        find_column(["only"], ["missing"], fallback_index=2)


def test_absolute_project_path_is_rejected() -> None:
    with pytest.raises(DatasetAuditError, match="Absolute project path"):
        resolve_project_path("/tmp/not-allowed")


def test_relative_project_path_is_accepted() -> None:
    result = resolve_project_path("data/raw/example.csv")
    assert result.is_absolute()
    assert result.parts[-3:] == ("raw", "example.csv") or result.name == "example.csv"


def testbuild_timestep_rows() -> None:
    counters = {
        1: Counter({"1": 2, "2": 3, "3": 5}),
        2: Counter({"1": 1, "2": 4}),
    }
    rows = build_timestep_rows([2, 1], counters)
    assert rows == [
        {
            "timestep": 1,
            "nodes": 10,
            "illicit": 2,
            "licit": 3,
            "unknown": 5,
        },
        {
            "timestep": 2,
            "nodes": 5,
            "illicit": 1,
            "licit": 4,
            "unknown": 0,
        },
    ]


def test_official_feature_count_includes_timestep(tmp_path: Path) -> None:
    """The Elliptic++ feature count includes Time step but excludes address."""
    import pandas as pd

    from src.audit.dataset_audit import _audit_features

    csv_path = tmp_path / "wallets_features.csv"
    pd.DataFrame(
        {
            "address": ["a", "b"],
            "Time step": [1, 2],
            "feature_a": [1.0, 2.0],
            "feature_b": [3.0, 4.0],
        }
    ).to_csv(csv_path, index=False)

    result = _audit_features(
        csv_path,
        address_candidates=["address"],
        timestep_candidates=["Time step"],
        chunk_size=1,
        class_map={"a": "1", "b": "2"},
    )

    assert result[1] == 3
