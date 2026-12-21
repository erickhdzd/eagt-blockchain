"""Unit tests for deterministic temporal split generation."""

from __future__ import annotations

import pytest

from src.data.temporal_split import (
    TemporalSplitError,
    build_windows,
    split_for_timestep,
)


def _config() -> dict[str, object]:
    return {
        "windows": {
            "train": [1, 30],
            "validation": [31, 34],
            "test_near": [35, 41],
            "test_far": [42, 49],
        },
        "policy": {
            "require_complete_timestep_coverage": True,
            "expected_first_timestep": 1,
            "expected_last_timestep": 49,
        },
    }


def test_build_windows_covers_all_timesteps() -> None:
    windows = build_windows(_config())
    covered = [timestep for window in windows for timestep in window.timesteps]
    assert covered == list(range(1, 50))


@pytest.mark.parametrize(
    ("timestep", "expected"),
    [
        (1, "train"),
        (30, "train"),
        (31, "validation"),
        (34, "validation"),
        (35, "test_near"),
        (41, "test_near"),
        (42, "test_far"),
        (49, "test_far"),
    ],
)
def test_split_boundaries(timestep: int, expected: str) -> None:
    assert split_for_timestep(timestep, build_windows(_config())) == expected


def test_overlapping_windows_are_rejected() -> None:
    config = _config()
    windows = config["windows"]
    assert isinstance(windows, dict)
    windows["validation"] = [30, 34]
    with pytest.raises(TemporalSplitError, match="overlap"):
        build_windows(config)


def test_missing_timestep_is_rejected() -> None:
    config = _config()
    windows = config["windows"]
    assert isinstance(windows, dict)
    windows["validation"] = [32, 34]
    with pytest.raises(TemporalSplitError, match="coverage"):
        build_windows(config)


def test_out_of_range_timestep_is_rejected() -> None:
    windows = build_windows(_config())
    with pytest.raises(TemporalSplitError, match="maps to 0 splits"):
        split_for_timestep(50, windows)
