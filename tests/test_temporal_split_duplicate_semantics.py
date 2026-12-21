"""Regression tests for temporal split row identity semantics."""

from __future__ import annotations

from src.data.temporal_split import build_windows, split_for_timestep


def test_same_address_timestep_maps_to_same_split_without_identity_assumption() -> None:
    config: dict[str, object] = {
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
    windows = build_windows(config)
    assert split_for_timestep(39, windows) == "test_near"
    assert split_for_timestep(39, windows) == "test_near"
