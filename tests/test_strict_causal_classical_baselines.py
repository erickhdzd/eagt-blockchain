"""Tests for T12b strict-causal classical baselines."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.training.strict_causal_classical_baselines import (
    StrictCausalBaselineError,
)
from src.training.strict_causal_common import (
    load_and_validate_audit,
    load_strict_causal_supervised_dataset,
)

PREDICTORS = [
    "sent_tx_count_so_far",
    "received_tx_count_so_far",
    "incident_tx_count_so_far",
    "unique_sent_tx_count_so_far",
    "unique_received_tx_count_so_far",
    "active_timesteps_so_far",
    "first_seen_timestep",
    "last_seen_timestep_so_far",
    "lifetime_timesteps_so_far",
]


def test_audit_gate_accepts_passed_freeze(tmp_path: Path) -> None:
    """A passed freeze-ready audit with matching predictors unblocks T12b."""
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(
        json.dumps(
            {
                "status": "PASSED",
                "scientific_freeze_ready": True,
                "predictor_columns": PREDICTORS,
                "scientific_interpretation": {"t12b_gate": "UNBLOCKED"},
            }
        ),
        encoding="utf-8",
    )
    result = load_and_validate_audit(
        audit_path,
        {
            "audit_status": "PASSED",
            "scientific_freeze_ready": True,
            "predictors": PREDICTORS,
        },
    )
    assert result["status"] == "PASSED"


def test_audit_gate_rejects_schema_drift(tmp_path: Path) -> None:
    """Predictor schema drift fails closed."""
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(
        json.dumps(
            {
                "status": "PASSED",
                "scientific_freeze_ready": True,
                "predictor_columns": PREDICTORS[:-1],
                "scientific_interpretation": {"t12b_gate": "UNBLOCKED"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        StrictCausalBaselineError,
        match="predictor schema differs",
    ):
        load_and_validate_audit(
            audit_path,
            {
                "audit_status": "PASSED",
                "scientific_freeze_ready": True,
                "predictors": PREDICTORS,
            },
        )


def test_supervised_merge_requires_all_frozen_keys(
    tmp_path: Path,
) -> None:
    """Every labeled modeling key must have strict-causal predictors."""
    snapshot_path = tmp_path / "snapshots.csv"
    snapshot = {
        "address": ["a"],
        "timestep": [1],
    }
    for predictor in PREDICTORS:
        snapshot[predictor] = [0]
    pd.DataFrame(snapshot).to_csv(snapshot_path, index=False)

    index = pd.DataFrame(
        {
            "modeling_row_id": [0, 1],
            "address": pd.Series(["a", "b"], dtype="string"),
            "timestep": [1, 1],
            "split": ["train", "validation"],
            "label": ["2", "1"],
            "is_labeled": [1, 1],
        }
    )

    with pytest.raises(
        StrictCausalBaselineError,
        match="lacks causal predictors",
    ):
        load_strict_causal_supervised_dataset(
            snapshot_path,
            index,
            PREDICTORS,
        )


def test_supervised_merge_preserves_labels_and_keys(
    tmp_path: Path,
) -> None:
    """Strict-causal features merge one-to-one with frozen supervised keys."""
    snapshot_path = tmp_path / "snapshots.csv"
    snapshot = {
        "address": ["a", "b"],
        "timestep": [1, 2],
    }
    for index, predictor in enumerate(PREDICTORS):
        snapshot[predictor] = [index, index + 1]
    pd.DataFrame(snapshot).to_csv(snapshot_path, index=False)

    index_frame = pd.DataFrame(
        {
            "modeling_row_id": [10, 11],
            "address": pd.Series(["a", "b"], dtype="string"),
            "timestep": [1, 2],
            "split": ["train", "validation"],
            "label": ["2", "1"],
            "is_labeled": [1, 1],
        }
    )

    merged = load_strict_causal_supervised_dataset(
        snapshot_path,
        index_frame,
        PREDICTORS,
    )
    assert merged["modeling_row_id"].tolist() == [10, 11]
    assert merged["label"].tolist() == ["2", "1"]
    assert len(merged) == 2
