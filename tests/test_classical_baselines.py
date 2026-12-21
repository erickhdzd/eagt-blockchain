"""Tests for classical-baseline helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.training.classical_baselines import expected_calibration_error
from src.training.classical_common import build_model, evaluate_scores, select_threshold


def test_select_threshold_returns_observed_range() -> None:
    y_true = np.array([0, 0, 1, 1], dtype=np.int8)
    scores = np.array([0.1, 0.2, 0.7, 0.9], dtype=float)
    threshold = select_threshold(y_true, scores)
    assert float(scores.min()) <= threshold <= float(scores.max())


def test_expected_calibration_error_is_zero_for_perfect_bins() -> None:
    y_true = np.array([0, 0, 1, 1], dtype=np.int8)
    scores = np.array([0.0, 0.0, 1.0, 1.0], dtype=float)
    assert expected_calibration_error(y_true, scores, n_bins=10) == 0.0


def test_expected_calibration_error_detects_miscalibration() -> None:
    y_true = np.array([0, 0, 1, 1], dtype=np.int8)
    scores = np.array([0.9, 0.9, 0.1, 0.1], dtype=float)
    ece = expected_calibration_error(y_true, scores, n_bins=10)
    assert ece > 0.0


def test_evaluate_scores_returns_expected_counts() -> None:
    y_true = np.array([0, 0, 1, 1], dtype=np.int8)
    scores = np.array([0.1, 0.2, 0.8, 0.9], dtype=float)
    row = evaluate_scores(
        model_name="test",
        seed=42,
        split="validation",
        evaluation_scope="temporal_all",
        y_true=y_true,
        scores=scores,
        threshold=0.5,
        ece_bins=10,
    )
    assert row.positives == 2
    assert row.negatives == 2
    assert row.f1 == 1.0
    assert row.evaluation_scope == "temporal_all"


def test_build_logistic_regression_pipeline_fits() -> None:
    frame = pd.DataFrame(
        {
            "a": [0.0, 1.0, 2.0, 3.0],
            "b": [1.0, 1.5, 2.0, 2.5],
        }
    )
    target = np.array([0, 0, 1, 1], dtype=np.int8)
    model = build_model(
        "logistic_regression",
        {
            "class_weight": "balanced",
            "max_iter": 100,
            "solver": "lbfgs",
        },
        seed=42,
        predictors=["a", "b"],
    )
    model.fit(frame, target)
    scores = model.predict_proba(frame)[:, 1]
    assert scores.shape == (4,)
