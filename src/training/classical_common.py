"""Shared classical-model utilities for leakage-controlled experiments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.utils.paths import PROJECT_ROOT


class ClassicalModelingError(RuntimeError):
    """Raised when a classical-model experiment cannot be validated."""


@dataclass(frozen=True, slots=True)
class MetricRow:
    """One model/seed/split/scope evaluation row."""

    model: str
    seed: int
    split: str
    evaluation_scope: str
    threshold: float
    pr_auc: float
    roc_auc: float
    precision: float
    recall: float
    f1: float
    mcc: float
    balanced_accuracy: float
    brier: float
    ece: float
    positives: int
    negatives: int


MODEL_ORDER = (
    "logistic_regression",
    "random_forest",
    "hist_gradient_boosting",
)


def load_yaml(path: Path) -> dict[str, Any]:
    """Load one YAML mapping."""
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ClassicalModelingError(f"YAML root must be a mapping: {path}")
    return payload


def project_path(value: Any) -> Path:
    """Resolve one required project-root-relative path."""
    if not isinstance(value, str):
        raise ClassicalModelingError("Expected a project-root-relative path string.")
    path = Path(value)
    if path.is_absolute():
        raise ClassicalModelingError(f"Absolute path is forbidden: {value!r}")
    return PROJECT_ROOT / path


def required_mapping(
    parent: Mapping[str, Any],
    key: str,
) -> Mapping[str, Any]:
    """Return one required configuration mapping."""
    value = parent.get(key)
    if not isinstance(value, Mapping):
        raise ClassicalModelingError(f"Missing mapping {key!r}.")
    return value


def select_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
) -> float:
    """Select a validation threshold by maximum malicious-class F1."""
    if y_true.ndim != 1 or scores.ndim != 1 or len(y_true) != len(scores):
        raise ClassicalModelingError("Threshold inputs must be aligned 1-D arrays.")

    candidates = np.unique(scores)
    if len(candidates) > 2000:
        quantiles = np.linspace(0.0, 1.0, 2001)
        candidates = np.unique(np.quantile(scores, quantiles))

    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in candidates:
        predictions = (scores >= threshold).astype(np.int8)
        current_f1 = f1_score(
            y_true,
            predictions,
            zero_division=0,
        )
        if current_f1 > best_f1:
            best_f1 = float(current_f1)
            best_threshold = float(threshold)

    return best_threshold


def expected_calibration_error(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    n_bins: int = 15,
) -> float:
    """Compute equal-width Expected Calibration Error."""
    if n_bins < 2:
        raise ClassicalModelingError("ECE requires at least two bins.")
    if y_true.ndim != 1 or scores.ndim != 1 or len(y_true) != len(scores):
        raise ClassicalModelingError("ECE inputs must be aligned 1-D arrays.")
    if len(y_true) == 0:
        raise ClassicalModelingError("ECE cannot be computed on an empty sample.")
    if np.any((scores < 0.0) | (scores > 1.0)):
        raise ClassicalModelingError("ECE scores must lie within [0, 1].")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(scores, edges[1:-1], right=False)

    ece = 0.0
    total = float(len(y_true))
    for bin_id in range(n_bins):
        mask = bin_ids == bin_id
        count = int(mask.sum())
        if count == 0:
            continue
        mean_score = float(np.mean(scores[mask]))
        empirical_rate = float(np.mean(y_true[mask]))
        ece += (count / total) * abs(mean_score - empirical_rate)

    return float(ece)


def evaluate_scores(
    *,
    model_name: str,
    seed: int,
    split: str,
    evaluation_scope: str,
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    ece_bins: int,
) -> MetricRow:
    """Evaluate one probability vector using the frozen metric set."""
    predictions = (scores >= threshold).astype(np.int8)
    positives = int(y_true.sum())
    negatives = len(y_true) - positives

    return MetricRow(
        model=model_name,
        seed=seed,
        split=split,
        evaluation_scope=evaluation_scope,
        threshold=threshold,
        pr_auc=float(average_precision_score(y_true, scores)),
        roc_auc=float(roc_auc_score(y_true, scores)),
        precision=float(precision_score(y_true, predictions, zero_division=0)),
        recall=float(recall_score(y_true, predictions, zero_division=0)),
        f1=float(f1_score(y_true, predictions, zero_division=0)),
        mcc=float(matthews_corrcoef(y_true, predictions)),
        balanced_accuracy=float(balanced_accuracy_score(y_true, predictions)),
        brier=float(brier_score_loss(y_true, scores)),
        ece=expected_calibration_error(
            y_true,
            scores,
            n_bins=ece_bins,
        ),
        positives=positives,
        negatives=negatives,
    )


def build_model(
    model_name: str,
    model_config: Mapping[str, Any],
    *,
    seed: int,
    predictors: Sequence[str],
) -> Pipeline:
    """Construct one classical baseline with the frozen T12 policy."""
    if model_name == "logistic_regression":
        preprocessing = ColumnTransformer(
            transformers=[
                (
                    "numeric",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    list(predictors),
                )
            ],
            remainder="drop",
        )
        solver_value = model_config.get("solver", "lbfgs")
        allowed_solvers = (
            "lbfgs",
            "liblinear",
            "newton-cg",
            "newton-cholesky",
            "sag",
            "saga",
        )
        if solver_value not in allowed_solvers:
            raise ClassicalModelingError(
                f"Unsupported logistic regression solver: {solver_value!r}"
            )
        solver: Literal["lbfgs", "liblinear", "newton-cg", "newton-cholesky", "sag", "saga"]
        if solver_value == "lbfgs":
            solver = "lbfgs"
        elif solver_value == "liblinear":
            solver = "liblinear"
        elif solver_value == "newton-cg":
            solver = "newton-cg"
        elif solver_value == "newton-cholesky":
            solver = "newton-cholesky"
        else:
            solver = "sag" if solver_value == "sag" else "saga"

        classifier: LogisticRegression | RandomForestClassifier | HistGradientBoostingClassifier = (
            LogisticRegression(
                class_weight=str(model_config.get("class_weight", "balanced")),
                max_iter=int(model_config.get("max_iter", 2000)),
                solver=solver,
                random_state=seed,
            )
        )
    elif model_name == "random_forest":
        preprocessing = ColumnTransformer(
            transformers=[
                (
                    "numeric",
                    SimpleImputer(strategy="median"),
                    list(predictors),
                )
            ],
            remainder="drop",
        )
        weight_value = model_config.get("class_weight", "balanced_subsample")
        class_weight: Literal["balanced", "balanced_subsample"] | None
        if weight_value is None:
            class_weight = None
        elif weight_value == "balanced":
            class_weight = "balanced"
        elif weight_value == "balanced_subsample":
            class_weight = "balanced_subsample"
        else:
            raise ClassicalModelingError(
                f"Unsupported random forest class_weight: {weight_value!r}"
            )

        features_value = model_config.get("max_features", "sqrt")
        max_features: Literal["sqrt", "log2"] | float | int
        if features_value == "sqrt":
            max_features = "sqrt"
        elif features_value == "log2":
            max_features = "log2"
        elif isinstance(features_value, bool):
            raise ClassicalModelingError("Random forest max_features cannot be boolean.")
        elif (isinstance(features_value, int) and features_value >= 1) or (
            isinstance(features_value, float) and 0.0 < features_value <= 1.0
        ):
            max_features = features_value
        else:
            raise ClassicalModelingError(
                f"Unsupported random forest max_features: {features_value!r}"
            )

        classifier = RandomForestClassifier(
            n_estimators=int(model_config.get("n_estimators", 500)),
            class_weight=class_weight,
            max_features=max_features,
            n_jobs=int(model_config.get("n_jobs", -1)),
            random_state=seed,
        )
    elif model_name == "hist_gradient_boosting":
        preprocessing = ColumnTransformer(
            transformers=[
                (
                    "numeric",
                    SimpleImputer(strategy="median"),
                    list(predictors),
                )
            ],
            remainder="drop",
        )
        classifier = HistGradientBoostingClassifier(
            learning_rate=float(model_config.get("learning_rate", 0.1)),
            max_iter=int(model_config.get("max_iter", 300)),
            max_leaf_nodes=int(model_config.get("max_leaf_nodes", 31)),
            l2_regularization=float(model_config.get("l2_regularization", 1.0)),
            early_stopping=bool(model_config.get("early_stopping", False)),
            random_state=seed,
        )
    else:
        raise ClassicalModelingError(f"Unsupported model: {model_name}")

    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("classifier", classifier),
        ]
    )


def chronological_novel_wallets(
    index_frame: Any,
) -> dict[str, set[str]]:
    """Return wallets not observed in any chronologically earlier split."""
    split_order = ("train", "validation", "test_near", "test_far")
    seen_before: set[str] = set()
    result: dict[str, set[str]] = {}

    for split in split_order:
        current = set(
            index_frame.loc[
                index_frame["split"] == split,
                "address",
            ].astype(str)
        )
        result[split] = current.difference(seen_before)
        seen_before.update(current)

    return result
