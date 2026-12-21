"""Shared strict-causal data and runner infrastructure."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.training.classical_common import (
    ClassicalModelingError,
    MetricRow,
    chronological_novel_wallets,
    evaluate_scores,
    load_yaml,
    project_path,
    required_mapping,
)
from src.utils.paths import PROJECT_ROOT

StrictCausalTrainingError = ClassicalModelingError


@dataclass(frozen=True, slots=True)
class StrictCausalExperimentConfig:
    """Loaded experiment and its referenced frozen baseline configuration."""

    config: dict[str, Any]
    reference_config_path: Path
    reference_config: dict[str, Any]


def load_strict_causal_experiment(
    config_path: Path,
) -> StrictCausalExperimentConfig:
    """Load one strict-causal experiment plus its reference configuration."""
    config = load_yaml(config_path)
    reference_path = project_path(config.get("reference_experiment_config"))
    return StrictCausalExperimentConfig(
        config=config,
        reference_config_path=reference_path,
        reference_config=load_yaml(reference_path),
    )


def load_and_validate_audit(
    path: Path,
    expected: Mapping[str, Any],
) -> dict[str, Any]:
    """Require the frozen strict-causal audit before model training."""
    if not path.exists():
        raise StrictCausalTrainingError(
            f"Strict-causal audit is missing: {path.relative_to(PROJECT_ROOT)}"
        )
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise StrictCausalTrainingError("Strict-causal audit root must be a mapping.")

    expected_status = str(expected.get("audit_status", "PASSED"))
    if payload.get("status") != expected_status:
        raise StrictCausalTrainingError("Strict-causal audit has not passed.")
    expected_freeze = bool(expected.get("scientific_freeze_ready", True))
    if bool(payload.get("scientific_freeze_ready")) != expected_freeze:
        raise StrictCausalTrainingError(
            "Strict-causal representation is not scientifically freeze-ready."
        )

    audit_predictors = payload.get("predictor_columns")
    expected_predictors = expected.get("predictors")
    if not isinstance(audit_predictors, list):
        raise StrictCausalTrainingError("Strict-causal audit does not contain predictor_columns.")
    if not isinstance(expected_predictors, list):
        raise StrictCausalTrainingError(
            "Expected predictor list is missing from experiment config."
        )
    if audit_predictors != expected_predictors:
        raise StrictCausalTrainingError(
            "Strict-causal audit predictor schema differs from experiment config."
        )

    interpretation = payload.get("scientific_interpretation")
    if not isinstance(interpretation, Mapping):
        raise StrictCausalTrainingError("Strict-causal audit lacks scientific_interpretation.")
    if interpretation.get("t12b_gate") != "UNBLOCKED":
        raise StrictCausalTrainingError(
            "Strict-causal audit has not unblocked strict-causal modeling."
        )
    return payload


def load_modeling_index_from_reference(
    reference_config: Mapping[str, Any],
) -> tuple[Path, pd.DataFrame]:
    """Load the exact frozen modeling index used by T12a and later tasks."""
    modeling_config_path = project_path(reference_config.get("modeling_index_config"))
    modeling_config = load_yaml(modeling_config_path)
    outputs = required_mapping(modeling_config, "outputs")
    modeling_index_path = project_path(outputs.get("modeling_assignments"))

    dtypes: dict[str, str] = {
        "modeling_row_id": "int64",
        "row_id": "int64",
        "address": "string",
        "timestep": "int64",
        "split": "string",
        "label": "string",
        "is_labeled": "int64",
    }
    frame = pd.read_csv(modeling_index_path, dtype=dtypes)
    required_columns = {
        "modeling_row_id",
        "address",
        "timestep",
        "split",
        "label",
        "is_labeled",
    }
    missing = required_columns.difference(frame.columns)
    if missing:
        raise StrictCausalTrainingError(
            f"Modeling index is missing required columns: {sorted(missing)}"
        )
    if frame.duplicated(["address", "timestep"]).any():
        raise StrictCausalTrainingError("Frozen modeling index contains duplicate canonical keys.")
    return modeling_index_path, frame


def load_strict_causal_supervised_dataset(
    snapshot_path: Path,
    index_frame: pd.DataFrame,
    predictors: Sequence[str],
) -> pd.DataFrame:
    """Merge frozen labels/splits with the nine strict-causal predictors."""
    expected_columns = ["address", "timestep", *predictors]
    snapshots = pd.read_csv(snapshot_path, dtype={"address": "string"})
    columns = [str(column) for column in snapshots.columns]
    if columns != expected_columns:
        raise StrictCausalTrainingError(
            f"Unexpected strict-causal snapshot schema: {columns}; expected {expected_columns}."
        )
    snapshots["timestep"] = pd.to_numeric(
        snapshots["timestep"],
        errors="raise",
    ).astype("int64")
    if snapshots.duplicated(["address", "timestep"]).any():
        raise StrictCausalTrainingError("Strict-causal snapshots contain duplicate keys.")
    if len(predictors) != 9:
        raise StrictCausalTrainingError(
            f"Strict-causal modeling requires exactly 9 predictors, got {len(predictors)}."
        )

    for column in predictors:
        snapshots[column] = pd.to_numeric(snapshots[column], errors="raise")
        if snapshots[column].isna().any():
            raise StrictCausalTrainingError(f"Missing strict-causal predictor values: {column}")

    supervised = index_frame.loc[
        index_frame["is_labeled"] == 1,
        ["modeling_row_id", "address", "timestep", "split", "label"],
    ].copy()
    merged = supervised.merge(
        snapshots,
        on=["address", "timestep"],
        how="left",
        validate="one_to_one",
    )
    if len(merged) != len(supervised):
        raise StrictCausalTrainingError("Strict-causal merge changed supervised row count.")
    if merged[list(predictors)].isna().any().any():
        raise StrictCausalTrainingError(
            "At least one labeled frozen observation lacks causal predictors."
        )
    return merged


def prepare_strict_causal_inputs(
    reference_config: Mapping[str, Any],
    snapshot_path: Path,
    predictors: Sequence[str],
) -> tuple[Path, pd.DataFrame, pd.DataFrame, dict[str, set[str]]]:
    """Load frozen index, supervised frame, and novel-wallet sets."""
    modeling_index_path, index_frame = load_modeling_index_from_reference(reference_config)
    frame = load_strict_causal_supervised_dataset(
        snapshot_path,
        index_frame,
        predictors,
    )
    novel_by_split = chronological_novel_wallets(index_frame)
    return modeling_index_path, index_frame, frame, novel_by_split


def prepare_strict_causal_output_paths(
    outputs: Mapping[str, Any],
) -> tuple[Path, Path, Path, Path]:
    """Resolve and create canonical strict-causal result locations."""
    metrics_path = project_path(outputs.get("metrics"))
    efficiency_path = project_path(outputs.get("efficiency"))
    predictions_dir = project_path(outputs.get("predictions"))
    manifest_path = project_path(outputs.get("manifest"))
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    efficiency_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    return metrics_path, efficiency_path, predictions_dir, manifest_path


def prepare_supervised_splits(
    reference_config: Mapping[str, Any],
    snapshot_path: Path,
    predictors: Sequence[str],
) -> tuple[
    Path,
    pd.DataFrame,
    dict[str, set[str]],
    dict[str, pd.DataFrame],
]:
    """Prepare binary targets and all frozen strict-causal split frames."""
    modeling_index_path, _, frame, novel_by_split = prepare_strict_causal_inputs(
        reference_config,
        snapshot_path,
        predictors,
    )
    labels = required_mapping(reference_config, "labels")
    illicit_label = str(labels.get("illicit", "1"))
    licit_label = str(labels.get("licit", "2"))
    if not frame["label"].isin([illicit_label, licit_label]).all():
        raise StrictCausalTrainingError("Supervised frame contains a non-binary class label.")
    frame["target"] = (frame["label"] == illicit_label).astype("int8")
    split_names = ("train", "validation", "test_near", "test_far")
    split_frames = {split: frame.loc[frame["split"] == split].copy() for split in split_names}
    for split, split_frame in split_frames.items():
        if split_frame.empty:
            raise StrictCausalTrainingError(f"Frozen split is empty: {split}.")
    return modeling_index_path, frame, novel_by_split, split_frames


def frozen_seeds(reference_config: Mapping[str, Any]) -> list[int]:
    """Require the canonical five-seed order."""
    reproducibility = required_mapping(reference_config, "reproducibility")
    raw_seeds = reproducibility.get("seeds")
    if not isinstance(raw_seeds, Sequence) or isinstance(raw_seeds, (str, bytes)) or not raw_seeds:
        raise StrictCausalTrainingError("'reproducibility.seeds' must be a sequence.")
    seeds = [int(seed) for seed in raw_seeds]
    if seeds != [42, 123, 2026, 2027, 2028]:
        raise StrictCausalTrainingError(f"Frozen seed set changed unexpectedly: {seeds}")
    return seeds


@dataclass(frozen=True)
class StrictCausalEfficiencyRow:
    """Common timing fields shared by strict-causal model runners."""

    model: str
    seed: int
    train_samples: int
    fit_seconds: float
    validation_samples: int
    validation_inference_seconds: float
    validation_samples_per_second: float
    test_near_samples: int
    test_near_inference_seconds: float
    test_near_samples_per_second: float
    test_far_samples: int
    test_far_inference_seconds: float
    test_far_samples_per_second: float


def write_json_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    """Write one deterministic experiment manifest."""
    with path.open("w", encoding="utf-8") as handle:
        json.dump(dict(manifest), handle, indent=2, sort_keys=True)
        handle.write("\n")


def throughput(samples: int, seconds: float) -> float:
    """Return finite positive throughput for one timed inference block."""
    if samples < 1:
        raise StrictCausalTrainingError("Throughput requires at least one evaluated sample.")
    if seconds <= 0.0:
        raise StrictCausalTrainingError("Inference timing must be positive.")
    return float(samples / seconds)


def append_binary_evaluation_rows(
    metric_rows: list[MetricRow],
    *,
    model_name: str,
    seed: int,
    split: str,
    full_frame: pd.DataFrame,
    full_scores: np.ndarray,
    novel_wallets: set[str],
    threshold: float,
    ece_bins: int,
    predictions_dir: Path,
) -> None:
    """Evaluate both frozen scopes and write canonical prediction artifacts."""
    if len(full_frame) != len(full_scores):
        raise StrictCausalTrainingError("Evaluation frame and score vector lengths differ.")

    novel_mask = full_frame["address"].astype(str).isin(novel_wallets).to_numpy(dtype=bool)
    scopes = {
        "temporal_all": np.ones(len(full_frame), dtype=bool),
        "novel_wallet": novel_mask,
    }

    for evaluation_scope, mask in scopes.items():
        if not mask.any():
            raise StrictCausalTrainingError(
                f"Evaluation scope is empty: {split}/{evaluation_scope}."
            )

        evaluation_frame = full_frame.loc[mask]
        scores = full_scores[mask]
        y_true = evaluation_frame["target"].to_numpy(dtype=np.int8)
        if np.unique(y_true).size != 2:
            raise StrictCausalTrainingError(
                f"Evaluation scope lacks both classes: {split}/{evaluation_scope}."
            )

        metric_rows.append(
            evaluate_scores(
                model_name=model_name,
                seed=seed,
                split=split,
                evaluation_scope=evaluation_scope,
                y_true=y_true,
                scores=scores,
                threshold=threshold,
                ece_bins=ece_bins,
            )
        )

        prediction_path = (
            predictions_dir / f"{model_name}_seed_{seed}_{split}_{evaluation_scope}.csv"
        )
        pd.DataFrame(
            {
                "modeling_row_id": evaluation_frame["modeling_row_id"].to_numpy(),
                "target": y_true,
                "score": scores,
                "prediction": (scores >= threshold).astype(np.int8),
            }
        ).to_csv(prediction_path, index=False)


def print_pr_auc_summary(
    metrics: pd.DataFrame,
    *,
    group_columns: Sequence[str],
) -> None:
    """Print a compact PR-AUC mean/std summary."""
    summary = (
        metrics.groupby(list(group_columns), as_index=False)["pr_auc"]
        .agg(["mean", "std"])
        .reset_index()
    )
    print(summary.to_string(index=False))


def run_training_cli(
    *,
    description: str,
    default_config: str,
    runner: Callable[[Path], pd.DataFrame],
    completed_message: str,
    summary_group_columns: Sequence[str],
) -> None:
    """Run one standard strict-causal training CLI."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config",
        default=default_config,
        help="Project-root-relative experiment configuration path.",
    )
    args = parser.parse_args()
    config_path = Path(args.config)
    if config_path.is_absolute():
        raise StrictCausalTrainingError("Absolute configuration paths are forbidden.")
    metrics = runner(PROJECT_ROOT / config_path)
    print(completed_message)
    print(f"Metric rows: {len(metrics)}")
    print_pr_auc_summary(metrics, group_columns=summary_group_columns)
