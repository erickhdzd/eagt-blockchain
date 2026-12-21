"""Train the T13 strict-causal MLP baseline on Elliptic++ Actors."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from src.training.classical_common import (
    MetricRow,
    evaluate_scores,
    load_yaml,
    project_path,
    required_mapping,
    select_threshold,
)
from src.training.neural_common import (
    NeuralModelingError,
    predict_probabilities,
    resolve_torch_device,
    train_tabular_mlp,
)
from src.training.strict_causal_common import (
    StrictCausalEfficiencyRow,
    frozen_seeds,
    load_and_validate_audit,
    prepare_strict_causal_output_paths,
    prepare_supervised_splits,
    run_training_cli,
    write_json_manifest,
)
from src.utils.paths import PROJECT_ROOT
from src.utils.reproducibility import file_sha256, set_global_seed


class StrictCausalMLPError(NeuralModelingError):
    """Raised when the frozen T13 experiment cannot be validated."""


@dataclass(frozen=True, slots=True)
class MLPEfficiencyRow(StrictCausalEfficiencyRow):
    """One seed-specific T13 timing and model-complexity record."""

    device: str
    parameter_count: int
    best_epoch: int
    trained_epochs: int
    best_validation_pr_auc: float


def _load_completed_gate(
    path: Path,
    *,
    expected_status: str,
    expected_gate: str,
) -> dict[str, Any]:
    """Require the completed T12b artifact audit before T13."""
    if not path.is_file():
        raise StrictCausalMLPError("T12b results audit report is missing.")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise StrictCausalMLPError("T12b results audit root must be a mapping.")
    if payload.get("status") != expected_status:
        raise StrictCausalMLPError("T12b results audit has not passed.")
    if payload.get("t13_gate") != expected_gate:
        raise StrictCausalMLPError("T12b results audit has not unblocked T13.")
    _require_equal(
        payload.get("scientific_freeze_ready"),
        True,
        message="T12b results are not marked freeze-ready.",
    )
    return payload


def as_string_list(
    value: Any,
    *,
    label: str,
) -> list[str]:
    """Require one non-string sequence of strings."""
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise StrictCausalMLPError(f"{label} must be a sequence.")
    result: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise StrictCausalMLPError(f"{label} must contain only strings.")
        result.append(item)
    return result


def as_int_list(
    value: Any,
    *,
    label: str,
) -> list[int]:
    """Require one non-string sequence of Python integers."""
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise StrictCausalMLPError(f"{label} must be a sequence.")
    result: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            raise StrictCausalMLPError(f"{label} must contain only integers.")
        result.append(item)
    return result


def _throughput(samples: int, seconds: float) -> float:
    """Compute inference samples per second."""
    if seconds <= 0.0:
        raise StrictCausalMLPError("Inference timing must be positive.")
    return float(samples / seconds)


def _require_equal(
    actual: object,
    expected: object,
    *,
    message: str,
) -> None:
    """Require one exact frozen-protocol value."""
    if actual != expected:
        raise StrictCausalMLPError(message)


def _predict_split(
    model: torch.nn.Module,
    features: np.ndarray,
    *,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, float]:
    """Run one frozen-split inference pass."""
    return predict_probabilities(
        model,
        features,
        device=device,
        batch_size=batch_size,
    )


def scaled_arrays(
    split_frames: Mapping[str, pd.DataFrame],
    predictors: Sequence[str],
) -> tuple[StandardScaler, dict[str, np.ndarray]]:
    """Fit StandardScaler on Train only and transform all frozen splits."""
    train_frame = split_frames["train"]
    scaler = StandardScaler()
    scaler.fit(train_frame[list(predictors)])

    arrays: dict[str, np.ndarray] = {}
    for split, frame in split_frames.items():
        transformed = scaler.transform(frame[list(predictors)])
        array = np.asarray(transformed, dtype=np.float32)
        if not np.isfinite(array).all():
            raise StrictCausalMLPError(f"Non-finite standardized values in split {split}.")
        arrays[split] = array
    return scaler, arrays


def run_strict_causal_mlp(
    config_path: Path = (PROJECT_ROOT / "configs/experiments/strict_causal_mlp.yaml"),
) -> pd.DataFrame:
    """Train and evaluate T13 under the frozen strict-causal protocol."""
    config = load_yaml(config_path)
    reference_config_path = project_path(config.get("reference_experiment_config"))
    reference_config = load_yaml(reference_config_path)

    inputs = required_mapping(config, "inputs")
    outputs = required_mapping(config, "outputs")
    expected = required_mapping(config, "expected")
    model_config = required_mapping(config, "model")
    preprocessing = required_mapping(config, "preprocessing")
    calibration = required_mapping(config, "calibration")

    snapshot_path = project_path(inputs.get("strict_causal_snapshots"))
    strict_audit_path = project_path(inputs.get("strict_causal_audit"))
    t12b_results_audit_path = project_path(inputs.get("t12b_results_audit"))

    predictors = as_string_list(
        expected.get("predictors"),
        label="expected.predictors",
    )
    predictor_count = expected.get("predictor_count")
    if (
        isinstance(predictor_count, bool)
        or not isinstance(predictor_count, int)
        or predictor_count != 9
        or len(predictors) != predictor_count
    ):
        raise StrictCausalMLPError("T13 requires exactly the nine frozen strict-causal predictors.")

    strict_expected = {
        "audit_status": expected.get(
            "strict_causal_audit_status",
            "PASSED",
        ),
        "scientific_freeze_ready": expected.get(
            "scientific_freeze_ready",
            True,
        ),
        "predictors": predictors,
    }
    strict_audit = load_and_validate_audit(
        strict_audit_path,
        strict_expected,
    )

    t12b_audit = _load_completed_gate(
        t12b_results_audit_path,
        expected_status=str(
            expected.get(
                "t12b_results_audit_status",
                "PASSED",
            )
        ),
        expected_gate=str(expected.get("t13_gate", "UNBLOCKED")),
    )

    prepared = prepare_supervised_splits(reference_config, snapshot_path, predictors)
    modeling_index_path, _, novel_by_split, split_frames = prepared

    seeds = frozen_seeds(reference_config)

    _require_equal(
        preprocessing.get("fit_on"),
        "train_only",
        message="T13 preprocessing must be fit on Train only.",
    )
    _require_equal(
        preprocessing.get("standardize"),
        True,
        message="T13 requires train-fitted standardization.",
    )

    _, split_arrays = scaled_arrays(
        split_frames,
        predictors,
    )

    hidden_dims = as_int_list(
        model_config.get("hidden_dims"),
        label="model.hidden_dims",
    )
    dropout = float(model_config.get("dropout", 0.2))
    batch_size = int(model_config.get("batch_size", 8192))
    max_epochs = int(model_config.get("max_epochs", 100))
    patience = int(model_config.get("patience", 12))
    min_delta = float(model_config.get("min_delta", 1.0e-4))
    learning_rate = float(model_config.get("learning_rate", 1.0e-3))
    weight_decay = float(model_config.get("weight_decay", 1.0e-4))
    gradient_clip_norm = float(model_config.get("gradient_clip_norm", 5.0))
    loss_name = str(model_config.get("loss", "weighted_bce"))
    requested_device = str(model_config.get("device", "auto"))
    _require_equal(
        model_config.get("activation"),
        "relu",
        message="T13 v1 activation is frozen to ReLU.",
    )
    _require_equal(
        model_config.get("optimizer"),
        "adamw",
        message="T13 v1 optimizer is frozen to AdamW.",
    )

    ece_bins = int(calibration.get("ece_bins", 15))
    if ece_bins < 2:
        raise StrictCausalMLPError("ECE requires at least two bins.")

    device = resolve_torch_device(requested_device)

    (
        metrics_path,
        efficiency_path,
        predictions_dir,
        manifest_path,
    ) = prepare_strict_causal_output_paths(outputs)

    train_frame = split_frames["train"]
    validation_frame = split_frames["validation"]
    y_train = train_frame["target"].to_numpy(dtype=np.int8)
    y_validation = validation_frame["target"].to_numpy(dtype=np.int8)

    metric_rows: list[MetricRow] = []
    efficiency_rows: list[MLPEfficiencyRow] = []

    for seed in seeds:
        print(
            f"T13 model=mlp seed={seed}: training",
            flush=True,
        )
        set_global_seed(seed)

        training = train_tabular_mlp(
            split_arrays["train"],
            y_train,
            split_arrays["validation"],
            y_validation,
            hidden_dims=hidden_dims,
            dropout=dropout,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            min_delta=min_delta,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            gradient_clip_norm=gradient_clip_norm,
            seed=seed,
            device=device,
            loss_name=loss_name,
        )

        split_scores: dict[str, np.ndarray] = {}
        inference_seconds: dict[str, float] = {}
        for split in ("validation", "test_near", "test_far"):
            scores, elapsed = _predict_split(
                training.model,
                split_arrays[split],
                device=device,
                batch_size=batch_size,
            )
            split_scores[split] = scores
            inference_seconds[split] = elapsed

        threshold = select_threshold(
            y_validation,
            split_scores["validation"],
        )

        efficiency_rows.append(
            MLPEfficiencyRow(
                model="mlp",
                seed=seed,
                device=training.device,
                parameter_count=training.parameter_count,
                best_epoch=training.best_epoch,
                trained_epochs=training.trained_epochs,
                best_validation_pr_auc=training.best_validation_pr_auc,
                train_samples=len(train_frame),
                fit_seconds=training.fit_seconds,
                validation_samples=len(validation_frame),
                validation_inference_seconds=inference_seconds["validation"],
                validation_samples_per_second=_throughput(
                    len(validation_frame),
                    inference_seconds["validation"],
                ),
                test_near_samples=len(split_frames["test_near"]),
                test_near_inference_seconds=inference_seconds["test_near"],
                test_near_samples_per_second=_throughput(
                    len(split_frames["test_near"]),
                    inference_seconds["test_near"],
                ),
                test_far_samples=len(split_frames["test_far"]),
                test_far_inference_seconds=inference_seconds["test_far"],
                test_far_samples_per_second=_throughput(
                    len(split_frames["test_far"]),
                    inference_seconds["test_far"],
                ),
            )
        )

        for split in ("validation", "test_near", "test_far"):
            full_frame = split_frames[split]
            full_scores = split_scores[split]
            novel_mask = (
                full_frame["address"].astype(str).isin(novel_by_split[split]).to_numpy(dtype=bool)
            )

            scopes = {
                "temporal_all": np.ones(
                    len(full_frame),
                    dtype=bool,
                ),
                "novel_wallet": novel_mask,
            }

            for evaluation_scope, mask in scopes.items():
                if not mask.any():
                    raise StrictCausalMLPError("T13 evaluation scope is empty.")
                evaluation_frame = full_frame.loc[mask]
                scores = full_scores[mask]
                y_true = evaluation_frame["target"].to_numpy(dtype=np.int8)

                if np.unique(y_true).size != 2:
                    raise StrictCausalMLPError(
                        "Each T13 evaluation scope must contain both classes."
                    )

                metric_rows.append(
                    evaluate_scores(
                        model_name="mlp",
                        seed=seed,
                        split=split,
                        evaluation_scope=evaluation_scope,
                        y_true=y_true,
                        scores=scores,
                        threshold=threshold,
                        ece_bins=ece_bins,
                    )
                )

                prediction_path = predictions_dir / (
                    f"mlp_seed_{seed}_{split}_{evaluation_scope}.csv"
                )
                pd.DataFrame(
                    {
                        "modeling_row_id": evaluation_frame["modeling_row_id"].to_numpy(),
                        "target": y_true,
                        "score": scores,
                        "prediction": (scores >= threshold).astype(np.int8),
                    }
                ).to_csv(
                    prediction_path,
                    index=False,
                )

        print(
            "T13 model=mlp "
            f"seed={seed}: COMPLETED "
            f"(best_epoch={training.best_epoch}, "
            f"fit={training.fit_seconds:.3f}s)",
            flush=True,
        )

        del training
        if device.type == "cuda":
            torch.cuda.empty_cache()

    metrics_frame = pd.DataFrame([asdict(row) for row in metric_rows])
    efficiency_frame = pd.DataFrame([asdict(row) for row in efficiency_rows])

    expected_metric_rows = len(seeds) * 3 * 2
    if len(metrics_frame) != expected_metric_rows:
        raise StrictCausalMLPError(
            f"Expected {expected_metric_rows} metric rows, got {len(metrics_frame)}."
        )
    if len(efficiency_frame) != len(seeds):
        raise StrictCausalMLPError("T13 efficiency row count differs from seed count.")

    metrics_frame.to_csv(metrics_path, index=False)
    efficiency_frame.to_csv(efficiency_path, index=False)

    manifest = {
        "status": "COMPLETED",
        "task": "T13",
        "regime": "STRICT_CAUSAL",
        "model": "mlp",
        "config": str(config_path.relative_to(PROJECT_ROOT)),
        "config_sha256": file_sha256(config_path),
        "reference_experiment_config": str(reference_config_path.relative_to(PROJECT_ROOT)),
        "reference_experiment_config_sha256": file_sha256(reference_config_path),
        "modeling_index_sha256": file_sha256(modeling_index_path),
        "strict_causal_snapshots_sha256": file_sha256(snapshot_path),
        "strict_causal_audit_sha256": file_sha256(strict_audit_path),
        "strict_causal_audit_status": strict_audit.get("status"),
        "t12b_results_audit_sha256": file_sha256(t12b_results_audit_path),
        "t12b_results_audit_status": t12b_audit.get("status"),
        "predictor_count": len(predictors),
        "predictors": predictors,
        "seeds": seeds,
        "architecture": {
            "hidden_dims": hidden_dims,
            "dropout": dropout,
            "activation": "relu",
        },
        "optimization": {
            "loss": loss_name,
            "optimizer": "adamw",
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
            "max_epochs": max_epochs,
            "patience": patience,
            "min_delta": min_delta,
            "gradient_clip_norm": gradient_clip_norm,
            "early_stopping_metric": "validation_pr_auc",
        },
        "preprocessing": {
            "standardization": "StandardScaler",
            "fit_on": "train_only",
        },
        "calibration": {
            "ece_bins": ece_bins,
            "ece_binning": "equal_width",
        },
        "threshold_policy": (
            "Selected once on full Validation by maximum malicious-class F1 "
            "and reused unchanged for Validation, TestNear, TestFar, "
            "temporal_all, and novel_wallet."
        ),
        "evaluation_scopes": [
            "temporal_all",
            "novel_wallet",
        ],
        "device": device.type,
        "metrics": str(metrics_path.relative_to(PROJECT_ROOT)),
        "efficiency": str(efficiency_path.relative_to(PROJECT_ROOT)),
        "predictions": str(predictions_dir.relative_to(PROJECT_ROOT)),
        "scientific_interpretation": {
            "role": (
                "Nonlinear tabular baseline over the same nine frozen "
                "strict-causal predictors used by T12b."
            ),
            "graph_information": False,
            "external_evidence": False,
            "future_information": False,
            "next_gate": "T14_GRAPH_SAGE_AFTER_T13_AUDIT",
        },
    }
    write_json_manifest(manifest_path, manifest)

    return metrics_frame


def main() -> None:
    """CLI entry point."""
    run_training_cli(
        description="Train the T13 strict-causal MLP baseline on Elliptic++ Actors.",
        default_config="configs/experiments/strict_causal_mlp.yaml",
        runner=run_strict_causal_mlp,
        completed_message="T13 strict causal MLP: COMPLETED",
        summary_group_columns=("split", "evaluation_scope"),
    )


if __name__ == "__main__":
    main()
