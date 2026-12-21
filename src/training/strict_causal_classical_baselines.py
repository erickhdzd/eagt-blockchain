"""Train classical baselines on frozen strict-causal Elliptic++ features."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.training.classical_common import (
    MODEL_ORDER,
    MetricRow,
    build_model,
    evaluate_scores,
    load_yaml,
    project_path,
    required_mapping,
    select_threshold,
)
from src.training.strict_causal_common import (
    StrictCausalEfficiencyRow,
    StrictCausalTrainingError,
    frozen_seeds,
    load_and_validate_audit,
    prepare_strict_causal_output_paths,
    prepare_supervised_splits,
    run_training_cli,
    write_json_manifest,
)
from src.utils.paths import PROJECT_ROOT
from src.utils.reproducibility import file_sha256, set_global_seed

StrictCausalBaselineError = StrictCausalTrainingError


EfficiencyRow = StrictCausalEfficiencyRow


def _timed_predict(
    model: Pipeline,
    frame: pd.DataFrame,
    predictors: Sequence[str],
) -> tuple[np.ndarray, float]:
    """Return probabilities and wall-clock inference time."""
    start = time.perf_counter()
    scores = np.asarray(
        model.predict_proba(frame[list(predictors)])[:, 1],
        dtype=np.float64,
    )
    elapsed = time.perf_counter() - start
    return scores, elapsed


def _throughput(samples: int, seconds: float) -> float:
    """Compute samples per second without division by zero."""
    if seconds <= 0.0:
        return float("inf")
    return float(samples / seconds)


def run_strict_causal_baselines(
    config_path: Path = (
        PROJECT_ROOT / "configs/experiments/strict_causal_classical_baselines.yaml"
    ),
) -> pd.DataFrame:
    """Train T12b classical baselines on frozen strict-causal predictors."""
    config = load_yaml(config_path)

    reference_config_path = project_path(config.get("reference_experiment_config"))
    reference_config = load_yaml(reference_config_path)

    inputs = required_mapping(config, "inputs")
    outputs = required_mapping(config, "outputs")
    expected = required_mapping(config, "expected")

    snapshot_path = project_path(inputs.get("strict_causal_snapshots"))
    audit_path = project_path(inputs.get("strict_causal_audit"))

    if not snapshot_path.exists():
        raise StrictCausalBaselineError(
            f"Strict-causal snapshots are missing: {snapshot_path.relative_to(PROJECT_ROOT)}"
        )

    audit = load_and_validate_audit(
        audit_path,
        expected,
    )

    predictors_raw = expected.get("predictors")
    if not isinstance(predictors_raw, Sequence) or isinstance(predictors_raw, (str, bytes)):
        raise StrictCausalBaselineError("Expected predictors must be a sequence.")
    predictors = [str(value) for value in predictors_raw]

    predictor_count = int(expected.get("predictor_count", 9))
    if len(predictors) != predictor_count:
        raise StrictCausalBaselineError(
            f"Expected {predictor_count} predictors, got {len(predictors)}."
        )

    prepared = prepare_supervised_splits(reference_config, snapshot_path, predictors)
    modeling_index_path, _, novel_by_split, split_frames = prepared

    seeds = frozen_seeds(reference_config)

    models = required_mapping(reference_config, "models")
    calibration = required_mapping(
        reference_config,
        "calibration",
    )
    ece_bins = int(calibration.get("ece_bins", 15))
    if ece_bins < 2:
        raise StrictCausalBaselineError("'calibration.ece_bins' must be at least 2.")

    (
        metrics_path,
        efficiency_path,
        predictions_dir,
        manifest_path,
    ) = prepare_strict_causal_output_paths(outputs)

    metric_rows: list[MetricRow] = []
    efficiency_rows: list[EfficiencyRow] = []

    train_frame = split_frames["train"]
    validation_frame = split_frames["validation"]
    x_train = train_frame[predictors]
    y_train = train_frame["target"].to_numpy(dtype=np.int8)
    y_validation = validation_frame["target"].to_numpy(dtype=np.int8)

    for model_name in MODEL_ORDER:
        model_config_raw = models.get(model_name)
        if not isinstance(model_config_raw, Mapping):
            raise StrictCausalBaselineError(
                f"Missing reference model configuration for {model_name!r}."
            )
        if not bool(model_config_raw.get("enabled", True)):
            continue

        for seed in seeds:
            print(
                f"T12b model={model_name} seed={seed}: training",
                flush=True,
            )
            set_global_seed(seed)
            model = build_model(
                model_name,
                model_config_raw,
                seed=seed,
                predictors=predictors,
            )

            fit_start = time.perf_counter()
            model.fit(x_train, y_train)
            fit_seconds = time.perf_counter() - fit_start

            validation_scores, validation_seconds = _timed_predict(
                model,
                validation_frame,
                predictors,
            )
            threshold = select_threshold(
                y_validation,
                validation_scores,
            )

            split_scores: dict[str, np.ndarray] = {
                "validation": validation_scores,
            }
            inference_seconds: dict[str, float] = {
                "validation": validation_seconds,
            }

            for split in ("test_near", "test_far"):
                scores, elapsed = _timed_predict(
                    model,
                    split_frames[split],
                    predictors,
                )
                split_scores[split] = scores
                inference_seconds[split] = elapsed

            efficiency_rows.append(
                EfficiencyRow(
                    model=model_name,
                    seed=seed,
                    train_samples=len(train_frame),
                    fit_seconds=fit_seconds,
                    validation_samples=len(validation_frame),
                    validation_inference_seconds=validation_seconds,
                    validation_samples_per_second=_throughput(
                        len(validation_frame),
                        validation_seconds,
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
                    full_frame["address"].astype(str).isin(novel_by_split[split]).to_numpy()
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
                        raise StrictCausalBaselineError(
                            f"Evaluation scope is empty: split={split}, scope={evaluation_scope}."
                        )

                    evaluation_frame = full_frame.loc[mask]
                    scores = full_scores[mask]
                    y_true = evaluation_frame["target"].to_numpy(dtype=np.int8)

                    if np.unique(y_true).size != 2:
                        raise StrictCausalBaselineError(
                            "Evaluation scope must contain both classes: "
                            f"split={split}, scope={evaluation_scope}."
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

                    prediction_path = predictions_dir / (
                        f"{model_name}_seed_{seed}_{split}_{evaluation_scope}.csv"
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
                f"T12b model={model_name} seed={seed}: COMPLETED (fit={fit_seconds:.3f}s)",
                flush=True,
            )

    metrics_frame = pd.DataFrame([asdict(row) for row in metric_rows])
    efficiency_frame = pd.DataFrame([asdict(row) for row in efficiency_rows])

    expected_metric_rows = 3 * len(seeds) * 3 * 2
    if len(metrics_frame) != expected_metric_rows:
        raise StrictCausalBaselineError(
            f"Expected {expected_metric_rows} metric rows, got {len(metrics_frame)}."
        )

    expected_efficiency_rows = 3 * len(seeds)
    if len(efficiency_frame) != expected_efficiency_rows:
        raise StrictCausalBaselineError(
            f"Expected {expected_efficiency_rows} efficiency rows, got {len(efficiency_frame)}."
        )

    metrics_frame.to_csv(metrics_path, index=False)
    efficiency_frame.to_csv(efficiency_path, index=False)

    manifest = {
        "status": "COMPLETED",
        "task": "T12b",
        "regime": "STRICT_CAUSAL",
        "config": str(config_path.relative_to(PROJECT_ROOT)),
        "config_sha256": file_sha256(config_path),
        "reference_experiment_config": str(reference_config_path.relative_to(PROJECT_ROOT)),
        "reference_experiment_config_sha256": file_sha256(reference_config_path),
        "modeling_index_sha256": file_sha256(modeling_index_path),
        "strict_causal_snapshots_sha256": file_sha256(snapshot_path),
        "strict_causal_audit_sha256": file_sha256(audit_path),
        "strict_causal_audit_status": audit.get("status"),
        "scientific_freeze_ready": audit.get("scientific_freeze_ready"),
        "predictor_count": len(predictors),
        "predictors": predictors,
        "seeds": seeds,
        "models": list(MODEL_ORDER),
        "calibration": {
            "ece_bins": ece_bins,
            "ece_binning": "equal_width",
        },
        "threshold_policy": (
            "Selected once on full validation by maximum malicious-class F1 "
            "and reused unchanged for validation, TestNear, TestFar, "
            "temporal_all, and novel_wallet scopes."
        ),
        "evaluation_scopes": {
            "temporal_all": "All labeled canonical observations in each future split.",
            "novel_wallet": (
                "Labeled observations whose wallet address has not appeared "
                "in any chronologically earlier canonical split."
            ),
        },
        "efficiency_policy": (
            "Wall-clock fit and full-split predict_proba timings measured "
            "with time.perf_counter; novel-wallet metrics reuse the same "
            "full-split probability vector and are not timed separately."
        ),
        "metrics": str(metrics_path.relative_to(PROJECT_ROOT)),
        "efficiency": str(efficiency_path.relative_to(PROJECT_ROOT)),
        "predictions": str(predictions_dir.relative_to(PROJECT_ROOT)),
    }

    write_json_manifest(manifest_path, manifest)

    return metrics_frame


def main() -> None:
    """CLI entry point."""
    run_training_cli(
        description="Train T12b classical baselines on frozen strict-causal Elliptic++ features.",
        default_config="configs/experiments/strict_causal_classical_baselines.yaml",
        runner=run_strict_causal_baselines,
        completed_message="T12b strict causal classical baselines: COMPLETED",
        summary_group_columns=("model", "split", "evaluation_scope"),
    )


if __name__ == "__main__":
    main()
