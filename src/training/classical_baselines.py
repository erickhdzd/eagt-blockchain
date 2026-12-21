"""Train leakage-controlled classical baselines on Elliptic++ Actors."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.audit.dataset_audit import resolve_feature_columns, resolve_project_path
from src.training.classical_common import (
    MODEL_ORDER,
    ClassicalModelingError,
    MetricRow,
    build_model,
    chronological_novel_wallets,
    evaluate_scores,
    load_yaml,
    project_path,
    required_mapping,
    select_threshold,
)
from src.training.classical_common import (
    expected_calibration_error as _expected_calibration_error,
)
from src.utils.paths import PROJECT_ROOT
from src.utils.reproducibility import file_sha256, set_global_seed

ClassicalBaselineError = ClassicalModelingError


def expected_calibration_error(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    n_bins: int = 15,
) -> float:
    """Backward-compatible public wrapper for the canonical ECE helper."""
    return _expected_calibration_error(
        y_true,
        scores,
        n_bins=n_bins,
    )


def _dataset_feature_path(dataset_config: Mapping[str, Any]) -> Path:
    dataset = required_mapping(dataset_config, "dataset")
    schema = required_mapping(dataset_config, "schema")
    features = required_mapping(schema, "features")

    root_value = dataset.get("root")
    file_value = features.get("file")
    if not isinstance(root_value, str):
        raise ClassicalBaselineError("Missing string 'dataset.root'.")
    if not isinstance(file_value, str):
        raise ClassicalBaselineError("Missing string 'schema.features.file'.")

    return resolve_project_path(root_value) / file_value


def _feature_columns(
    feature_path: Path,
    dataset_config: Mapping[str, Any],
) -> tuple[str, str, list[str]]:
    schema = required_mapping(dataset_config, "schema")
    features = required_mapping(schema, "features")

    address_candidates_raw = features.get("address_column_candidates", ["address"])
    timestep_candidates_raw = features.get(
        "timestep_column_candidates",
        ["time_step", "timestep", "time step", "Time step"],
    )
    if not isinstance(address_candidates_raw, Sequence) or isinstance(
        address_candidates_raw, (str, bytes)
    ):
        raise ClassicalBaselineError("Feature address-column candidates must be a sequence.")
    if not isinstance(timestep_candidates_raw, Sequence) or isinstance(
        timestep_candidates_raw, (str, bytes)
    ):
        raise ClassicalBaselineError("Feature timestep-column candidates must be a sequence.")

    _, address_column, timestep_column, predictors = resolve_feature_columns(
        feature_path,
        [str(value) for value in address_candidates_raw],
        [str(value) for value in timestep_candidates_raw],
    )
    if len(predictors) != 55:
        raise ClassicalBaselineError(
            f"Expected 55 behavioral predictor columns, found {len(predictors)}."
        )
    return address_column, timestep_column, predictors


def load_supervised_dataset(
    feature_path: Path,
    modeling_index_path: Path,
    dataset_config: Mapping[str, Any],
    *,
    chunk_size: int,
) -> tuple[pd.DataFrame, list[str]]:
    """Build the supervised modeling frame from canonical frozen observations."""
    index_dtypes: dict[str, str] = {
        "modeling_row_id": "int64",
        "row_id": "int64",
        "address": "string",
        "timestep": "int64",
        "split": "string",
        "label": "string",
        "is_labeled": "int64",
    }
    index_frame = pd.read_csv(modeling_index_path, dtype=index_dtypes)
    supervised_index = index_frame.loc[
        index_frame["is_labeled"] == 1,
        ["modeling_row_id", "address", "timestep", "split", "label"],
    ].copy()

    if supervised_index.duplicated(subset=["address", "timestep"]).any():
        raise ClassicalBaselineError("Frozen modeling index contains duplicate supervised keys.")

    address_column, timestep_column, predictors = _feature_columns(feature_path, dataset_config)

    required_keys = {
        (str(address), int(timestep))
        for address, timestep in zip(
            supervised_index["address"].tolist(),
            supervised_index["timestep"].tolist(),
            strict=True,
        )
    }
    found_keys: set[tuple[str, int]] = set()
    frames: list[pd.DataFrame] = []

    usecols = [address_column, timestep_column, *predictors]
    for chunk in pd.read_csv(
        feature_path,
        usecols=usecols,
        chunksize=chunk_size,
    ):
        chunk[address_column] = chunk[address_column].astype("string")
        numeric_timestep = pd.to_numeric(
            chunk[timestep_column],
            errors="raise",
        )
        chunk[timestep_column] = pd.Series(
            numeric_timestep,
            index=chunk.index,
            dtype="int64",
        )

        key_series = list(
            zip(
                chunk[address_column].astype(str).tolist(),
                chunk[timestep_column].tolist(),
                strict=True,
            )
        )
        keep_mask: list[bool] = []
        for key_raw in key_series:
            key = (str(key_raw[0]), int(key_raw[1]))
            keep = key in required_keys and key not in found_keys
            keep_mask.append(keep)
            if keep:
                found_keys.add(key)

        selected = chunk.loc[keep_mask].copy()
        if not selected.empty:
            frames.append(selected)

    missing_keys = required_keys.difference(found_keys)
    if missing_keys:
        example = next(iter(missing_keys))
        raise ClassicalBaselineError(
            "Some frozen supervised observations were not found in features; "
            f"example={example!r}, missing={len(missing_keys)}."
        )

    features_frame = pd.concat(frames, ignore_index=True)
    features_frame = features_frame.rename(
        columns={
            address_column: "address",
            timestep_column: "timestep",
        }
    )

    merged = supervised_index.merge(
        features_frame,
        on=["address", "timestep"],
        how="left",
        validate="one_to_one",
    )
    if len(merged) != len(supervised_index):
        raise ClassicalBaselineError("Supervised feature merge changed row count.")

    for column in predictors:
        merged[column] = pd.to_numeric(merged[column], errors="coerce")

    return merged, predictors


def run_classical_baselines(
    config_path: Path = (PROJECT_ROOT / "configs/experiments/classical_baselines.yaml"),
) -> pd.DataFrame:
    """Train all configured classical baselines across frozen seeds."""
    config = load_yaml(config_path)

    dataset_config_path = project_path(config.get("dataset_config"))
    modeling_config_path = project_path(config.get("modeling_index_config"))
    dataset_config = load_yaml(dataset_config_path)
    modeling_config = load_yaml(modeling_config_path)

    modeling_outputs = required_mapping(modeling_config, "outputs")
    modeling_index_path = project_path(modeling_outputs.get("modeling_assignments"))

    feature_path = _dataset_feature_path(dataset_config)
    audit = dataset_config.get("audit")
    chunk_size = int(audit.get("chunk_size", 100_000)) if isinstance(audit, Mapping) else 100_000

    frame, predictors = load_supervised_dataset(
        feature_path,
        modeling_index_path,
        dataset_config,
        chunk_size=chunk_size,
    )

    all_index = pd.read_csv(
        modeling_index_path,
        usecols=["address", "split"],
        dtype={"address": "string", "split": "string"},
    )
    novel_wallets_by_split = chronological_novel_wallets(all_index)

    labels = required_mapping(config, "labels")
    illicit_label = str(labels.get("illicit", "1"))
    licit_label = str(labels.get("licit", "2"))

    if not frame["label"].isin([illicit_label, licit_label]).all():
        raise ClassicalBaselineError("Supervised frame contains a non-binary class label.")
    frame["target"] = (frame["label"] == illicit_label).astype("int8")

    split_frames = {
        split: frame.loc[frame["split"] == split].copy()
        for split in ("train", "validation", "test_near", "test_far")
    }
    for split, split_frame in split_frames.items():
        if split_frame.empty:
            raise ClassicalBaselineError(f"Split {split!r} is empty.")

    reproducibility = required_mapping(config, "reproducibility")
    raw_seeds = reproducibility.get("seeds")
    if not isinstance(raw_seeds, Sequence) or isinstance(raw_seeds, (str, bytes)) or not raw_seeds:
        raise ClassicalBaselineError("'reproducibility.seeds' must be a sequence.")
    seeds = [int(seed) for seed in raw_seeds]

    models = required_mapping(config, "models")
    calibration = required_mapping(config, "calibration")
    ece_bins = int(calibration.get("ece_bins", 15))
    if ece_bins < 2:
        raise ClassicalBaselineError("'calibration.ece_bins' must be at least 2.")

    outputs = required_mapping(config, "outputs")
    metrics_path = project_path(outputs.get("metrics"))
    predictions_dir = project_path(outputs.get("predictions"))
    manifest_path = project_path(outputs.get("manifest"))

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    metric_rows: list[MetricRow] = []

    train_frame = split_frames["train"]
    validation_frame = split_frames["validation"]
    x_train = train_frame[predictors]
    y_train = train_frame["target"].to_numpy(dtype=np.int8)
    x_validation = validation_frame[predictors]
    y_validation = validation_frame["target"].to_numpy(dtype=np.int8)

    for model_name in MODEL_ORDER:
        model_config_raw = models.get(model_name)
        if not isinstance(model_config_raw, Mapping):
            raise ClassicalBaselineError(f"Missing model configuration for {model_name!r}.")
        if not bool(model_config_raw.get("enabled", True)):
            continue

        for seed in seeds:
            set_global_seed(seed)
            model = build_model(
                model_name,
                model_config_raw,
                seed=seed,
                predictors=predictors,
            )
            model.fit(x_train, y_train)

            validation_scores = np.asarray(
                model.predict_proba(x_validation)[:, 1],
                dtype=np.float64,
            )
            threshold = select_threshold(y_validation, validation_scores)

            for split in ("validation", "test_near", "test_far"):
                full_frame = split_frames[split]
                evaluation_frames = {
                    "temporal_all": full_frame,
                    "novel_wallet": full_frame.loc[
                        full_frame["address"].astype(str).isin(novel_wallets_by_split[split])
                    ].copy(),
                }

                for evaluation_scope, evaluation_frame in evaluation_frames.items():
                    if evaluation_frame.empty:
                        raise ClassicalBaselineError(
                            f"Evaluation scope is empty: split={split}, scope={evaluation_scope}."
                        )
                    if evaluation_frame["target"].nunique() != 2:
                        raise ClassicalBaselineError(
                            "Evaluation scope must contain both classes: "
                            f"split={split}, scope={evaluation_scope}."
                        )

                    scores = np.asarray(
                        model.predict_proba(evaluation_frame[predictors])[:, 1],
                        dtype=np.float64,
                    )
                    y_true = evaluation_frame["target"].to_numpy(dtype=np.int8)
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
                    ).to_csv(prediction_path, index=False)

    metrics_frame = pd.DataFrame([asdict(row) for row in metric_rows])
    metrics_frame.to_csv(metrics_path, index=False)

    manifest = {
        "status": "COMPLETED",
        "config": str(config_path.relative_to(PROJECT_ROOT)),
        "config_sha256": file_sha256(config_path),
        "dataset_config_sha256": file_sha256(dataset_config_path),
        "modeling_index_config_sha256": file_sha256(modeling_config_path),
        "modeling_index_sha256": file_sha256(modeling_index_path),
        "feature_file_sha256": file_sha256(feature_path),
        "predictor_count": len(predictors),
        "predictors": predictors,
        "seeds": seeds,
        "calibration": {
            "ece_bins": ece_bins,
            "ece_binning": "equal_width",
        },
        "evaluation_scopes": {
            "temporal_all": "All labeled canonical observations in each future split.",
            "novel_wallet": (
                "Labeled observations whose wallet address has not appeared "
                "in any chronologically earlier canonical split."
            ),
        },
        "threshold_policy": (
            "Selected once on full validation by maximum malicious-class F1 "
            "and reused unchanged for all future splits and evaluation scopes."
        ),
        "metrics": str(metrics_path.relative_to(PROJECT_ROOT)),
        "predictions": str(predictions_dir.relative_to(PROJECT_ROOT)),
    }
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")

    return metrics_frame


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Train leakage-controlled Elliptic++ classical baselines."
    )
    parser.add_argument(
        "--config",
        default="configs/experiments/classical_baselines.yaml",
        help="Project-root-relative experiment configuration path.",
    )
    args = parser.parse_args()
    config_path = Path(args.config)
    if config_path.is_absolute():
        raise ClassicalBaselineError("Absolute configuration paths are forbidden.")

    metrics = run_classical_baselines(PROJECT_ROOT / config_path)
    print("Classical baselines: COMPLETED")
    print(f"Metric rows: {len(metrics)}")
    summary = (
        metrics.groupby(
            ["model", "split", "evaluation_scope"],
            as_index=False,
        )["pr_auc"]
        .agg(["mean", "std"])
        .reset_index()
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
