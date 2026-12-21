"""Train the T14 strict-causal GraphSAGE baseline."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.models.graphsage import GraphSAGEBinaryClassifier
from src.training.classical_common import (
    MetricRow,
    project_path,
    required_mapping,
    select_threshold,
)
from src.training.graph_neural_common import (
    predict_graph_nodes,
    train_full_batch_graph_classifier,
)
from src.training.neural_common import resolve_torch_device
from src.training.strict_causal_common import (
    StrictCausalEfficiencyRow,
    StrictCausalTrainingError,
    append_binary_evaluation_rows,
    frozen_seeds,
    load_and_validate_audit,
    load_modeling_index_from_reference,
    load_strict_causal_experiment,
    prepare_strict_causal_output_paths,
    prepare_supervised_splits,
    run_training_cli,
    throughput,
    write_json_manifest,
)
from src.training.strict_causal_graph_common import (
    CausalFeatureState,
    TemporalGraphData,
    collapse_training_targets,
    edge_index_at,
    load_temporal_graph_data,
    node_ids_for_frame,
)
from src.utils.paths import PROJECT_ROOT
from src.utils.reproducibility import file_sha256, set_global_seed


class StrictCausalGraphSAGEError(StrictCausalTrainingError):
    """Raised when T14 violates the frozen strict-causal graph protocol."""


@dataclass(frozen=True, slots=True)
class GraphSAGEEfficiencyRow(StrictCausalEfficiencyRow):
    """One T14 seed-specific timing and graph complexity record."""

    device: str
    parameter_count: int
    best_epoch: int
    trained_epochs: int
    best_validation_pr_auc: float
    graph_nodes: int
    train_graph_edges: int
    validation_graph_edges: int
    peak_gpu_memory_bytes: int


def _string_list(value: object, *, label: str) -> list[str]:
    """Require one non-string list of Python strings."""
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise StrictCausalGraphSAGEError(f"{label} must be a list of strings.")
    return list(value)


def _completed_t13_gate(
    path: Path,
    expected: dict[str, Any],
) -> dict[str, Any]:
    """Require the independently audited T13 result gate."""
    if not path.is_file():
        raise StrictCausalGraphSAGEError("T13 results audit report is missing.")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise StrictCausalGraphSAGEError("T13 results audit root must be a mapping.")
    if payload.get("status") != expected.get("status", "PASSED"):
        raise StrictCausalGraphSAGEError("T13 results audit has not passed.")
    if payload.get("t14_gate") != expected.get(
        "t14_gate",
        "UNBLOCKED",
    ):
        raise StrictCausalGraphSAGEError("T13 results audit has not unblocked T14.")
    if not payload.get("scientific_freeze_ready"):
        raise StrictCausalGraphSAGEError("T13 results are not marked freeze-ready.")
    return payload


def _future_scores(
    model: torch.nn.Module,
    future_frame: pd.DataFrame,
    graph_data: TemporalGraphData,
    *,
    add_reverse_edges: bool,
    include_self_loops: bool,
    device: torch.device,
) -> tuple[np.ndarray, dict[int, float]]:
    """Score each future observation using only its causal graph snapshot."""
    scores = np.empty(len(future_frame), dtype=np.float64)
    timings: dict[int, float] = {}
    state = CausalFeatureState(graph_data)

    working = future_frame.reset_index(drop=True).copy()
    working["_output_position"] = np.arange(
        len(working),
        dtype=np.int64,
    )
    timesteps = np.unique(working["timestep"].to_numpy(dtype=np.int64))

    for timestep_value in timesteps.tolist():
        timestep = int(timestep_value)
        timestep_frame = working.loc[working["timestep"] == timestep]
        features = state.advance_to(timestep)
        edges = edge_index_at(
            graph_data,
            timestep,
            add_reverse_edges=add_reverse_edges,
            include_self_loops=include_self_loops,
        )
        node_ids = node_ids_for_frame(timestep_frame, graph_data)
        timestep_scores, elapsed = predict_graph_nodes(
            model,
            features,
            edges,
            node_ids,
            device=device,
        )
        timings[timestep] = elapsed

        output_positions = timestep_frame["_output_position"].to_numpy(dtype=np.int64)
        scores[output_positions] = timestep_scores

    if not np.isfinite(scores).all():
        raise StrictCausalGraphSAGEError("T14 produced non-finite future probability scores.")
    return scores, timings


def _timing_sum(
    timings: dict[int, float],
    timesteps: pd.Series,
) -> float:
    """Sum one inference duration for every distinct timestep in a split."""
    unique_timesteps = np.unique(timesteps.to_numpy(dtype=np.int64))
    return float(sum(timings[int(timestep)] for timestep in unique_timesteps.tolist()))


def run_strict_causal_graphsage(
    config_path: Path = (PROJECT_ROOT / "configs/experiments/strict_causal_graphsage.yaml"),
) -> pd.DataFrame:
    """Train and evaluate T14 with frozen weights and causal graph exposure."""
    experiment = load_strict_causal_experiment(config_path)
    config = experiment.config
    reference_config_path = experiment.reference_config_path
    reference_config = experiment.reference_config
    sections = {
        name: required_mapping(config, name)
        for name in (
            "inputs",
            "outputs",
            "expected",
            "graph",
            "model",
            "calibration",
        )
    }
    inputs = sections["inputs"]
    outputs = sections["outputs"]
    expected = sections["expected"]
    graph_config = sections["graph"]
    model_config = sections["model"]
    calibration = sections["calibration"]

    snapshot_path = project_path(inputs.get("strict_causal_snapshots"))
    edge_path = project_path(inputs.get("strict_causal_temporal_edges"))
    strict_audit_path = project_path(inputs.get("strict_causal_audit"))
    t13_audit_path = project_path(inputs.get("t13_results_audit"))

    predictors = _string_list(
        expected.get("predictors"),
        label="expected.predictors",
    )
    if len(predictors) != 9:
        raise StrictCausalGraphSAGEError("T14 requires exactly the nine frozen causal predictors.")

    strict_expected = {
        "audit_status": expected.get(
            "strict_causal_audit_status",
            "PASSED",
        ),
        "scientific_freeze_ready": True,
        "predictors": predictors,
    }
    strict_audit = load_and_validate_audit(
        strict_audit_path,
        strict_expected,
    )
    t13_audit = _completed_t13_gate(
        t13_audit_path,
        {
            "status": expected.get(
                "t13_results_audit_status",
                "PASSED",
            ),
            "t14_gate": expected.get(
                "t14_gate",
                "UNBLOCKED",
            ),
        },
    )

    prepared = prepare_supervised_splits(
        reference_config,
        snapshot_path,
        predictors,
    )
    modeling_index_path, _, novel_by_split, split_frames = prepared
    _, index_frame = load_modeling_index_from_reference(reference_config)
    graph_data = load_temporal_graph_data(
        snapshot_path,
        edge_path,
        index_frame,
        predictors,
    )

    seeds = frozen_seeds(reference_config)
    train_cutoff = int(graph_config.get("train_cutoff", 30))
    validation_selection_timestep = int(
        graph_config.get(
            "validation_selection_timestep",
            34,
        )
    )
    if train_cutoff != 30 or validation_selection_timestep != 34:
        raise StrictCausalGraphSAGEError(
            "T14 v1 requires train cutoff T30 and validation selection T34."
        )

    add_reverse_edges = bool(graph_config.get("add_reverse_edges", True))
    include_self_loops = bool(graph_config.get("include_self_loops", False))

    hidden_dims = _int_list(
        model_config.get("hidden_dims"),
        label="model.hidden_dims",
    )
    if hidden_dims != [64, 32]:
        raise StrictCausalGraphSAGEError("T14 v1 hidden_dims are frozen to [64, 32].")
    dropout = float(model_config.get("dropout", 0.2))
    optimization_values = {
        "max_epochs": model_config.get("max_epochs", 100),
        "patience": model_config.get("patience", 12),
        "min_delta": model_config.get("min_delta", 1.0e-4),
        "learning_rate": model_config.get("learning_rate", 1.0e-3),
        "weight_decay": model_config.get("weight_decay", 1.0e-4),
        "gradient_clip_norm": model_config.get(
            "gradient_clip_norm",
            5.0,
        ),
    }
    max_epochs = int(optimization_values["max_epochs"])
    patience = int(optimization_values["patience"])
    min_delta = float(optimization_values["min_delta"])
    learning_rate = float(optimization_values["learning_rate"])
    weight_decay = float(optimization_values["weight_decay"])
    gradient_clip_norm = float(optimization_values["gradient_clip_norm"])
    if model_config.get("aggregation") != "mean":
        raise StrictCausalGraphSAGEError("T14 GraphSAGE aggregation is frozen to mean.")
    if model_config.get("loss") != "weighted_bce":
        raise StrictCausalGraphSAGEError("T14 v1 loss is frozen to weighted_bce.")

    ece_bins = int(calibration.get("ece_bins", 15))
    if ece_bins != 15:
        raise StrictCausalGraphSAGEError("T14 v1 requires 15 equal-width ECE bins.")

    device = resolve_torch_device(str(model_config.get("device", "auto")))

    train_state = CausalFeatureState(graph_data)
    train_features = train_state.snapshot(train_cutoff)
    train_edges = edge_index_at(
        graph_data,
        train_cutoff,
        add_reverse_edges=add_reverse_edges,
        include_self_loops=include_self_loops,
    )
    train_node_ids, train_targets = collapse_training_targets(
        split_frames["train"],
        graph_data,
    )

    validation_state = CausalFeatureState(graph_data)
    validation_features = validation_state.snapshot(validation_selection_timestep)
    validation_edges = edge_index_at(
        graph_data,
        validation_selection_timestep,
        add_reverse_edges=add_reverse_edges,
        include_self_loops=include_self_loops,
    )
    validation_selection_frame = (
        split_frames["validation"]
        .loc[split_frames["validation"]["timestep"] == validation_selection_timestep]
        .copy()
    )
    validation_node_ids = node_ids_for_frame(
        validation_selection_frame,
        graph_data,
    )
    validation_targets = validation_selection_frame["target"].to_numpy(dtype=np.int8)
    if np.unique(validation_targets).size != 2:
        raise StrictCausalGraphSAGEError(
            "T34 validation checkpoint slice must contain both classes."
        )

    output_paths = prepare_strict_causal_output_paths(outputs)
    metrics_path = output_paths[0]
    efficiency_path = output_paths[1]
    predictions_dir = output_paths[2]
    manifest_path = output_paths[3]

    future_frame = pd.concat(
        [
            split_frames["validation"],
            split_frames["test_near"],
            split_frames["test_far"],
        ],
        axis=0,
    )

    metric_rows: list[MetricRow] = []
    efficiency_rows: list[GraphSAGEEfficiencyRow] = []

    for seed in seeds:
        print(
            f"T14 model=graphsage seed={seed}: training",
            flush=True,
        )
        set_global_seed(seed)
        model = GraphSAGEBinaryClassifier(
            input_dim=len(predictors),
            hidden_dims=hidden_dims,
            dropout=dropout,
        )
        training = train_full_batch_graph_classifier(
            model,
            train_features,
            train_edges,
            train_node_ids,
            train_targets,
            validation_features,
            validation_edges,
            validation_node_ids,
            validation_targets,
            max_epochs=max_epochs,
            patience=patience,
            min_delta=min_delta,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            gradient_clip_norm=gradient_clip_norm,
            seed=seed,
            device=device,
        )

        if device.type == "cuda":
            torch.cuda.empty_cache()

        future_scores, timings = _future_scores(
            training.model,
            future_frame,
            graph_data,
            add_reverse_edges=add_reverse_edges,
            include_self_loops=include_self_loops,
            device=device,
        )
        score_series = pd.Series(
            future_scores,
            index=future_frame.index,
            dtype="float64",
        )
        validation_scores = score_series.loc[split_frames["validation"].index].to_numpy(
            dtype=np.float64
        )
        threshold = select_threshold(
            split_frames["validation"]["target"].to_numpy(dtype=np.int8),
            validation_scores,
        )

        split_scores: dict[str, np.ndarray] = {}
        split_seconds: dict[str, float] = {}
        for split in ("validation", "test_near", "test_far"):
            split_frame = split_frames[split]
            split_scores[split] = score_series.loc[split_frame.index].to_numpy(dtype=np.float64)
            split_seconds[split] = _timing_sum(
                timings,
                split_frame["timestep"],
            )

            append_binary_evaluation_rows(
                metric_rows,
                model_name="graphsage",
                seed=seed,
                split=split,
                full_frame=split_frame,
                full_scores=split_scores[split],
                novel_wallets=novel_by_split[split],
                threshold=threshold,
                ece_bins=ece_bins,
                predictions_dir=predictions_dir,
            )

        efficiency_rows.append(
            GraphSAGEEfficiencyRow(
                model="graphsage",
                seed=seed,
                device=training.device,
                parameter_count=training.parameter_count,
                best_epoch=training.best_epoch,
                trained_epochs=training.trained_epochs,
                best_validation_pr_auc=training.best_validation_pr_auc,
                graph_nodes=graph_data.node_count,
                train_graph_edges=int(train_edges.shape[1]),
                validation_graph_edges=int(validation_edges.shape[1]),
                peak_gpu_memory_bytes=training.peak_gpu_memory_bytes,
                train_samples=len(train_node_ids),
                fit_seconds=training.fit_seconds,
                validation_samples=len(split_frames["validation"]),
                validation_inference_seconds=split_seconds["validation"],
                validation_samples_per_second=throughput(
                    len(split_frames["validation"]),
                    split_seconds["validation"],
                ),
                test_near_samples=len(split_frames["test_near"]),
                test_near_inference_seconds=split_seconds["test_near"],
                test_near_samples_per_second=throughput(
                    len(split_frames["test_near"]),
                    split_seconds["test_near"],
                ),
                test_far_samples=len(split_frames["test_far"]),
                test_far_inference_seconds=split_seconds["test_far"],
                test_far_samples_per_second=throughput(
                    len(split_frames["test_far"]),
                    split_seconds["test_far"],
                ),
            )
        )

        print(
            "T14 model=graphsage "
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
    if len(metrics_frame) != len(seeds) * 3 * 2:
        raise StrictCausalGraphSAGEError("T14 metric row count differs from frozen protocol.")
    if len(efficiency_frame) != len(seeds):
        raise StrictCausalGraphSAGEError("T14 efficiency row count differs from frozen protocol.")

    metrics_frame.to_csv(metrics_path, index=False)
    efficiency_frame.to_csv(efficiency_path, index=False)

    manifest = {
        "status": "COMPLETED",
        "task": "T14",
        "regime": "STRICT_CAUSAL",
        "model": "graphsage",
        "config": str(config_path.relative_to(PROJECT_ROOT)),
        "config_sha256": file_sha256(config_path),
        "reference_experiment_config": str(reference_config_path.relative_to(PROJECT_ROOT)),
        "reference_experiment_config_sha256": file_sha256(reference_config_path),
        "modeling_index_sha256": file_sha256(modeling_index_path),
        "strict_causal_snapshots_sha256": file_sha256(snapshot_path),
        "strict_causal_temporal_edges_sha256": file_sha256(edge_path),
        "strict_causal_audit_sha256": file_sha256(strict_audit_path),
        "strict_causal_audit_status": strict_audit.get("status"),
        "t13_results_audit_sha256": file_sha256(t13_audit_path),
        "t13_results_audit_status": t13_audit.get("status"),
        "predictor_count": len(predictors),
        "predictors": predictors,
        "seeds": seeds,
        "graph_policy": {
            "train_cutoff": train_cutoff,
            "validation_selection_timestep": validation_selection_timestep,
            "future_graph_exposure": "edges_with_timestep_lte_prediction_time",
            "future_feature_exposure": "latest_causal_snapshot_lte_prediction_time",
            "pre_first_snapshot_context_features": "zeros",
            "add_reverse_edges": add_reverse_edges,
            "include_self_loops": include_self_loops,
            "unknown_nodes_as_context": True,
            "unknown_nodes_in_supervised_loss": False,
        },
        "architecture": {
            "hidden_dims": hidden_dims,
            "dropout": dropout,
            "aggregation": "mean",
        },
        "optimization": {
            "loss": "weighted_bce",
            "optimizer": "adamw",
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "max_epochs": max_epochs,
            "patience": patience,
            "min_delta": min_delta,
            "gradient_clip_norm": gradient_clip_norm,
            "early_stopping_metric": "t34_validation_pr_auc",
        },
        "calibration": {
            "ece_bins": ece_bins,
            "ece_binning": "equal_width",
        },
        "threshold_policy": (
            "Selected once from causally scored full Validation observations "
            "by maximum malicious-class F1 and reused unchanged on all scopes."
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
                "Homogeneous structural baseline over the nine frozen "
                "strict-causal actor predictors."
            ),
            "graph_information": True,
            "temporal_model": False,
            "external_evidence": False,
            "future_information": False,
            "next_gate": "T15_TRANSDUCTIVE_DIAGNOSTIC_AFTER_T14_AUDIT",
        },
    }
    write_json_manifest(manifest_path, manifest)
    return metrics_frame


def _int_list(
    value: object,
    *,
    label: str,
) -> list[int]:
    """Require one non-empty list of plain Python integers."""
    if not isinstance(value, list) or not value:
        raise StrictCausalGraphSAGEError(f"{label} must be a non-empty integer list.")
    result: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            raise StrictCausalGraphSAGEError(f"{label} must contain only integers.")
        result.append(item)
    return result


def main() -> None:
    """CLI entry point."""
    run_training_cli(
        description="Train the T14 leakage-controlled strict-causal GraphSAGE baseline.",
        default_config="configs/experiments/strict_causal_graphsage.yaml",
        runner=run_strict_causal_graphsage,
        completed_message="T14 strict causal GraphSAGE: COMPLETED",
        summary_group_columns=("split", "evaluation_scope"),
    )


if __name__ == "__main__":
    main()
