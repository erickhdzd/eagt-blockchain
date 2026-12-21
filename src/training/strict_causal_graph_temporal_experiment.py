"""T18 strict-causal GraphSAGE + Temporal Transformer experiment."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.training.classical_common import (
    MetricRow,
    project_path,
    required_mapping,
    select_threshold,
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
    load_temporal_graph_data,
)
from src.training.strict_causal_graph_temporal_training import (
    JointGraphTemporalProtocol,
    predict_joint_frame,
    select_learning_rate_for_seed,
    validate_protocol,
)
from src.training.strict_causal_temporal_common import (
    CausalSequenceIndex,
    fit_sequence_standardization,
)
from src.training.strict_causal_temporal_transformer import (
    training_address_universe,
)


class StrictCausalGraphTemporalExperimentError(StrictCausalTrainingError):
    """Raised when the frozen T18 experiment contract is violated."""


@dataclass(frozen=True, slots=True)
class GraphTemporalEfficiencyRow(StrictCausalEfficiencyRow):
    """T18 efficiency, optimization, and device metadata."""

    parameter_count: int
    best_epoch: int
    trained_epochs: int
    best_validation_pr_auc: float
    selected_learning_rate: float
    selection_fit_seconds: float
    device: str
    peak_gpu_memory_bytes: int


def _require_exact(
    actual: object,
    expected: object,
    *,
    label: str,
) -> None:
    if actual != expected:
        raise StrictCausalGraphTemporalExperimentError(
            f"{label} does not match the frozen T18 contract."
        )


def _required_string(
    mapping: Mapping[str, Any],
    key: str,
    *,
    label: str,
) -> str:
    """Return one required non-empty configuration string."""
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise StrictCausalGraphTemporalExperimentError(f"{label} must be a non-empty string.")
    return value


def _load_t17_gate(
    path: Path,
    *,
    expected_status: str,
    expected_gate: str,
) -> dict[str, Any]:
    """Validate the frozen T17 result audit required by T18."""
    if not path.is_file():
        raise StrictCausalGraphTemporalExperimentError("T17 results audit file does not exist.")

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise StrictCausalGraphTemporalExperimentError(
            "T17 results audit is not valid JSON."
        ) from exc

    if not isinstance(payload, dict):
        raise StrictCausalGraphTemporalExperimentError(
            "T17 results audit must contain a JSON object."
        )

    status = payload.get("status")
    if status != expected_status:
        raise StrictCausalGraphTemporalExperimentError(
            "T17 results audit status does not match the frozen T18 prerequisite."
        )

    gate = payload.get("t18_gate")
    if gate != expected_gate:
        raise StrictCausalGraphTemporalExperimentError("T17 results audit does not unblock T18.")

    return payload


def protocol_from_config(
    graph: Mapping[str, Any],
    temporal: Mapping[str, Any],
    preprocessing: Mapping[str, Any],
    model: Mapping[str, Any],
    calibration: Mapping[str, Any],
) -> tuple[JointGraphTemporalProtocol, int, str]:
    """Validate configuration and return the frozen T18 protocol."""

    frozen_pairs = (
        (graph.get("train_cutoff"), 30, "graph.train_cutoff"),
        (
            graph.get("add_reverse_edges"),
            True,
            "graph.add_reverse_edges",
        ),
        (
            graph.get("include_self_loops"),
            True,
            "graph.include_self_loops",
        ),
        (
            temporal.get("sequence_length"),
            16,
            "temporal.sequence_length",
        ),
        (
            temporal.get("history_scope"),
            "same_address",
            "temporal.history_scope",
        ),
        (
            temporal.get("history_policy"),
            "snapshots_lte_prediction_time",
            "temporal.history_policy",
        ),
        (
            temporal.get("truncation"),
            "most_recent",
            "temporal.truncation",
        ),
        (
            temporal.get("padding"),
            "left_zero",
            "temporal.padding",
        ),
        (
            temporal.get("current_state_included"),
            True,
            "temporal.current_state_included",
        ),
        (
            temporal.get("future_snapshot_backfill"),
            False,
            "temporal.future_snapshot_backfill",
        ),
        (
            preprocessing.get("standardize"),
            True,
            "preprocessing.standardize",
        ),
        (
            preprocessing.get("fit_on"),
            "unique_train_address_states_lte_t30",
            "preprocessing.fit_on",
        ),
        (
            preprocessing.get("preserve_padding_zero"),
            True,
            "preprocessing.preserve_padding_zero",
        ),
        (model.get("input_dim"), 9, "model.input_dim"),
        (
            tuple(model.get("graph_hidden_dims", ())),
            (64, 32),
            "model.graph_hidden_dims",
        ),
        (
            float(model.get("graph_dropout", -1.0)),
            0.20,
            "model.graph_dropout",
        ),
        (
            model.get("temporal_d_model"),
            64,
            "model.temporal_d_model",
        ),
        (
            model.get("temporal_num_heads"),
            4,
            "model.temporal_num_heads",
        ),
        (
            model.get("temporal_num_layers"),
            2,
            "model.temporal_num_layers",
        ),
        (
            model.get("temporal_dim_feedforward"),
            128,
            "model.temporal_dim_feedforward",
        ),
        (
            float(model.get("temporal_dropout", -1.0)),
            0.20,
            "model.temporal_dropout",
        ),
        (
            model.get("fusion_hidden_dim"),
            64,
            "model.fusion_hidden_dim",
        ),
        (
            float(model.get("fusion_dropout", -1.0)),
            0.20,
            "model.fusion_dropout",
        ),
        (
            model.get("batch_size"),
            2048,
            "model.batch_size",
        ),
        (
            model.get("optimizer"),
            "adamw",
            "model.optimizer",
        ),
        (
            model.get("loss"),
            "weighted_bce",
            "model.loss",
        ),
        (
            tuple(
                float(value)
                for value in model.get(
                    "candidate_learning_rates",
                    (),
                )
            ),
            (3.0e-4, 1.0e-3),
            "model.candidate_learning_rates",
        ),
        (
            float(model.get("weight_decay", -1.0)),
            1.0e-4,
            "model.weight_decay",
        ),
        (
            model.get("max_epochs"),
            100,
            "model.max_epochs",
        ),
        (
            model.get("patience"),
            12,
            "model.patience",
        ),
        (
            float(model.get("min_delta", -1.0)),
            1.0e-4,
            "model.min_delta",
        ),
        (
            float(model.get("gradient_clip_norm", -1.0)),
            5.0,
            "model.gradient_clip_norm",
        ),
        (
            calibration.get("ece_binning"),
            "equal_width",
            "calibration.ece_binning",
        ),
        (
            calibration.get("ece_bins"),
            15,
            "calibration.ece_bins",
        ),
    )

    for actual, expected, label in frozen_pairs:
        _require_exact(
            actual,
            expected,
            label=label,
        )

    protocol = JointGraphTemporalProtocol(
        input_dim=int(model["input_dim"]),
        graph_hidden_dims=tuple(int(value) for value in model["graph_hidden_dims"]),
        graph_dropout=float(model["graph_dropout"]),
        sequence_length=int(temporal["sequence_length"]),
        temporal_d_model=int(model["temporal_d_model"]),
        temporal_num_heads=int(model["temporal_num_heads"]),
        temporal_num_layers=int(model["temporal_num_layers"]),
        temporal_dim_feedforward=int(model["temporal_dim_feedforward"]),
        temporal_dropout=float(model["temporal_dropout"]),
        fusion_hidden_dim=int(model["fusion_hidden_dim"]),
        fusion_dropout=float(model["fusion_dropout"]),
        temporal_batch_size=int(model["batch_size"]),
        max_epochs=int(model["max_epochs"]),
        patience=int(model["patience"]),
        min_delta=float(model["min_delta"]),
        candidate_learning_rates=tuple(float(value) for value in model["candidate_learning_rates"]),
        weight_decay=float(model["weight_decay"]),
        gradient_clip_norm=float(model["gradient_clip_norm"]),
        add_reverse_edges=bool(graph["add_reverse_edges"]),
        include_self_loops=bool(graph["include_self_loops"]),
    )
    validate_protocol(protocol)

    return (
        protocol,
        int(calibration["ece_bins"]),
        str(model.get("device", "auto")),
    )


def _predictor_tuple(
    expected: Mapping[str, Any],
) -> tuple[str, ...]:
    raw = expected.get("predictors")

    if not isinstance(raw, list):
        raise StrictCausalGraphTemporalExperimentError("expected.predictors must be a list.")

    if not raw or not all(isinstance(value, str) for value in raw):
        raise StrictCausalGraphTemporalExperimentError(
            "expected.predictors must contain non-empty strings."
        )

    predictors = tuple(raw)

    _require_exact(
        len(predictors),
        int(
            expected.get(
                "predictor_count",
                -1,
            )
        ),
        label="expected.predictor_count",
    )
    _require_exact(
        len(predictors),
        9,
        label="T18 predictor count",
    )

    return predictors


def _chronological_split_frames(
    split_frames: Mapping[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    ordered: dict[str, pd.DataFrame] = {}

    for split in (
        "train",
        "validation",
        "test_near",
        "test_far",
    ):
        frame = split_frames[split]

        required_columns = {
            "timestep",
            "modeling_row_id",
        }
        missing = required_columns - set(frame.columns)
        if missing:
            raise StrictCausalGraphTemporalExperimentError(
                f"T18 split {split!r} is missing columns: {sorted(missing)}."
            )

        ordered[split] = frame.sort_values(
            ["timestep", "modeling_row_id"],
            kind="stable",
        ).reset_index(drop=True)

    return ordered


def run_strict_causal_graph_temporal(
    config_path: Path = Path("configs/experiments/strict_causal_graph_temporal.yaml"),
) -> pd.DataFrame:
    """Train and evaluate the frozen T18 graph-temporal model."""

    experiment = load_strict_causal_experiment(config_path)

    sections = {
        name: dict(
            required_mapping(
                experiment.config,
                name,
            )
        )
        for name in (
            "inputs",
            "outputs",
            "expected",
            "graph",
            "temporal",
            "preprocessing",
            "model",
            "calibration",
        )
    }

    inputs = sections["inputs"]
    outputs = sections["outputs"]
    expected = sections["expected"]

    experiment_name = _required_string(
        experiment.config,
        "name",
        label="name",
    )
    metrics_output = _required_string(
        outputs,
        "metrics",
        label="outputs.metrics",
    )
    efficiency_output = _required_string(
        outputs,
        "efficiency",
        label="outputs.efficiency",
    )
    selection_output = _required_string(
        outputs,
        "selection",
        label="outputs.selection",
    )
    predictions_output = _required_string(
        outputs,
        "predictions",
        label="outputs.predictions",
    )

    (
        protocol,
        ece_bins,
        device_name,
    ) = protocol_from_config(
        sections["graph"],
        sections["temporal"],
        sections["preprocessing"],
        sections["model"],
        sections["calibration"],
    )

    predictors = _predictor_tuple(expected)

    snapshot_path = project_path(inputs.get("strict_causal_snapshots"))
    edge_path = project_path(inputs.get("strict_causal_temporal_edges"))
    strict_audit_path = project_path(inputs.get("strict_causal_audit"))
    t17_audit_path = project_path(inputs.get("t17_results_audit"))

    load_and_validate_audit(
        strict_audit_path,
        {
            "audit_status": expected.get(
                "strict_causal_audit_status",
                "PASSED",
            ),
            "scientific_freeze_ready": True,
            "predictors": list(predictors),
        },
    )
    _load_t17_gate(
        t17_audit_path,
        expected_status=_required_string(
            expected,
            "t17_results_audit_status",
            label="expected.t17_results_audit_status",
        ),
        expected_gate=_required_string(
            expected,
            "t18_gate",
            label="expected.t18_gate",
        ),
    )

    (
        modeling_index_path,
        _,
        novel_by_split,
        raw_split_frames,
    ) = prepare_supervised_splits(
        experiment.reference_config,
        snapshot_path,
        predictors,
    )
    split_frames = _chronological_split_frames(raw_split_frames)

    _, modeling_index = load_modeling_index_from_reference(experiment.reference_config)

    graph_data = load_temporal_graph_data(
        snapshot_path,
        edge_path,
        modeling_index,
        list(predictors),
    )

    snapshots = pd.read_csv(
        snapshot_path,
        usecols=[
            "address",
            "timestep",
            *predictors,
        ],
    )

    sequence_index = CausalSequenceIndex(
        snapshots,
        predictors,
    )

    train_addresses = training_address_universe(
        modeling_index,
        train_cutoff=30,
    )

    sequence_mean, sequence_scale = fit_sequence_standardization(
        snapshots,
        train_addresses,
        predictors,
        train_cutoff=30,
    )

    (
        metrics_path,
        efficiency_path,
        predictions_dir,
        manifest_path,
    ) = prepare_strict_causal_output_paths(outputs)

    selection_path = project_path(selection_output)
    selection_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    seeds = frozen_seeds(experiment.reference_config)
    expected_seeds = [
        42,
        123,
        2026,
        2027,
        2028,
    ]
    if seeds != expected_seeds:
        raise StrictCausalGraphTemporalExperimentError(
            f"T18 requires the frozen seed order {expected_seeds}; got {seeds}."
        )

    device = resolve_torch_device(device_name)
    device_label = str(device)

    y_validation = split_frames["validation"]["target"].to_numpy(dtype=np.int8)

    metric_rows: list[MetricRow] = []
    efficiency_rows: list[GraphTemporalEfficiencyRow] = []
    selection_rows: list[dict[str, object]] = []

    for seed in seeds:
        print(
            f"T18 model=graph_temporal seed={seed}: validation-only LR selection",
            flush=True,
        )

        selection = select_learning_rate_for_seed(
            train_frame=split_frames["train"],
            validation_frame=split_frames["validation"],
            target_column="target",
            graph_data=graph_data,
            sequence_index=sequence_index,
            sequence_mean=sequence_mean,
            sequence_scale=sequence_scale,
            protocol=protocol,
            seed=seed,
            device=device,
        )
        training = selection.training

        selection_fit_seconds = sum(row.fit_seconds for row in selection.candidates)

        for row in selection.candidates:
            selection_rows.append(
                {
                    **asdict(row),
                    "selected": (row.learning_rate == training.learning_rate),
                }
            )

        scores_by_split: dict[
            str,
            np.ndarray,
        ] = {}
        seconds_by_split: dict[
            str,
            float,
        ] = {}

        for split in (
            "validation",
            "test_near",
            "test_far",
        ):
            scores, elapsed = predict_joint_frame(
                training.model,
                frame=split_frames[split],
                graph_data=graph_data,
                sequence_index=sequence_index,
                sequence_mean=sequence_mean,
                sequence_scale=sequence_scale,
                protocol=protocol,
                device=device,
            )
            scores_by_split[split] = scores
            seconds_by_split[split] = elapsed

        threshold = select_threshold(
            y_validation,
            scores_by_split["validation"],
        )

        for split in (
            "validation",
            "test_near",
            "test_far",
        ):
            append_binary_evaluation_rows(
                metric_rows,
                model_name="graph_temporal",
                seed=seed,
                split=split,
                full_frame=(split_frames[split]),
                full_scores=(scores_by_split[split]),
                novel_wallets=(novel_by_split[split]),
                threshold=threshold,
                ece_bins=ece_bins,
                predictions_dir=predictions_dir,
            )

        efficiency_rows.append(
            GraphTemporalEfficiencyRow(
                model="graph_temporal",
                seed=seed,
                train_samples=len(split_frames["train"]),
                fit_seconds=training.fit_seconds,
                validation_samples=len(split_frames["validation"]),
                validation_inference_seconds=(seconds_by_split["validation"]),
                validation_samples_per_second=(
                    throughput(
                        len(split_frames["validation"]),
                        seconds_by_split["validation"],
                    )
                ),
                test_near_samples=len(split_frames["test_near"]),
                test_near_inference_seconds=(seconds_by_split["test_near"]),
                test_near_samples_per_second=(
                    throughput(
                        len(split_frames["test_near"]),
                        seconds_by_split["test_near"],
                    )
                ),
                test_far_samples=len(split_frames["test_far"]),
                test_far_inference_seconds=(seconds_by_split["test_far"]),
                test_far_samples_per_second=(
                    throughput(
                        len(split_frames["test_far"]),
                        seconds_by_split["test_far"],
                    )
                ),
                parameter_count=training.parameter_count,
                best_epoch=training.best_epoch,
                trained_epochs=training.trained_epochs,
                best_validation_pr_auc=training.best_validation_pr_auc,
                selected_learning_rate=training.learning_rate,
                selection_fit_seconds=selection_fit_seconds,
                device=device_label,
                peak_gpu_memory_bytes=training.peak_gpu_memory_bytes,
            )
        )

        print(
            "T18 "
            f"seed={seed} "
            f"lr={training.learning_rate:.4g} "
            f"best_epoch={training.best_epoch} "
            f"validation_pr_auc="
            f"{training.best_validation_pr_auc:.6f}",
            flush=True,
        )

    metrics_frame = pd.DataFrame([asdict(row) for row in metric_rows])
    efficiency_frame = pd.DataFrame([asdict(row) for row in efficiency_rows])
    selection_frame = pd.DataFrame(selection_rows)

    metrics_frame.to_csv(
        metrics_path,
        index=False,
    )
    efficiency_frame.to_csv(
        efficiency_path,
        index=False,
    )
    selection_frame.to_csv(
        selection_path,
        index=False,
    )

    write_json_manifest(
        manifest_path,
        {
            "experiment": experiment_name,
            "stage": "T18",
            "model": "graph_temporal",
            "scientific_role": "strict_causal_graph_temporal_fusion",
            "selection_metric": "validation_pr_auc",
            "selection_data": "validation_only",
            "threshold_selection": "validation_only",
            "candidate_learning_rates": list(protocol.candidate_learning_rates),
            "seeds": seeds,
            "predictors": list(predictors),
            "protocol": asdict(protocol),
            "ece_bins": ece_bins,
            "device": device_label,
            "modeling_index": modeling_index_path.relative_to(Path.cwd()).as_posix(),
            "outputs": {
                "metrics": metrics_output,
                "efficiency": efficiency_output,
                "selection": selection_output,
                "predictions": predictions_output,
            },
        },
    )

    return metrics_frame


def main() -> None:
    """CLI entry point."""

    run_training_cli(
        description="Train the T18 strict-causal GraphSAGE + Temporal Transformer model.",
        default_config="configs/experiments/strict_causal_graph_temporal.yaml",
        runner=run_strict_causal_graph_temporal,
        completed_message="T18 strict causal Graph-Temporal: COMPLETED",
        summary_group_columns=(
            "split",
            "evaluation_scope",
        ),
    )


if __name__ == "__main__":
    main()
