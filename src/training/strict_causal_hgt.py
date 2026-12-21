"""Train the T16 strict-causal heterogeneous HGT structural baseline."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.models.hgt import HGTBinaryClassifier
from src.training.classical_common import (
    MetricRow,
    project_path,
    required_mapping,
    select_threshold,
)
from src.training.graph_neural_common import (
    GraphTrainingResult,
    predict_selected_node_scores,
    train_full_batch_node_classifier,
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
    load_temporal_graph_data,
    node_ids_for_frame,
)
from src.training.strict_causal_hetero_graph_common import (
    HeterogeneousSnapshot,
    TemporalHeteroGraphData,
    heterogeneous_snapshot_at,
    load_temporal_hetero_graph_data,
    move_heterogeneous_snapshot,
)
from src.utils.paths import PROJECT_ROOT
from src.utils.reproducibility import file_sha256, set_global_seed


class StrictCausalHGTError(StrictCausalTrainingError):
    """Raised when T16 violates its frozen strict-causal HGT protocol."""


@dataclass(frozen=True, slots=True)
class HGTEfficiencyRow(StrictCausalEfficiencyRow):
    """One T16 seed-specific efficiency and graph complexity record."""

    device: str
    parameter_count: int
    best_epoch: int
    trained_epochs: int
    best_validation_pr_auc: float
    address_nodes: int
    train_transaction_nodes: int
    validation_transaction_nodes: int
    train_message_passing_edges: int
    validation_message_passing_edges: int
    peak_gpu_memory_bytes: int


@dataclass(frozen=True, slots=True)
class HGTProtocol:
    """Frozen T16 graph, architecture, optimization, and calibration controls."""

    cutoffs: tuple[int, int]
    architecture: tuple[int, int, int, float]
    optimization: tuple[int, int, float, float, float, float]
    ece_bins: int

    @property
    def train_cutoff(self) -> int:
        """Return the last training timestep."""
        return self.cutoffs[0]

    @property
    def validation_timestep(self) -> int:
        """Return the validation checkpoint timestep."""
        return self.cutoffs[1]

    @property
    def hidden_channels(self) -> int:
        """Return the HGT hidden width."""
        return self.architecture[0]

    @property
    def num_heads(self) -> int:
        """Return the number of HGT attention heads."""
        return self.architecture[1]

    @property
    def num_layers(self) -> int:
        """Return the number of HGT layers."""
        return self.architecture[2]

    @property
    def dropout(self) -> float:
        """Return the frozen dropout probability."""
        return self.architecture[3]

    @property
    def max_epochs(self) -> int:
        """Return the maximum training epochs."""
        return self.optimization[0]

    @property
    def patience(self) -> int:
        """Return the early-stopping patience."""
        return self.optimization[1]

    @property
    def min_delta(self) -> float:
        """Return the minimum PR-AUC improvement."""
        return self.optimization[2]

    @property
    def learning_rate(self) -> float:
        """Return the AdamW learning rate."""
        return self.optimization[3]

    @property
    def weight_decay(self) -> float:
        """Return the AdamW weight decay."""
        return self.optimization[4]

    @property
    def gradient_clip_norm(self) -> float:
        """Return the gradient clipping norm."""
        return self.optimization[5]


def _require_string_list(value: object, *, label: str) -> list[str]:
    """Require a list containing only strings."""
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise StrictCausalHGTError(f"{label} must be a list of strings.")
    return list(value)


def _load_t15_gate(path: Path) -> dict[str, Any]:
    """Require the independently audited T15 gate before T16."""
    if not path.is_file():
        raise StrictCausalHGTError("T15 results audit report is missing.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "status": "PASSED",
        "scientific_freeze_ready": True,
        "t16_gate": "UNBLOCKED",
    }
    if not isinstance(payload, dict) or any(
        payload.get(key) != value for key, value in expected.items()
    ):
        raise StrictCausalHGTError("T15 results audit has not safely unblocked T16.")
    return payload


def protocol_from_config(
    graph_config: dict[str, Any],
    model_config: dict[str, Any],
    calibration: dict[str, Any],
) -> HGTProtocol:
    """Parse and enforce the T16 v1 architecture/protocol freeze."""
    protocol = HGTProtocol(
        cutoffs=(
            int(str(graph_config.get("train_cutoff", 30))),
            int(str(graph_config.get("validation_selection_timestep", 34))),
        ),
        architecture=(
            int(str(model_config.get("hidden_channels", 32))),
            int(str(model_config.get("num_heads", 2))),
            int(str(model_config.get("num_layers", 2))),
            float(str(model_config.get("dropout", 0.2))),
        ),
        optimization=(
            int(str(model_config.get("max_epochs", 100))),
            int(str(model_config.get("patience", 12))),
            float(str(model_config.get("min_delta", 1.0e-4))),
            float(str(model_config.get("learning_rate", 1.0e-3))),
            float(str(model_config.get("weight_decay", 1.0e-4))),
            float(str(model_config.get("gradient_clip_norm", 5.0))),
        ),
        ece_bins=int(str(calibration.get("ece_bins", 15))),
    )
    frozen = (
        protocol.train_cutoff == 30
        and protocol.validation_timestep == 34
        and protocol.hidden_channels == 32
        and protocol.num_heads == 2
        and protocol.num_layers == 2
        and protocol.ece_bins == 15
    )
    if not frozen:
        raise StrictCausalHGTError("T16 v1 frozen topology or calibration settings changed.")
    if model_config.get("loss") != "weighted_bce":
        raise StrictCausalHGTError("T16 loss must be weighted_bce.")
    if model_config.get("optimizer") != "adamw":
        raise StrictCausalHGTError("T16 optimizer must be AdamW.")
    if graph_config.get("transaction_feature_policy") != "constant_one":
        raise StrictCausalHGTError(
            "T16 transaction features must remain constant and non-informative."
        )
    if not graph_config.get("add_reverse_relations", False):
        raise StrictCausalHGTError("T16 requires reverse heterogeneous relations.")
    if graph_config.get("include_self_loops") is not False:
        raise StrictCausalHGTError("T16 heterogeneous graph does not use self loops.")
    return protocol


def _forward_snapshot(
    model: torch.nn.Module,
    snapshot: HeterogeneousSnapshot,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Move one snapshot only for its current HGT forward pass."""
    x_dict, edge_dict = move_heterogeneous_snapshot(
        snapshot,
        device=device,
    )
    logits = model(x_dict, edge_dict)
    if not isinstance(logits, torch.Tensor):
        raise StrictCausalHGTError("HGT forward pass did not return a tensor.")
    return logits


def _train_hgt_seed(
    *,
    seed: int,
    train_snapshot: HeterogeneousSnapshot,
    validation_snapshot: HeterogeneousSnapshot,
    train_node_ids: np.ndarray,
    train_targets: np.ndarray,
    validation_node_ids: np.ndarray,
    validation_targets: np.ndarray,
    protocol: HGTProtocol,
    address_input_dim: int,
    device: torch.device,
) -> GraphTrainingResult:
    """Train one validation-selected HGT seed using shared neural machinery."""
    model = HGTBinaryClassifier(
        address_input_dim=address_input_dim,
        transaction_input_dim=1,
        hidden_channels=protocol.hidden_channels,
        num_heads=protocol.num_heads,
        num_layers=protocol.num_layers,
        dropout=protocol.dropout,
    )
    return train_full_batch_node_classifier(
        model,
        train_node_ids,
        train_targets,
        validation_node_ids,
        validation_targets,
        lambda current: _forward_snapshot(
            current,
            train_snapshot,
            device=device,
        ),
        lambda current: _forward_snapshot(
            current,
            validation_snapshot,
            device=device,
        ),
        max_epochs=protocol.max_epochs,
        patience=protocol.patience,
        min_delta=protocol.min_delta,
        learning_rate=protocol.learning_rate,
        weight_decay=protocol.weight_decay,
        gradient_clip_norm=protocol.gradient_clip_norm,
        seed=seed,
        device=device,
    )


def _predict_hgt_snapshot(
    model: torch.nn.Module,
    snapshot: HeterogeneousSnapshot,
    node_ids: np.ndarray,
    *,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    """Score selected addresses from one causal heterogeneous snapshot."""
    scores, elapsed = predict_selected_node_scores(
        model,
        node_ids,
        lambda current: _forward_snapshot(
            current,
            snapshot,
            device=device,
        ),
        device=device,
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return scores, elapsed


def _score_future_observations(
    model: torch.nn.Module,
    future_frame: pd.DataFrame,
    address_graph: TemporalGraphData,
    hetero_graph: TemporalHeteroGraphData,
    *,
    device: torch.device,
) -> tuple[np.ndarray, dict[int, float]]:
    """Score future rows by rebuilding the strict graph at each timestep."""
    working = future_frame.reset_index(drop=True).assign(
        _output_position=np.arange(len(future_frame), dtype=np.int64)
    )
    scores = np.empty(len(working), dtype=np.float64)
    timings: dict[int, float] = {}
    feature_state = CausalFeatureState(address_graph)

    for _, timestep_frame in working.groupby(
        "timestep",
        sort=True,
    ):
        timestep_values = np.asarray(
            timestep_frame["timestep"],
            dtype=np.int64,
        )
        timestep = int(timestep_values[0])
        snapshot = heterogeneous_snapshot_at(
            hetero_graph,
            feature_state.advance_to(timestep),
            timestep,
            add_reverse_relations=True,
        )
        node_ids = node_ids_for_frame(timestep_frame, address_graph)
        current_scores, elapsed = _predict_hgt_snapshot(
            model,
            snapshot,
            node_ids,
            device=device,
        )
        positions = np.asarray(
            timestep_frame["_output_position"],
            dtype=np.int64,
        )
        scores[positions] = current_scores
        timings[timestep] = elapsed

    if not np.isfinite(scores).all():
        raise StrictCausalHGTError("T16 produced non-finite future probability scores.")
    return scores, timings


def _split_inference_seconds(
    timings: dict[int, float],
    split_frame: pd.DataFrame,
) -> float:
    """Sum one measured HGT pass for each distinct timestep in a split."""
    timesteps = {int(value) for value in split_frame["timestep"].tolist()}
    return float(sum(timings[timestep] for timestep in timesteps))


def run_strict_causal_hgt(
    config_path: Path = (PROJECT_ROOT / "configs/experiments/strict_causal_hgt.yaml"),
) -> pd.DataFrame:
    """Train and evaluate the T16 leakage-controlled HGT baseline."""
    experiment = load_strict_causal_experiment(config_path)
    config = experiment.config
    sections = {
        name: dict(required_mapping(config, name))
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
    protocol = protocol_from_config(
        sections["graph"],
        sections["model"],
        sections["calibration"],
    )

    predictors = _require_string_list(
        expected.get("predictors"),
        label="expected.predictors",
    )
    if len(predictors) != 9:
        raise StrictCausalHGTError("T16 requires exactly nine frozen causal address predictors.")

    snapshot_path = project_path(inputs.get("strict_causal_snapshots"))
    address_edge_path = project_path(inputs.get("strict_causal_temporal_edges"))
    strict_audit_path = project_path(inputs.get("strict_causal_audit"))
    t15_audit_path = project_path(inputs.get("t15_results_audit"))
    addr_tx_path = project_path(inputs.get("addr_tx"))
    tx_addr_path = project_path(inputs.get("tx_addr"))
    tx_features_path = project_path(inputs.get("tx_features"))

    strict_audit = load_and_validate_audit(
        strict_audit_path,
        {
            "audit_status": expected.get(
                "strict_causal_audit_status",
                "PASSED",
            ),
            "scientific_freeze_ready": True,
            "predictors": predictors,
        },
    )
    t15_audit = _load_t15_gate(t15_audit_path)

    prepared = prepare_supervised_splits(
        experiment.reference_config,
        snapshot_path,
        predictors,
    )
    modeling_index_path, _, novel_by_split, split_frames = prepared
    _, index_frame = load_modeling_index_from_reference(experiment.reference_config)
    address_graph = load_temporal_graph_data(
        snapshot_path,
        address_edge_path,
        index_frame,
        predictors,
    )
    hetero_graph = load_temporal_hetero_graph_data(
        addr_tx_path,
        tx_addr_path,
        tx_features_path,
        address_graph,
    )

    expected_address_nodes = int(expected.get("address_nodes", 822942))
    expected_transactions = int(expected.get("transactions", 203769))
    if address_graph.node_count != expected_address_nodes:
        raise StrictCausalHGTError("Frozen address node count changed.")
    if hetero_graph.transaction_count != expected_transactions:
        raise StrictCausalHGTError("Frozen transaction node count changed.")

    feature_state = CausalFeatureState(address_graph)
    train_snapshot = heterogeneous_snapshot_at(
        hetero_graph,
        feature_state.snapshot(protocol.train_cutoff),
        protocol.train_cutoff,
        add_reverse_relations=True,
    )
    validation_feature_state = CausalFeatureState(address_graph)
    validation_snapshot = heterogeneous_snapshot_at(
        hetero_graph,
        validation_feature_state.snapshot(protocol.validation_timestep),
        protocol.validation_timestep,
        add_reverse_relations=True,
    )

    train_node_ids, train_targets = collapse_training_targets(
        split_frames["train"],
        address_graph,
    )
    validation_frame = (
        split_frames["validation"]
        .loc[split_frames["validation"]["timestep"] == protocol.validation_timestep]
        .copy()
    )
    validation_node_ids = node_ids_for_frame(
        validation_frame,
        address_graph,
    )
    validation_targets = np.asarray(
        validation_frame["target"],
        dtype=np.int8,
    )
    if np.unique(validation_targets).size != 2:
        raise StrictCausalHGTError("T34 validation checkpoint slice must contain both classes.")

    metrics_path, efficiency_path, predictions_dir, manifest_path = (
        prepare_strict_causal_output_paths(outputs)
    )
    seeds = frozen_seeds(experiment.reference_config)
    device = resolve_torch_device(str(sections["model"].get("device", "auto")))
    future_frame = pd.concat(
        (
            split_frames["validation"],
            split_frames["test_near"],
            split_frames["test_far"],
        ),
        axis=0,
    )

    metric_rows: list[MetricRow] = []
    efficiency_rows: list[HGTEfficiencyRow] = []

    for seed in seeds:
        print(f"T16 model=hgt seed={seed}: training", flush=True)
        set_global_seed(seed)
        training = _train_hgt_seed(
            seed=seed,
            train_snapshot=train_snapshot,
            validation_snapshot=validation_snapshot,
            train_node_ids=train_node_ids,
            train_targets=train_targets,
            validation_node_ids=validation_node_ids,
            validation_targets=validation_targets,
            protocol=protocol,
            address_input_dim=len(predictors),
            device=device,
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()

        future_scores, timings = _score_future_observations(
            training.model,
            future_frame,
            address_graph,
            hetero_graph,
            device=device,
        )
        score_series = pd.Series(
            future_scores,
            index=future_frame.index,
            dtype="float64",
        )
        full_validation_scores = np.asarray(
            score_series.loc[split_frames["validation"].index],
            dtype=np.float64,
        )
        threshold = select_threshold(
            np.asarray(
                split_frames["validation"]["target"],
                dtype=np.int8,
            ),
            full_validation_scores,
        )

        seconds_by_split: dict[str, float] = {}
        for split in ("validation", "test_near", "test_far"):
            split_frame = split_frames[split]
            split_scores = np.asarray(
                score_series.loc[split_frame.index],
                dtype=np.float64,
            )
            seconds = _split_inference_seconds(timings, split_frame)
            seconds_by_split[split] = seconds
            append_binary_evaluation_rows(
                metric_rows,
                model_name="hgt",
                seed=seed,
                split=split,
                full_frame=split_frame,
                full_scores=split_scores,
                novel_wallets=novel_by_split[split],
                threshold=threshold,
                ece_bins=protocol.ece_bins,
                predictions_dir=predictions_dir,
            )

        efficiency_rows.append(
            HGTEfficiencyRow(
                model="hgt",
                seed=seed,
                device=training.device,
                parameter_count=training.parameter_count,
                best_epoch=training.best_epoch,
                trained_epochs=training.trained_epochs,
                best_validation_pr_auc=training.best_validation_pr_auc,
                address_nodes=address_graph.node_count,
                train_transaction_nodes=train_snapshot.transaction_nodes,
                validation_transaction_nodes=validation_snapshot.transaction_nodes,
                train_message_passing_edges=train_snapshot.message_passing_edges,
                validation_message_passing_edges=validation_snapshot.message_passing_edges,
                peak_gpu_memory_bytes=training.peak_gpu_memory_bytes,
                train_samples=len(train_node_ids),
                fit_seconds=training.fit_seconds,
                validation_samples=len(split_frames["validation"]),
                validation_inference_seconds=seconds_by_split["validation"],
                validation_samples_per_second=throughput(
                    len(split_frames["validation"]),
                    seconds_by_split["validation"],
                ),
                test_near_samples=len(split_frames["test_near"]),
                test_near_inference_seconds=seconds_by_split["test_near"],
                test_near_samples_per_second=throughput(
                    len(split_frames["test_near"]),
                    seconds_by_split["test_near"],
                ),
                test_far_samples=len(split_frames["test_far"]),
                test_far_inference_seconds=seconds_by_split["test_far"],
                test_far_samples_per_second=throughput(
                    len(split_frames["test_far"]),
                    seconds_by_split["test_far"],
                ),
            )
        )
        print(
            f"T16 model=hgt seed={seed}: COMPLETED "
            f"(best_epoch={training.best_epoch}, "
            f"fit={training.fit_seconds:.3f}s)",
            flush=True,
        )
        del training
        if device.type == "cuda":
            torch.cuda.empty_cache()

    metrics_frame = pd.DataFrame([asdict(row) for row in metric_rows])
    efficiency_frame = pd.DataFrame([asdict(row) for row in efficiency_rows])
    if len(metrics_frame) != 30 or len(efficiency_frame) != 5:
        raise StrictCausalHGTError("T16 artifact row counts differ from frozen protocol.")
    metrics_frame.to_csv(metrics_path, index=False)
    efficiency_frame.to_csv(efficiency_path, index=False)

    model_config = sections["model"]
    manifest = {
        "status": "COMPLETED",
        "task": "T16",
        "regime": "STRICT_CAUSAL",
        "model": "hgt",
        "config": str(config_path.relative_to(PROJECT_ROOT)),
        "config_sha256": file_sha256(config_path),
        "reference_experiment_config": str(
            experiment.reference_config_path.relative_to(PROJECT_ROOT)
        ),
        "reference_experiment_config_sha256": file_sha256(experiment.reference_config_path),
        "modeling_index_sha256": file_sha256(modeling_index_path),
        "strict_causal_snapshots_sha256": file_sha256(snapshot_path),
        "strict_causal_temporal_edges_sha256": file_sha256(address_edge_path),
        "addr_tx_sha256": file_sha256(addr_tx_path),
        "tx_addr_sha256": file_sha256(tx_addr_path),
        "tx_features_sha256": file_sha256(tx_features_path),
        "strict_causal_audit_sha256": file_sha256(strict_audit_path),
        "strict_causal_audit_status": strict_audit.get("status"),
        "t15_results_audit_sha256": file_sha256(t15_audit_path),
        "t15_results_audit_status": t15_audit.get("status"),
        "predictor_count": len(predictors),
        "predictors": predictors,
        "seeds": seeds,
        "heterogeneous_schema": {
            "node_types": ["address", "transaction"],
            "edge_types": [
                "address-sends-transaction",
                "transaction-sent_by-address",
                "transaction-pays-address",
                "address-receives_from-transaction",
            ],
            "transaction_feature_policy": "constant_one",
            "raw_transaction_predictors_used": False,
        },
        "graph_policy": {
            "train_cutoff": protocol.train_cutoff,
            "validation_selection_timestep": protocol.validation_timestep,
            "future_graph_exposure": "incidence_edges_with_timestep_lte_prediction_time",
            "future_feature_exposure": "latest_causal_address_snapshot_lte_prediction_time",
            "future_transaction_nodes": "only_transactions_with_timestep_lte_prediction_time",
            "pre_first_snapshot_address_features": "zeros",
            "add_reverse_relations": True,
            "include_self_loops": False,
            "unknown_addresses_as_context": True,
            "unknown_addresses_in_supervised_loss": False,
        },
        "architecture": {
            "hidden_channels": protocol.hidden_channels,
            "num_heads": protocol.num_heads,
            "num_layers": protocol.num_layers,
            "dropout": protocol.dropout,
            "message_aggregation": "add",
        },
        "optimization": {
            "loss": "weighted_bce",
            "optimizer": "adamw",
            "learning_rate": protocol.learning_rate,
            "weight_decay": protocol.weight_decay,
            "max_epochs": protocol.max_epochs,
            "patience": protocol.patience,
            "min_delta": protocol.min_delta,
            "gradient_clip_norm": protocol.gradient_clip_norm,
            "early_stopping_metric": "t34_validation_pr_auc",
        },
        "calibration": {
            "ece_bins": protocol.ece_bins,
            "ece_binning": "equal_width",
        },
        "threshold_policy": (
            "Selected once from causally scored full Validation observations "
            "by maximum malicious-class F1 and reused unchanged on all scopes."
        ),
        "evaluation_scopes": ["temporal_all", "novel_wallet"],
        "device": device.type,
        "metrics": str(metrics_path.relative_to(PROJECT_ROOT)),
        "efficiency": str(efficiency_path.relative_to(PROJECT_ROOT)),
        "predictions": str(predictions_dir.relative_to(PROJECT_ROOT)),
        "scientific_interpretation": {
            "role": (
                "Heterogeneous structural baseline preserving explicit "
                "address-transaction-address semantics."
            ),
            "graph_information": True,
            "heterogeneous_graph": True,
            "temporal_model": False,
            "external_evidence": False,
            "future_information": False,
            "raw_transaction_predictors_used": False,
            "comparison_target": "T14_STRICT_CAUSAL_GRAPHSAGE",
            "next_gate": "T17_TEMPORAL_MODEL_AFTER_T16_AUDIT",
        },
    }
    if model_config.get("hidden_channels") != protocol.hidden_channels:
        raise StrictCausalHGTError("Model configuration changed during run.")
    write_json_manifest(manifest_path, manifest)
    return metrics_frame


def main() -> None:
    """CLI entry point."""
    run_training_cli(
        description="Train the T16 strict-causal heterogeneous HGT baseline.",
        default_config="configs/experiments/strict_causal_hgt.yaml",
        runner=run_strict_causal_hgt,
        completed_message="T16 strict causal HGT: COMPLETED",
        summary_group_columns=("split", "evaluation_scope"),
    )


if __name__ == "__main__":
    main()
