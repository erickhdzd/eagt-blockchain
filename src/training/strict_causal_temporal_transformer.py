"""Train the T17 strict-causal Temporal Transformer baseline."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.temporal_transformer import TemporalTransformerBinaryClassifier
from src.training.classical_common import (
    MetricRow,
    project_path,
    required_mapping,
    select_threshold,
)
from src.training.neural_common import (
    NeuralModelingError,
    NeuralTrainingResult,
    class_positive_weight,
    parameter_count,
    resolve_torch_device,
)
from src.training.strict_causal_common import (
    StrictCausalEfficiencyRow,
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
from src.training.strict_causal_temporal_common import (
    CausalSequenceIndex,
    TemporalSequenceBatch,
    fit_sequence_standardization,
    standardize_sequence_batch,
)
from src.utils.paths import PROJECT_ROOT
from src.utils.reproducibility import file_sha256, set_global_seed


class StrictCausalTemporalTransformerError(NeuralModelingError):
    """Raised when T17 violates its frozen scientific protocol."""


@dataclass(frozen=True, slots=True)
class TemporalTransformerProtocol:
    """Frozen T17 temporal, architectural, and optimization settings."""

    train_cutoff: int
    validation_selection_timestep: int
    sequence_length: int
    input_dim: int
    d_model: int
    num_heads: int
    num_layers: int
    dim_feedforward: int
    dropout: float
    batch_size: int
    max_epochs: int
    patience: int
    min_delta: float
    learning_rate: float
    weight_decay: float
    gradient_clip_norm: float
    ece_bins: int
    device: str


@dataclass(frozen=True, slots=True)
class TemporalTransformerEfficiencyRow(StrictCausalEfficiencyRow):
    """T17 timing, checkpoint, parameter, and device metadata."""

    parameter_count: int
    best_epoch: int
    trained_epochs: int
    best_validation_pr_auc: float
    device: str
    peak_gpu_memory_bytes: int


@dataclass(slots=True)
class _CheckpointTracker:
    """Track the best T17 validation checkpoint without runner duplication."""

    min_delta: float
    patience: int
    best_pr_auc: float = float("-inf")
    best_epoch: int = 0
    stale_epochs: int = 0
    state_dict: dict[str, torch.Tensor] | None = None

    def consider(
        self,
        model: nn.Module,
        *,
        epoch: int,
        validation_pr_auc: float,
    ) -> None:
        """Update the retained checkpoint when validation PR-AUC improves."""
        if validation_pr_auc > self.best_pr_auc + self.min_delta:
            self.best_pr_auc = validation_pr_auc
            self.best_epoch = epoch
            self.state_dict = {
                name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()
            }
            self.stale_epochs = 0
            return
        self.stale_epochs += 1

    @property
    def should_stop(self) -> bool:
        """Return whether patience has been exhausted."""
        return self.stale_epochs >= self.patience


def _require_exact(
    actual: object,
    expected: object,
    *,
    label: str,
) -> None:
    """Require an exact frozen T17 setting."""
    if actual != expected:
        raise StrictCausalTemporalTransformerError(f"{label} differs from the frozen T17 protocol.")


def _string_tuple(value: object, *, label: str) -> tuple[str, ...]:
    """Return one non-string sequence as a tuple of strings."""
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise StrictCausalTemporalTransformerError(f"{label} must be a non-string sequence.")
    items = tuple(value)
    if not all(isinstance(item, str) for item in items):
        raise StrictCausalTemporalTransformerError(f"{label} must contain only strings.")
    return items


def protocol_from_config(
    temporal: Mapping[str, Any],
    preprocessing: Mapping[str, Any],
    model: Mapping[str, Any],
    calibration: Mapping[str, Any],
) -> TemporalTransformerProtocol:
    """Validate configuration and return the exact frozen T17 protocol."""
    frozen_pairs = (
        (temporal.get("train_cutoff"), 30, "temporal.train_cutoff"),
        (
            temporal.get("validation_selection_timestep"),
            34,
            "temporal.validation_selection_timestep",
        ),
        (temporal.get("sequence_length"), 16, "temporal.sequence_length"),
        (temporal.get("history_scope"), "same_address", "temporal.history_scope"),
        (
            temporal.get("history_policy"),
            "snapshots_lte_prediction_time",
            "temporal.history_policy",
        ),
        (temporal.get("truncation"), "most_recent", "temporal.truncation"),
        (temporal.get("padding"), "left_zero", "temporal.padding"),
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
        (preprocessing.get("standardize"), True, "preprocessing.standardize"),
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
        (model.get("d_model"), 64, "model.d_model"),
        (model.get("num_heads"), 4, "model.num_heads"),
        (model.get("num_layers"), 2, "model.num_layers"),
        (model.get("dim_feedforward"), 128, "model.dim_feedforward"),
        (float(model.get("dropout", -1.0)), 0.20, "model.dropout"),
        (model.get("activation"), "gelu", "model.activation"),
        (
            model.get("positional_embedding"),
            "learned",
            "model.positional_embedding",
        ),
        (model.get("readout"), "final_valid_token", "model.readout"),
        (model.get("causal_attention"), True, "model.causal_attention"),
        (model.get("loss"), "weighted_bce", "model.loss"),
        (model.get("optimizer"), "adamw", "model.optimizer"),
        (
            calibration.get("ece_binning"),
            "equal_width",
            "calibration.ece_binning",
        ),
    )
    for actual, expected, label in frozen_pairs:
        _require_exact(actual, expected, label=label)

    protocol = TemporalTransformerProtocol(
        train_cutoff=int(temporal["train_cutoff"]),
        validation_selection_timestep=int(temporal["validation_selection_timestep"]),
        sequence_length=int(temporal["sequence_length"]),
        input_dim=int(model["input_dim"]),
        d_model=int(model["d_model"]),
        num_heads=int(model["num_heads"]),
        num_layers=int(model["num_layers"]),
        dim_feedforward=int(model["dim_feedforward"]),
        dropout=float(model["dropout"]),
        batch_size=int(model.get("batch_size", 2048)),
        max_epochs=int(model.get("max_epochs", 100)),
        patience=int(model.get("patience", 12)),
        min_delta=float(model.get("min_delta", 1.0e-4)),
        learning_rate=float(model.get("learning_rate", 1.0e-3)),
        weight_decay=float(model.get("weight_decay", 1.0e-4)),
        gradient_clip_norm=float(model.get("gradient_clip_norm", 5.0)),
        ece_bins=int(calibration.get("ece_bins", 15)),
        device=str(model.get("device", "auto")),
    )
    if protocol.batch_size < 1:
        raise StrictCausalTemporalTransformerError("model.batch_size must be positive.")
    if protocol.max_epochs < 1 or protocol.patience < 1:
        raise StrictCausalTemporalTransformerError(
            "T17 epoch and patience values must be positive."
        )
    if protocol.min_delta < 0.0:
        raise StrictCausalTemporalTransformerError("model.min_delta cannot be negative.")
    if protocol.learning_rate <= 0.0 or protocol.weight_decay < 0.0:
        raise StrictCausalTemporalTransformerError("T17 optimizer hyperparameters are invalid.")
    if protocol.gradient_clip_norm <= 0.0:
        raise StrictCausalTemporalTransformerError("model.gradient_clip_norm must be positive.")
    if protocol.ece_bins < 2:
        raise StrictCausalTemporalTransformerError("calibration.ece_bins must be at least two.")
    return protocol


def load_t16_gate(
    path: Path,
    *,
    expected_status: str = "PASSED",
    expected_gate: str = "UNBLOCKED",
) -> dict[str, Any]:
    """Require the independent T16 result audit before starting T17."""
    if not path.exists():
        raise StrictCausalTemporalTransformerError(f"T16 results audit is missing: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise StrictCausalTemporalTransformerError("T16 results audit root must be a mapping.")
    if payload.get("status") != expected_status:
        raise StrictCausalTemporalTransformerError("T16 results audit has not passed.")
    if not payload.get("scientific_freeze_ready"):
        raise StrictCausalTemporalTransformerError("T16 results are not scientifically frozen.")
    if payload.get("t17_gate") != expected_gate:
        raise StrictCausalTemporalTransformerError("T16 results audit has not unblocked T17.")
    return payload


def training_address_universe(
    modeling_index: pd.DataFrame,
    *,
    train_cutoff: int,
) -> set[str]:
    """Return every address observable in the frozen Train window."""
    required = {"address", "timestep", "split"}
    missing = required.difference(modeling_index.columns)
    if missing:
        raise StrictCausalTemporalTransformerError(
            f"Modeling index is missing Train-universe columns: {sorted(missing)}"
        )
    timesteps = pd.to_numeric(
        modeling_index["timestep"],
        errors="raise",
    )
    mask = modeling_index["split"].astype(str).eq("train") & (timesteps <= int(train_cutoff))
    addresses = set(modeling_index.loc[mask, "address"].astype(str).tolist())
    if not addresses:
        raise StrictCausalTemporalTransformerError("Frozen Train address universe is empty.")
    return addresses


def _predict_temporal(
    model: TemporalTransformerBinaryClassifier,
    batch: TemporalSequenceBatch,
    *,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, float]:
    """Predict temporal probabilities with deterministic ordered batching."""
    if batch_size < 1:
        raise StrictCausalTemporalTransformerError("Prediction batch size must be positive.")

    sequences = torch.from_numpy(batch.values)
    masks = torch.from_numpy(batch.valid_mask)
    loader = DataLoader(
        TensorDataset(sequences, masks),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    model.eval()
    parts: list[np.ndarray] = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()

    with torch.inference_mode():
        for batch_sequences, batch_masks in loader:
            batch_sequences = batch_sequences.to(
                device,
                non_blocking=device.type == "cuda",
            )
            batch_masks = batch_masks.to(
                device,
                non_blocking=device.type == "cuda",
            )
            logits = model(batch_sequences, batch_masks)
            probabilities = torch.sigmoid(logits)
            parts.append(
                probabilities.detach()
                .cpu()
                .numpy()
                .astype(
                    np.float64,
                    copy=False,
                )
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    if not parts:
        raise StrictCausalTemporalTransformerError(
            "Temporal prediction loader produced no batches."
        )
    concatenated_scores = np.concatenate(parts)
    if not np.isfinite(concatenated_scores).all():
        raise StrictCausalTemporalTransformerError(
            "Temporal prediction produced non-finite scores."
        )
    return concatenated_scores, elapsed


def _train_temporal_transformer(
    train_batch: TemporalSequenceBatch,
    y_train: np.ndarray,
    validation_batch: TemporalSequenceBatch,
    y_validation: np.ndarray,
    *,
    protocol: TemporalTransformerProtocol,
    seed: int,
    device: torch.device,
) -> NeuralTrainingResult:
    """Train one T17 seed and select its checkpoint by T34 PR-AUC."""
    if len(train_batch.values) != len(y_train):
        raise StrictCausalTemporalTransformerError("Train temporal batch and target counts differ.")
    if len(validation_batch.values) != len(y_validation):
        raise StrictCausalTemporalTransformerError(
            "Validation temporal batch and target counts differ."
        )
    if np.unique(y_train).size != 2 or np.unique(y_validation).size != 2:
        raise StrictCausalTemporalTransformerError(
            "Train and checkpoint-validation targets require both classes."
        )

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = TemporalTransformerBinaryClassifier(
        input_dim=protocol.input_dim,
        sequence_length=protocol.sequence_length,
        d_model=protocol.d_model,
        num_heads=protocol.num_heads,
        num_layers=protocol.num_layers,
        dim_feedforward=protocol.dim_feedforward,
        dropout=protocol.dropout,
    ).to(device)

    positive_weight = class_positive_weight(y_train)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            positive_weight,
            dtype=torch.float32,
            device=device,
        )
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=protocol.learning_rate,
        weight_decay=protocol.weight_decay,
    )

    sequence_tensor = torch.from_numpy(train_batch.values)
    mask_tensor = torch.from_numpy(train_batch.valid_mask)
    target_tensor = torch.from_numpy(np.asarray(y_train, dtype=np.float32))
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        TensorDataset(sequence_tensor, mask_tensor, target_tensor),
        batch_size=protocol.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    tracker = _CheckpointTracker(
        min_delta=protocol.min_delta,
        patience=protocol.patience,
    )
    trained_epochs = 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()

    for epoch in range(1, protocol.max_epochs + 1):
        trained_epochs = epoch
        model.train()
        for sequences, valid_mask, targets in loader:
            sequences = sequences.to(
                device,
                non_blocking=device.type == "cuda",
            )
            valid_mask = valid_mask.to(
                device,
                non_blocking=device.type == "cuda",
            )
            targets = targets.to(
                device,
                non_blocking=device.type == "cuda",
            )

            optimizer.zero_grad(set_to_none=True)
            logits = model(sequences, valid_mask)
            loss = criterion(logits, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=protocol.gradient_clip_norm,
            )
            optimizer.step()

        validation_scores, _ = _predict_temporal(
            model,
            validation_batch,
            device=device,
            batch_size=protocol.batch_size,
        )
        validation_pr_auc = float(
            average_precision_score(
                y_validation,
                validation_scores,
            )
        )
        tracker.consider(
            model,
            epoch=epoch,
            validation_pr_auc=validation_pr_auc,
        )
        if tracker.should_stop:
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    fit_seconds = time.perf_counter() - started
    if tracker.state_dict is None or tracker.best_epoch < 1:
        raise StrictCausalTemporalTransformerError(
            "T17 training produced no valid validation checkpoint."
        )

    model.load_state_dict(tracker.state_dict)
    return NeuralTrainingResult(
        model=model,
        best_epoch=tracker.best_epoch,
        trained_epochs=trained_epochs,
        best_validation_pr_auc=tracker.best_pr_auc,
        fit_seconds=fit_seconds,
        parameter_count=parameter_count(model),
        device=device.type,
    )


def _load_snapshot_frame(
    snapshot_path: Path,
    predictors: tuple[str, ...],
) -> pd.DataFrame:
    """Load one validated snapshot table for temporal indexing."""
    frame = pd.read_csv(snapshot_path, dtype={"address": "string"})
    expected_columns = ["address", "timestep", *predictors]
    actual_columns = [str(column) for column in frame.columns]
    if actual_columns != expected_columns:
        raise StrictCausalTemporalTransformerError(
            "Strict-causal snapshot schema differs from frozen T17 predictors."
        )
    return frame


def _standardized_batches(
    sequence_index: CausalSequenceIndex,
    frames: Mapping[str, pd.DataFrame],
    *,
    sequence_length: int,
    mean: np.ndarray,
    scale: np.ndarray,
) -> dict[str, TemporalSequenceBatch]:
    """Build and standardize deterministic causal sequences for named frames."""
    result: dict[str, TemporalSequenceBatch] = {}
    for name, frame in frames.items():
        raw_batch = sequence_index.batch_for_frame(
            frame,
            sequence_length=sequence_length,
        )
        result[name] = standardize_sequence_batch(
            raw_batch,
            mean,
            scale,
        )
    return result


def _resolve_config_path(config_path: Path) -> Path:
    """Resolve a public project-relative config or the CLI's rooted path."""
    if config_path.is_absolute():
        try:
            config_path.relative_to(PROJECT_ROOT)
        except ValueError as exc:
            raise StrictCausalTemporalTransformerError(
                "Absolute config paths outside PROJECT_ROOT are forbidden."
            ) from exc
        return config_path
    return PROJECT_ROOT / config_path


def run_strict_causal_temporal_transformer(
    config_path: Path = Path("configs/experiments/strict_causal_temporal_transformer.yaml"),
) -> pd.DataFrame:
    """Train and evaluate the T17 pure causal Temporal Transformer baseline."""
    resolved_config = _resolve_config_path(config_path)
    experiment = load_strict_causal_experiment(resolved_config)
    sections = {
        name: dict(required_mapping(experiment.config, name))
        for name in (
            "inputs",
            "outputs",
            "expected",
            "temporal",
            "preprocessing",
            "model",
            "calibration",
        )
    }
    inputs = sections["inputs"]
    outputs = sections["outputs"]
    expected = sections["expected"]
    protocol = protocol_from_config(
        sections["temporal"],
        sections["preprocessing"],
        sections["model"],
        sections["calibration"],
    )

    predictors = _string_tuple(
        expected.get("predictors"),
        label="expected.predictors",
    )
    _require_exact(
        len(predictors),
        int(expected.get("predictor_count", -1)),
        label="expected.predictor_count",
    )
    _require_exact(
        len(predictors),
        9,
        label="T17 predictor count",
    )

    snapshot_path = project_path(inputs.get("strict_causal_snapshots"))
    strict_audit_path = project_path(inputs.get("strict_causal_audit"))
    t16_audit_path = project_path(inputs.get("t16_results_audit"))

    strict_audit = load_and_validate_audit(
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
    t16_audit = load_t16_gate(
        t16_audit_path,
        expected_status=str(expected.get("t16_results_audit_status", "PASSED")),
        expected_gate=str(expected.get("t17_gate", "UNBLOCKED")),
    )

    modeling_index_path, _, novel_by_split, split_frames = prepare_supervised_splits(
        experiment.reference_config,
        snapshot_path,
        predictors,
    )
    _, modeling_index = load_modeling_index_from_reference(experiment.reference_config)
    snapshots = _load_snapshot_frame(snapshot_path, predictors)
    sequence_index = CausalSequenceIndex(snapshots, predictors)

    train_addresses = training_address_universe(
        modeling_index,
        train_cutoff=protocol.train_cutoff,
    )
    mean, scale = fit_sequence_standardization(
        snapshots,
        train_addresses,
        predictors,
        train_cutoff=protocol.train_cutoff,
    )

    validation_checkpoint_frame = (
        split_frames["validation"]
        .loc[split_frames["validation"]["timestep"] == protocol.validation_selection_timestep]
        .copy()
    )
    if validation_checkpoint_frame.empty:
        raise StrictCausalTemporalTransformerError("T34 validation checkpoint frame is empty.")
    checkpoint_targets = validation_checkpoint_frame["target"].to_numpy(dtype=np.int8)
    if np.unique(checkpoint_targets).size != 2:
        raise StrictCausalTemporalTransformerError(
            "T34 validation checkpoint frame must contain both classes."
        )

    named_frames: dict[str, pd.DataFrame] = {
        "train": split_frames["train"],
        "validation_checkpoint": validation_checkpoint_frame,
        "validation": split_frames["validation"],
        "test_near": split_frames["test_near"],
        "test_far": split_frames["test_far"],
    }
    batches = _standardized_batches(
        sequence_index,
        named_frames,
        sequence_length=protocol.sequence_length,
        mean=mean,
        scale=scale,
    )

    metrics_path, efficiency_path, predictions_dir, manifest_path = (
        prepare_strict_causal_output_paths(outputs)
    )
    seeds = frozen_seeds(experiment.reference_config)
    device = resolve_torch_device(protocol.device)
    y_train = split_frames["train"]["target"].to_numpy(dtype=np.int8)
    y_validation = split_frames["validation"]["target"].to_numpy(dtype=np.int8)

    metric_rows: list[MetricRow] = []
    efficiency_rows: list[TemporalTransformerEfficiencyRow] = []

    for seed in seeds:
        print(
            f"T17 model=temporal_transformer seed={seed}: training",
            flush=True,
        )
        set_global_seed(seed)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        training = _train_temporal_transformer(
            batches["train"],
            y_train,
            batches["validation_checkpoint"],
            checkpoint_targets,
            protocol=protocol,
            seed=seed,
            device=device,
        )
        trained_model = cast(
            TemporalTransformerBinaryClassifier,
            training.model,
        )

        scores_by_split: dict[str, np.ndarray] = {}
        seconds_by_split: dict[str, float] = {}
        for split in ("validation", "test_near", "test_far"):
            scores, elapsed = _predict_temporal(
                trained_model,
                batches[split],
                device=device,
                batch_size=protocol.batch_size,
            )
            scores_by_split[split] = scores
            seconds_by_split[split] = elapsed

        threshold = select_threshold(
            y_validation,
            scores_by_split["validation"],
        )

        for split in ("validation", "test_near", "test_far"):
            append_binary_evaluation_rows(
                metric_rows,
                model_name="temporal_transformer",
                seed=seed,
                split=split,
                full_frame=split_frames[split],
                full_scores=scores_by_split[split],
                novel_wallets=novel_by_split[split],
                threshold=threshold,
                ece_bins=protocol.ece_bins,
                predictions_dir=predictions_dir,
            )

        peak_memory = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
        efficiency_rows.append(
            TemporalTransformerEfficiencyRow(
                model="temporal_transformer",
                seed=seed,
                train_samples=len(split_frames["train"]),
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
                parameter_count=training.parameter_count,
                best_epoch=training.best_epoch,
                trained_epochs=training.trained_epochs,
                best_validation_pr_auc=training.best_validation_pr_auc,
                device=training.device,
                peak_gpu_memory_bytes=peak_memory,
            )
        )
        print(
            "T17 "
            f"seed={seed} best_epoch={training.best_epoch} "
            f"fit_seconds={training.fit_seconds:.3f}",
            flush=True,
        )

    metrics_frame = pd.DataFrame([asdict(row) for row in metric_rows])
    efficiency_frame = pd.DataFrame([asdict(row) for row in efficiency_rows])
    expected_metric_rows = len(seeds) * 3 * 2
    if len(metrics_frame) != expected_metric_rows:
        raise StrictCausalTemporalTransformerError(
            "T17 metric row count differs from the frozen 30-row grid."
        )
    if len(efficiency_frame) != len(seeds):
        raise StrictCausalTemporalTransformerError(
            "T17 efficiency row count differs from the five-seed protocol."
        )

    metrics_frame.to_csv(metrics_path, index=False)
    efficiency_frame.to_csv(efficiency_path, index=False)

    manifest = {
        "status": "COMPLETED",
        "task": "T17",
        "regime": "STRICT_CAUSAL",
        "model": "temporal_transformer",
        "config": str(resolved_config.relative_to(PROJECT_ROOT)),
        "config_sha256": file_sha256(resolved_config),
        "reference_experiment_config": str(
            experiment.reference_config_path.relative_to(PROJECT_ROOT)
        ),
        "reference_experiment_config_sha256": file_sha256(experiment.reference_config_path),
        "modeling_index_sha256": file_sha256(modeling_index_path),
        "strict_causal_snapshots_sha256": file_sha256(snapshot_path),
        "strict_causal_audit_sha256": file_sha256(strict_audit_path),
        "strict_causal_audit_status": strict_audit.get("status"),
        "t16_results_audit_sha256": file_sha256(t16_audit_path),
        "t16_results_audit_status": t16_audit.get("status"),
        "predictor_count": len(predictors),
        "predictors": list(predictors),
        "seeds": seeds,
        "temporal_policy": {
            "train_cutoff": protocol.train_cutoff,
            "validation_selection_timestep": protocol.validation_selection_timestep,
            "sequence_length": protocol.sequence_length,
            "history_scope": "same_address",
            "history_policy": "snapshots_lte_prediction_time",
            "truncation": "most_recent_16",
            "padding": "left_zero",
            "validity_mask": True,
            "current_state_included": True,
            "future_snapshot_backfill": False,
            "weights_frozen_after_validation": True,
        },
        "architecture": {
            "input_dim": protocol.input_dim,
            "d_model": protocol.d_model,
            "num_heads": protocol.num_heads,
            "num_layers": protocol.num_layers,
            "dim_feedforward": protocol.dim_feedforward,
            "dropout": protocol.dropout,
            "activation": "gelu",
            "positional_embedding": "learned",
            "causal_attention": "strict_upper_triangular_mask",
            "readout": "final_valid_token",
        },
        "optimization": {
            "loss": "weighted_bce",
            "optimizer": "adamw",
            "learning_rate": protocol.learning_rate,
            "weight_decay": protocol.weight_decay,
            "batch_size": protocol.batch_size,
            "max_epochs": protocol.max_epochs,
            "patience": protocol.patience,
            "min_delta": protocol.min_delta,
            "gradient_clip_norm": protocol.gradient_clip_norm,
            "early_stopping_metric": "t34_validation_pr_auc",
        },
        "preprocessing": {
            "standardization": "per_feature_zscore",
            "fit_on": "unique_train_address_states_lte_t30",
            "train_address_universe_includes_unlabeled": True,
            "padded_positions_remain_zero": True,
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
            "role": "Pure causal Temporal Transformer baseline",
            "graph_information": False,
            "temporal_model": True,
            "external_evidence": False,
            "future_information": False,
            "comparison_targets": [
                "T13_STRICT_CAUSAL_MLP",
                "T14_STRICT_CAUSAL_GRAPHSAGE",
                "T16_STRICT_CAUSAL_HGT",
            ],
            "next_gate": "T18_GRAPH_TEMPORAL_AFTER_T17_AUDIT",
        },
    }
    write_json_manifest(manifest_path, manifest)
    return metrics_frame


def main() -> None:
    """CLI entry point."""
    run_training_cli(
        description="Train the T17 strict-causal Temporal Transformer baseline.",
        default_config="configs/experiments/strict_causal_temporal_transformer.yaml",
        runner=run_strict_causal_temporal_transformer,
        completed_message="T17 strict causal Temporal Transformer: COMPLETED",
        summary_group_columns=("split", "evaluation_scope"),
    )


if __name__ == "__main__":
    main()
