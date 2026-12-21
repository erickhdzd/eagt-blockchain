"""Epoch-level strict-causal joint training for T18 graph-temporal fusion."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from src.models.graphsage import GraphSAGEBinaryClassifier
from src.models.temporal_transformer import TemporalTransformerBinaryClassifier
from src.training.joint_graph_temporal_training_common import (
    predict_joint_causal_timestep,
    train_joint_causal_timestep,
)
from src.training.neural_common import (
    NeuralModelingError,
    class_positive_weight,
    initial_early_stopping_state,
    parameter_count,
)
from src.training.strict_causal_graph_common import (
    CausalFeatureState,
    TemporalGraphData,
    edge_index_at,
    node_ids_for_frame,
)
from src.training.strict_causal_joint_graph_temporal import (
    JointGraphTemporalBinaryClassifier,
)
from src.training.strict_causal_temporal_common import (
    CausalSequenceIndex,
    TemporalSequenceBatch,
    standardize_sequence_batch,
)
from src.utils.reproducibility import set_global_seed


class JointGraphTemporalTrainingError(NeuralModelingError):
    """Raised when T18 joint training violates its frozen protocol."""


@dataclass(frozen=True, slots=True)
class JointGraphTemporalProtocol:
    """Frozen optimization and architecture contract for T18."""

    input_dim: int = 9

    graph_hidden_dims: tuple[int, ...] = (64, 32)
    graph_dropout: float = 0.20
    graph_edge_chunk_size: int = 250_000

    sequence_length: int = 16
    temporal_d_model: int = 64
    temporal_num_heads: int = 4
    temporal_num_layers: int = 2
    temporal_dim_feedforward: int = 128
    temporal_dropout: float = 0.20

    fusion_hidden_dim: int = 64
    fusion_dropout: float = 0.20

    temporal_batch_size: int = 2048

    max_epochs: int = 100
    patience: int = 12
    min_delta: float = 1.0e-4

    candidate_learning_rates: tuple[float, ...] = (
        3.0e-4,
        1.0e-3,
    )
    weight_decay: float = 1.0e-4
    gradient_clip_norm: float = 5.0

    add_reverse_edges: bool = True
    include_self_loops: bool = True


@dataclass(frozen=True, slots=True)
class JointGraphTemporalCandidateResult:
    """One seed/LR candidate selected solely by validation PR-AUC."""

    model: JointGraphTemporalBinaryClassifier
    seed: int
    learning_rate: float
    best_epoch: int
    trained_epochs: int
    best_validation_pr_auc: float
    fit_seconds: float
    parameter_count: int
    peak_gpu_memory_bytes: int


@dataclass(frozen=True, slots=True)
class LearningRateSelectionRow:
    """Validation-only result for one frozen T18 LR candidate."""

    seed: int
    learning_rate: float
    best_epoch: int
    trained_epochs: int
    validation_pr_auc: float
    fit_seconds: float


@dataclass(frozen=True, slots=True)
class JointGraphTemporalSelectionResult:
    """Winning T18 candidate and complete validation-only LR trace."""

    training: JointGraphTemporalCandidateResult
    candidates: tuple[LearningRateSelectionRow, ...]


def validate_protocol(
    protocol: JointGraphTemporalProtocol,
) -> None:
    """Validate every frozen T18 architecture and optimization constraint."""
    if protocol.input_dim != 9:
        raise JointGraphTemporalTrainingError("T18 requires exactly nine strict-causal predictors.")
    if protocol.graph_hidden_dims != (64, 32):
        raise JointGraphTemporalTrainingError(
            "T18 GraphSAGE hidden dimensions are frozen to [64, 32]."
        )
    if protocol.graph_edge_chunk_size != 250_000:
        raise JointGraphTemporalTrainingError("T18 GraphSAGE edge chunk size is frozen to 250000.")
    if protocol.sequence_length != 16:
        raise JointGraphTemporalTrainingError("T18 temporal sequence length is frozen to 16.")
    if protocol.temporal_d_model != 64:
        raise JointGraphTemporalTrainingError("T18 temporal embedding dimension is frozen to 64.")
    if protocol.fusion_hidden_dim != 64:
        raise JointGraphTemporalTrainingError("T18 fusion hidden dimension is frozen to 64.")
    if protocol.temporal_batch_size < 1:
        raise JointGraphTemporalTrainingError("T18 temporal batch size must be positive.")
    if protocol.max_epochs < 1 or protocol.patience < 1:
        raise JointGraphTemporalTrainingError("T18 epoch and patience values must be positive.")
    if protocol.min_delta < 0.0:
        raise JointGraphTemporalTrainingError("T18 min_delta cannot be negative.")
    if protocol.weight_decay < 0.0:
        raise JointGraphTemporalTrainingError("T18 weight decay cannot be negative.")
    if protocol.gradient_clip_norm <= 0.0:
        raise JointGraphTemporalTrainingError("T18 gradient clipping must be positive.")
    if protocol.candidate_learning_rates != (
        3.0e-4,
        1.0e-3,
    ):
        raise JointGraphTemporalTrainingError(
            "T18 candidate learning rates are frozen to [3e-4, 1e-3]."
        )
    if any(rate <= 0.0 for rate in protocol.candidate_learning_rates):
        raise JointGraphTemporalTrainingError("T18 learning rates must be positive.")


def build_joint_graph_temporal_model(
    protocol: JointGraphTemporalProtocol,
) -> JointGraphTemporalBinaryClassifier:
    """Build one fresh T18 model without altering frozen T14/T17 classes."""
    validate_protocol(protocol)

    graph_branch = GraphSAGEBinaryClassifier(
        input_dim=protocol.input_dim,
        hidden_dims=protocol.graph_hidden_dims,
        dropout=protocol.graph_dropout,
        edge_chunk_size=protocol.graph_edge_chunk_size,
    )

    temporal_branch = TemporalTransformerBinaryClassifier(
        input_dim=protocol.input_dim,
        sequence_length=protocol.sequence_length,
        d_model=protocol.temporal_d_model,
        num_heads=protocol.temporal_num_heads,
        num_layers=protocol.temporal_num_layers,
        dim_feedforward=protocol.temporal_dim_feedforward,
        dropout=protocol.temporal_dropout,
    )

    return JointGraphTemporalBinaryClassifier(
        graph_branch,
        temporal_branch,
        graph_dim=32,
        temporal_dim=64,
        fusion_hidden_dim=protocol.fusion_hidden_dim,
        dropout=protocol.fusion_dropout,
    )


def _require_observation_columns(
    frame: pd.DataFrame,
    *,
    target_column: str,
    label: str,
) -> None:
    """Require canonical address, timestep, and binary target columns."""
    required = {
        "address",
        "timestep",
        target_column,
    }
    missing = required.difference(frame.columns)
    if missing:
        raise JointGraphTemporalTrainingError(
            f"{label} is missing required columns: {sorted(missing)}"
        )
    if frame.empty:
        raise JointGraphTemporalTrainingError(f"{label} cannot be empty.")


def _binary_targets(
    frame: pd.DataFrame,
    *,
    target_column: str,
    label: str,
) -> np.ndarray:
    """Return validated binary targets."""
    values = np.asarray(
        pd.to_numeric(
            frame[target_column],
            errors="raise",
        ),
        dtype=np.int64,
    )
    if values.ndim != 1 or len(values) != len(frame):
        raise JointGraphTemporalTrainingError(f"{label} targets are malformed.")
    if not np.isin(values, (0, 1)).all():
        raise JointGraphTemporalTrainingError(f"{label} targets must be binary.")
    return values


def _ordered_timesteps(frame: pd.DataFrame) -> tuple[int, ...]:
    """Return unique prediction timesteps in strictly increasing order."""
    values = np.asarray(
        pd.to_numeric(
            frame["timestep"],
            errors="raise",
        ),
        dtype=np.int64,
    )
    timesteps = tuple(int(value) for value in np.unique(values))
    if not timesteps:
        raise JointGraphTemporalTrainingError("No prediction timesteps were found.")
    if any(right <= left for left, right in pairwise(timesteps)):
        raise JointGraphTemporalTrainingError("Prediction timesteps are not strictly increasing.")
    return timesteps


def _frame_at(
    frame: pd.DataFrame,
    timestep: int,
) -> pd.DataFrame:
    """Return one timestep while preserving canonical observation order."""
    mask = np.asarray(
        pd.to_numeric(
            frame["timestep"],
            errors="raise",
        ),
        dtype=np.int64,
    ) == int(timestep)

    result = pd.DataFrame(
        frame.loc[mask],
        copy=True,
    ).reset_index(drop=True)

    if result.empty:
        raise JointGraphTemporalTrainingError(f"No observations exist at timestep {timestep}.")
    return result


def _standardized_temporal_batch(
    sequence_index: CausalSequenceIndex,
    frame: pd.DataFrame,
    *,
    sequence_length: int,
    mean: np.ndarray,
    scale: np.ndarray,
) -> TemporalSequenceBatch:
    """Build one causal sequence batch and apply train-only standardization."""
    raw = sequence_index.batch_for_frame(
        frame,
        sequence_length=sequence_length,
    )
    return standardize_sequence_batch(
        raw,
        mean,
        scale,
    )


def predict_joint_frame(
    model: JointGraphTemporalBinaryClassifier,
    *,
    frame: pd.DataFrame,
    graph_data: TemporalGraphData,
    sequence_index: CausalSequenceIndex,
    sequence_mean: np.ndarray,
    sequence_scale: np.ndarray,
    protocol: JointGraphTemporalProtocol,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    """Predict an arbitrary chronological frame using state censored at each t."""
    validate_protocol(protocol)

    if frame.empty:
        raise JointGraphTemporalTrainingError("T18 prediction frame cannot be empty.")

    state = CausalFeatureState(graph_data)
    parts: list[np.ndarray] = []
    elapsed = 0.0

    for timestep in _ordered_timesteps(frame):
        timestep_frame = _frame_at(
            frame,
            timestep,
        )
        features = state.snapshot(timestep)
        edges = edge_index_at(
            graph_data,
            timestep,
            add_reverse_edges=protocol.add_reverse_edges,
            include_self_loops=protocol.include_self_loops,
        )
        node_ids = node_ids_for_frame(
            timestep_frame,
            graph_data,
        )
        temporal_batch = _standardized_temporal_batch(
            sequence_index,
            timestep_frame,
            sequence_length=protocol.sequence_length,
            mean=sequence_mean,
            scale=sequence_scale,
        )

        scores, duration = predict_joint_causal_timestep(
            model,
            graph_features=features,
            edge_index=edges,
            graph_node_ids=node_ids,
            temporal_batch=temporal_batch,
            batch_size=protocol.temporal_batch_size,
            device=device,
        )
        parts.append(scores)
        elapsed += duration

    result = np.concatenate(parts)

    if len(result) != len(frame):
        raise JointGraphTemporalTrainingError(
            "T18 chronological prediction did not preserve observation count."
        )
    if not np.isfinite(result).all():
        raise JointGraphTemporalTrainingError(
            "T18 chronological prediction contains non-finite scores."
        )

    return result, elapsed


def _train_epoch(
    model: JointGraphTemporalBinaryClassifier,
    *,
    train_frame: pd.DataFrame,
    target_column: str,
    graph_data: TemporalGraphData,
    sequence_index: CausalSequenceIndex,
    sequence_mean: np.ndarray,
    sequence_scale: np.ndarray,
    protocol: JointGraphTemporalProtocol,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Train one full chronological T1-T30 epoch."""
    state = CausalFeatureState(graph_data)

    weighted_loss_sum = 0.0
    observation_count = 0

    for timestep in _ordered_timesteps(train_frame):
        timestep_frame = _frame_at(
            train_frame,
            timestep,
        )
        targets = _binary_targets(
            timestep_frame,
            target_column=target_column,
            label=f"T18 train timestep {timestep}",
        )

        features = state.snapshot(timestep)
        edges = edge_index_at(
            graph_data,
            timestep,
            add_reverse_edges=protocol.add_reverse_edges,
            include_self_loops=protocol.include_self_loops,
        )
        node_ids = node_ids_for_frame(
            timestep_frame,
            graph_data,
        )
        temporal_batch = _standardized_temporal_batch(
            sequence_index,
            timestep_frame,
            sequence_length=protocol.sequence_length,
            mean=sequence_mean,
            scale=sequence_scale,
        )

        loss = train_joint_causal_timestep(
            model,
            graph_features=features,
            edge_index=edges,
            graph_node_ids=node_ids,
            temporal_batch=temporal_batch,
            targets=targets,
            criterion=criterion,
            optimizer=optimizer,
            batch_size=protocol.temporal_batch_size,
            gradient_clip_norm=protocol.gradient_clip_norm,
            device=device,
        )

        count = len(timestep_frame)
        weighted_loss_sum += loss * count
        observation_count += count

    if observation_count != len(train_frame):
        raise JointGraphTemporalTrainingError("T18 epoch observation accounting failed.")

    epoch_loss = weighted_loss_sum / observation_count
    if not np.isfinite(epoch_loss):
        raise JointGraphTemporalTrainingError("T18 epoch produced a non-finite training loss.")

    return float(epoch_loss)


def train_joint_graph_temporal_candidate(
    *,
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    target_column: str,
    graph_data: TemporalGraphData,
    sequence_index: CausalSequenceIndex,
    sequence_mean: np.ndarray,
    sequence_scale: np.ndarray,
    protocol: JointGraphTemporalProtocol,
    learning_rate: float,
    seed: int,
    device: torch.device,
) -> JointGraphTemporalCandidateResult:
    """Train one T18 seed/LR candidate selected only by validation PR-AUC."""
    validate_protocol(protocol)

    _require_observation_columns(
        train_frame,
        target_column=target_column,
        label="T18 train frame",
    )
    _require_observation_columns(
        validation_frame,
        target_column=target_column,
        label="T18 validation frame",
    )

    if learning_rate not in protocol.candidate_learning_rates:
        raise JointGraphTemporalTrainingError(
            "T18 learning rate is outside the frozen candidate set."
        )

    y_train = _binary_targets(
        train_frame,
        target_column=target_column,
        label="T18 train frame",
    )
    y_validation = _binary_targets(
        validation_frame,
        target_column=target_column,
        label="T18 validation frame",
    )

    if np.unique(y_train).size != 2:
        raise JointGraphTemporalTrainingError("T18 training targets require both classes.")
    if np.unique(y_validation).size != 2:
        raise JointGraphTemporalTrainingError("T18 validation targets require both classes.")

    set_global_seed(seed)

    model = build_joint_graph_temporal_model(
        protocol,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            class_positive_weight(y_train),
            dtype=torch.float32,
            device=device,
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=protocol.weight_decay,
    )

    (
        best_state,
        best_pr_auc,
        best_epoch,
        trained_epochs,
        stale_epochs,
    ) = initial_early_stopping_state()

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    started = time.perf_counter()

    for epoch in range(
        1,
        protocol.max_epochs + 1,
    ):
        trained_epochs = epoch

        _train_epoch(
            model,
            train_frame=train_frame,
            target_column=target_column,
            graph_data=graph_data,
            sequence_index=sequence_index,
            sequence_mean=sequence_mean,
            sequence_scale=sequence_scale,
            protocol=protocol,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        validation_scores, _ = predict_joint_frame(
            model,
            frame=validation_frame,
            graph_data=graph_data,
            sequence_index=sequence_index,
            sequence_mean=sequence_mean,
            sequence_scale=sequence_scale,
            protocol=protocol,
            device=device,
        )

        validation_pr_auc = float(
            average_precision_score(
                y_validation,
                validation_scores,
            )
        )

        if not np.isfinite(validation_pr_auc):
            raise JointGraphTemporalTrainingError("T18 validation PR-AUC is non-finite.")

        if validation_pr_auc > best_pr_auc + protocol.min_delta:
            best_pr_auc = validation_pr_auc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1

        if stale_epochs >= protocol.patience:
            break

    if device.type == "cuda":
        torch.cuda.synchronize()

    fit_seconds = time.perf_counter() - started

    if best_state is None or best_epoch < 1:
        raise JointGraphTemporalTrainingError(
            "T18 training produced no valid validation checkpoint."
        )

    model.load_state_dict(best_state)

    peak_gpu_memory_bytes = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    )

    return JointGraphTemporalCandidateResult(
        model=model,
        seed=seed,
        learning_rate=learning_rate,
        best_epoch=best_epoch,
        trained_epochs=trained_epochs,
        best_validation_pr_auc=best_pr_auc,
        fit_seconds=fit_seconds,
        parameter_count=parameter_count(model),
        peak_gpu_memory_bytes=peak_gpu_memory_bytes,
    )


def select_learning_rate_for_seed(
    *,
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    target_column: str,
    graph_data: TemporalGraphData,
    sequence_index: CausalSequenceIndex,
    sequence_mean: np.ndarray,
    sequence_scale: np.ndarray,
    protocol: JointGraphTemporalProtocol,
    seed: int,
    device: torch.device,
) -> JointGraphTemporalSelectionResult:
    """Select one frozen T18 LR using validation only."""
    validate_protocol(protocol)

    candidates: list[JointGraphTemporalCandidateResult] = []

    selection_rows: list[LearningRateSelectionRow] = []

    for learning_rate in protocol.candidate_learning_rates:
        candidate = train_joint_graph_temporal_candidate(
            train_frame=train_frame,
            validation_frame=validation_frame,
            target_column=target_column,
            graph_data=graph_data,
            sequence_index=sequence_index,
            sequence_mean=sequence_mean,
            sequence_scale=sequence_scale,
            protocol=protocol,
            learning_rate=learning_rate,
            seed=seed,
            device=device,
        )

        candidates.append(candidate)
        selection_rows.append(
            LearningRateSelectionRow(
                seed=seed,
                learning_rate=learning_rate,
                best_epoch=candidate.best_epoch,
                trained_epochs=candidate.trained_epochs,
                validation_pr_auc=candidate.best_validation_pr_auc,
                fit_seconds=candidate.fit_seconds,
            )
        )

    if len(candidates) != len(protocol.candidate_learning_rates):
        raise JointGraphTemporalTrainingError(
            "T18 LR search did not evaluate every frozen candidate."
        )

    winner = max(
        candidates,
        key=lambda item: (
            item.best_validation_pr_auc,
            -item.learning_rate,
        ),
    )

    return JointGraphTemporalSelectionResult(
        training=winner,
        candidates=tuple(selection_rows),
    )
