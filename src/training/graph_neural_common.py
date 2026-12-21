"""Reusable full-batch neural utilities for graph node classifiers."""

from __future__ import annotations

import copy
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from src.training.neural_common import (
    NeuralModelingError,
    class_positive_weight,
    initial_early_stopping_state,
    parameter_count,
)

NodeLogitForward = Callable[[nn.Module], torch.Tensor]


@dataclass(frozen=True, slots=True)
class GraphTrainingResult:
    """Validation-selected full-batch graph model and training metadata."""

    model: nn.Module
    best_epoch: int
    trained_epochs: int
    best_validation_pr_auc: float
    fit_seconds: float
    parameter_count: int
    device: str
    peak_gpu_memory_bytes: int


def _as_feature_tensor(
    features: np.ndarray,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Copy one float32 feature matrix to the requested device."""
    array = np.array(
        features,
        dtype=np.float32,
        copy=True,
        order="C",
    )
    return torch.from_numpy(array).to(device)


def _as_edge_tensor(
    edge_index: torch.Tensor,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Copy one int64 edge index to the requested device."""
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise NeuralModelingError("Graph edge_index must have shape [2, num_edges].")
    return edge_index.to(device=device, dtype=torch.long)


def _as_node_tensor(
    node_ids: np.ndarray,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Copy one 1-D node index vector to the requested device."""
    array = np.array(
        node_ids,
        dtype=np.int64,
        copy=True,
        order="C",
    )
    if array.ndim != 1 or len(array) == 0:
        raise NeuralModelingError("Node identifiers must be a non-empty 1-D array.")
    return torch.from_numpy(array).to(device)


def predict_selected_node_scores(
    model: nn.Module,
    node_ids: np.ndarray,
    forward_logits: NodeLogitForward,
    *,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    """Time one forward pass and return probabilities for selected nodes."""
    node_tensor = _as_node_tensor(node_ids, device=device)
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        logits = forward_logits(model)
        probabilities = torch.sigmoid(logits[node_tensor])
        scores = np.asarray(
            probabilities.detach().cpu().numpy(),
            dtype=np.float64,
        )
    if device.type == "cuda":
        torch.cuda.synchronize()
    return scores, time.perf_counter() - start


def _validation_average_precision(
    logits: torch.Tensor,
    node_ids: torch.Tensor,
    targets: np.ndarray,
) -> float:
    """Compute validation PR-AUC from selected node logits."""
    probabilities = torch.sigmoid(logits[node_ids]).detach().cpu().numpy()
    scores = np.asarray(probabilities, dtype=np.float64)
    return float(average_precision_score(targets, scores))


def _checkpoint_improved(
    current: float,
    best: float,
    *,
    min_delta: float,
) -> bool:
    """Return whether validation performance clears the frozen margin."""
    return current > best + min_delta


def train_full_batch_node_classifier(
    model: nn.Module,
    train_node_ids: np.ndarray,
    train_targets: np.ndarray,
    validation_node_ids: np.ndarray,
    validation_targets: np.ndarray,
    train_forward_logits: NodeLogitForward,
    validation_forward_logits: NodeLogitForward,
    *,
    max_epochs: int,
    patience: int,
    min_delta: float,
    learning_rate: float,
    weight_decay: float,
    gradient_clip_norm: float,
    seed: int,
    device: torch.device,
) -> GraphTrainingResult:
    """Train any full-batch node classifier using validation PR-AUC stopping."""
    if max_epochs < 1 or patience < 1:
        raise NeuralModelingError("max_epochs and patience must be positive.")
    if learning_rate <= 0.0 or weight_decay < 0.0:
        raise NeuralModelingError("Invalid graph optimizer hyperparameters.")
    if gradient_clip_norm <= 0.0:
        raise NeuralModelingError("gradient_clip_norm must be positive.")
    train_nodes = _as_node_tensor(train_node_ids, device=device)
    validation_nodes = _as_node_tensor(
        validation_node_ids,
        device=device,
    )
    if len(train_node_ids) != len(train_targets):
        raise NeuralModelingError("Training node indices and labels are misaligned.")
    if len(validation_node_ids) != len(validation_targets):
        raise NeuralModelingError("Validation node indices and labels are misaligned.")

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = model.to(device)
    train_y = torch.from_numpy(np.asarray(train_targets, dtype=np.float32)).to(device)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            class_positive_weight(train_targets),
            dtype=torch.float32,
            device=device,
        )
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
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
    fit_start = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        trained_epochs = epoch
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_logits = train_forward_logits(model)
        loss = criterion(train_logits[train_nodes], train_y)
        loss.backward()
        nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=gradient_clip_norm,
        )
        optimizer.step()

        model.eval()
        with torch.inference_mode():
            validation_pr_auc = _validation_average_precision(
                validation_forward_logits(model),
                validation_nodes,
                validation_targets,
            )

        if _checkpoint_improved(
            validation_pr_auc,
            best_pr_auc,
            min_delta=min_delta,
        ):
            best_pr_auc = validation_pr_auc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    fit_seconds = time.perf_counter() - fit_start
    if best_state is None:
        raise NeuralModelingError("Graph training produced no validation checkpoint.")
    model.load_state_dict(best_state)

    peak_gpu_memory_bytes = 0
    if device.type == "cuda":
        peak_gpu_memory_bytes = int(torch.cuda.max_memory_allocated(device))
    return GraphTrainingResult(
        model=model,
        best_epoch=best_epoch,
        trained_epochs=trained_epochs,
        best_validation_pr_auc=best_pr_auc,
        fit_seconds=fit_seconds,
        parameter_count=parameter_count(model),
        device=device.type,
        peak_gpu_memory_bytes=peak_gpu_memory_bytes,
    )


def predict_graph_nodes(
    model: nn.Module,
    features: np.ndarray,
    edge_index: torch.Tensor,
    node_ids: np.ndarray,
    *,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    """Predict selected homogeneous graph nodes."""
    if features.ndim != 2:
        raise NeuralModelingError("Graph features must be 2-D.")
    feature_tensor = _as_feature_tensor(features, device=device)
    edge_tensor = _as_edge_tensor(edge_index, device=device)
    return predict_selected_node_scores(
        model,
        node_ids,
        lambda current: current(feature_tensor, edge_tensor),
        device=device,
    )


def train_full_batch_graph_classifier(
    model: nn.Module,
    train_features: np.ndarray,
    train_edge_index: torch.Tensor,
    train_node_ids: np.ndarray,
    train_targets: np.ndarray,
    validation_features: np.ndarray,
    validation_edge_index: torch.Tensor,
    validation_node_ids: np.ndarray,
    validation_targets: np.ndarray,
    *,
    max_epochs: int,
    patience: int,
    min_delta: float,
    learning_rate: float,
    weight_decay: float,
    gradient_clip_norm: float,
    seed: int,
    device: torch.device,
) -> GraphTrainingResult:
    """Retain the canonical T14 homogeneous training interface."""
    train_x = _as_feature_tensor(train_features, device=device)
    train_edges = _as_edge_tensor(train_edge_index, device=device)
    validation_x = _as_feature_tensor(
        validation_features,
        device=device,
    )
    validation_edges = _as_edge_tensor(
        validation_edge_index,
        device=device,
    )
    return train_full_batch_node_classifier(
        model,
        train_node_ids,
        train_targets,
        validation_node_ids,
        validation_targets,
        lambda current: current(train_x, train_edges),
        lambda current: current(validation_x, validation_edges),
        max_epochs=max_epochs,
        patience=patience,
        min_delta=min_delta,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        gradient_clip_norm=gradient_clip_norm,
        seed=seed,
        device=device,
    )
