"""Reusable neural-network utilities for leakage-controlled baselines."""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class NeuralModelingError(RuntimeError):
    """Raised when a neural experiment violates a frozen modeling rule."""


@dataclass(frozen=True, slots=True)
class NeuralTrainingResult:
    """Best validation-selected neural model and training metadata."""

    model: nn.Module
    best_epoch: int
    trained_epochs: int
    best_validation_pr_auc: float
    fit_seconds: float
    parameter_count: int
    device: str


class TabularMLP(nn.Module):
    """Small feed-forward network for strict-causal tabular predictors."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int],
        dropout: float,
    ) -> None:
        super().__init__()
        if input_dim < 1:
            raise NeuralModelingError("input_dim must be positive.")
        if not hidden_dims or any(dim < 1 for dim in hidden_dims):
            raise NeuralModelingError("hidden_dims must contain positive dimensions.")
        if not 0.0 <= dropout < 1.0:
            raise NeuralModelingError("dropout must lie in [0, 1).")

        layers: list[nn.Module] = []
        previous_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend(
                (
                    nn.Linear(previous_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                )
            )
            previous_dim = hidden_dim
        layers.append(nn.Linear(previous_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Return one logit per sample."""
        logits: torch.Tensor = self.network(features)
        return logits.squeeze(-1)


class BinaryFocalLoss(nn.Module):
    """Binary focal loss kept available for validation-only loss comparison."""

    def __init__(
        self,
        *,
        alpha: float = 0.25,
        gamma: float = 2.0,
    ) -> None:
        super().__init__()
        if not 0.0 < alpha < 1.0:
            raise NeuralModelingError("Focal alpha must lie in (0, 1).")
        if gamma < 0.0:
            raise NeuralModelingError("Focal gamma must be non-negative.")
        self.alpha = alpha
        self.gamma = gamma

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Compute mean binary focal loss."""
        probabilities = torch.sigmoid(logits)
        probabilities = probabilities.clamp(1.0e-7, 1.0 - 1.0e-7)
        positive_loss = (
            -self.alpha
            * targets
            * torch.pow(1.0 - probabilities, self.gamma)
            * torch.log(probabilities)
        )
        negative_loss = (
            -(1.0 - self.alpha)
            * (1.0 - targets)
            * torch.pow(probabilities, self.gamma)
            * torch.log(1.0 - probabilities)
        )
        return (positive_loss + negative_loss).mean()


def resolve_torch_device(requested: str) -> torch.device:
    """Resolve one explicit or automatic PyTorch device."""
    normalized = requested.strip().lower()
    if normalized == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if normalized == "cuda":
        if not torch.cuda.is_available():
            raise NeuralModelingError("CUDA was requested but is not available.")
        return torch.device("cuda")
    if normalized == "cpu":
        return torch.device("cpu")
    raise NeuralModelingError("Device must be one of: auto, cuda, cpu.")


def class_positive_weight(targets: np.ndarray) -> float:
    """Return negative/positive ratio computed from training labels only."""
    if targets.ndim != 1 or len(targets) == 0:
        raise NeuralModelingError("Training targets must be a non-empty 1-D array.")
    positives = int(targets.sum())
    negatives = int(len(targets) - positives)
    if positives < 1 or negatives < 1:
        raise NeuralModelingError("Training targets must contain both classes.")
    return float(negatives / positives)


def parameter_count(model: nn.Module) -> int:
    """Count trainable parameters."""
    return int(
        sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    )


def predict_probabilities(
    model: nn.Module,
    features: np.ndarray,
    *,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, float]:
    """Predict probabilities with deterministic ordered batching."""
    if features.ndim != 2:
        raise NeuralModelingError("Prediction features must be 2-D.")
    if batch_size < 1:
        raise NeuralModelingError("batch_size must be positive.")

    tensor = torch.from_numpy(np.asarray(features, dtype=np.float32))
    loader = DataLoader(
        TensorDataset(tensor),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    model.eval()
    parts: list[np.ndarray] = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()

    with torch.inference_mode():
        for (batch_features,) in loader:
            batch_features = batch_features.to(
                device,
                non_blocking=device.type == "cuda",
            )
            logits = model(batch_features)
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
    elapsed = time.perf_counter() - start

    if not parts:
        raise NeuralModelingError("Prediction loader produced no batches.")
    return np.concatenate(parts), elapsed


def train_tabular_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    *,
    hidden_dims: Sequence[int],
    dropout: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    min_delta: float,
    learning_rate: float,
    weight_decay: float,
    gradient_clip_norm: float,
    seed: int,
    device: torch.device,
    loss_name: str,
) -> NeuralTrainingResult:
    """Train one MLP and select the checkpoint by validation PR-AUC."""
    if x_train.ndim != 2 or x_validation.ndim != 2:
        raise NeuralModelingError("MLP features must be 2-D.")
    if x_train.shape[1] != x_validation.shape[1]:
        raise NeuralModelingError("Train/validation feature dimensions differ.")
    if y_train.ndim != 1 or y_validation.ndim != 1:
        raise NeuralModelingError("MLP targets must be 1-D.")
    if len(x_train) != len(y_train) or len(x_validation) != len(y_validation):
        raise NeuralModelingError("Feature and target row counts are inconsistent.")
    if max_epochs < 1 or patience < 1:
        raise NeuralModelingError("max_epochs and patience must be positive.")
    if batch_size < 1:
        raise NeuralModelingError("batch_size must be positive.")
    if learning_rate <= 0.0 or weight_decay < 0.0:
        raise NeuralModelingError("Invalid optimizer hyperparameters.")
    if gradient_clip_norm <= 0.0:
        raise NeuralModelingError("gradient_clip_norm must be positive.")

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = TabularMLP(
        input_dim=x_train.shape[1],
        hidden_dims=hidden_dims,
        dropout=dropout,
    ).to(device)

    normalized_loss = loss_name.strip().lower()
    if normalized_loss == "weighted_bce":
        positive_weight = class_positive_weight(y_train)
        criterion: nn.Module = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(
                positive_weight,
                dtype=torch.float32,
                device=device,
            )
        )
    elif normalized_loss == "focal":
        criterion = BinaryFocalLoss()
    else:
        raise NeuralModelingError("loss_name must be weighted_bce or focal.")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    train_features = torch.from_numpy(np.asarray(x_train, dtype=np.float32))
    train_targets = torch.from_numpy(np.asarray(y_train, dtype=np.float32))
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(train_features, train_targets),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    best_state: dict[str, torch.Tensor] | None = None
    best_pr_auc = -math.inf
    best_epoch = 0
    stale_epochs = 0
    trained_epochs = 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    fit_start = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        trained_epochs = epoch
        model.train()
        for batch_features, batch_targets in train_loader:
            batch_features = batch_features.to(
                device,
                non_blocking=device.type == "cuda",
            )
            batch_targets = batch_targets.to(
                device,
                non_blocking=device.type == "cuda",
            )

            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_features)
            loss = criterion(logits, batch_targets)
            loss.backward()
            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=gradient_clip_norm,
            )
            optimizer.step()

        validation_scores, _ = predict_probabilities(
            model,
            x_validation,
            device=device,
            batch_size=batch_size,
        )
        validation_pr_auc = float(
            average_precision_score(
                y_validation,
                validation_scores,
            )
        )

        if validation_pr_auc > best_pr_auc + min_delta:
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

    if best_state is None or best_epoch < 1:
        raise NeuralModelingError("Training did not produce a valid validation checkpoint.")
    model.load_state_dict(best_state)

    return NeuralTrainingResult(
        model=model,
        best_epoch=best_epoch,
        trained_epochs=trained_epochs,
        best_validation_pr_auc=best_pr_auc,
        fit_seconds=fit_seconds,
        parameter_count=parameter_count(model),
        device=device.type,
    )


def initial_early_stopping_state() -> tuple[
    dict[str, torch.Tensor] | None,
    float,
    int,
    int,
    int,
]:
    """Return the canonical initial state for validation early stopping."""
    return None, float("-inf"), 0, 0, 0
