"""Shared differentiable training primitives for T18 graph-temporal fusion."""

from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from src.training.strict_causal_common import StrictCausalTrainingError
from src.training.strict_causal_joint_graph_temporal import (
    GRAPH_EMBEDDING_DIM,
    JointGraphTemporalBinaryClassifier,
)
from src.training.strict_causal_temporal_common import TemporalSequenceBatch


def _validate_timestep_training_inputs(
    *,
    graph_features: np.ndarray,
    graph_node_ids: np.ndarray,
    temporal_batch: TemporalSequenceBatch,
    targets: np.ndarray,
    batch_size: int,
) -> None:
    """Reject malformed graph-temporal timestep training inputs."""
    if graph_features.ndim != 2:
        raise StrictCausalTrainingError("Graph features must be a rank-two matrix.")
    if graph_features.dtype != np.float32:
        raise StrictCausalTrainingError("Graph features must use float32.")
    if not np.isfinite(graph_features).all():
        raise StrictCausalTrainingError("Graph features contain non-finite values.")

    node_ids = np.asarray(graph_node_ids)
    if node_ids.ndim != 1:
        raise StrictCausalTrainingError("Graph node IDs must be one-dimensional.")
    if not np.issubdtype(node_ids.dtype, np.integer):
        raise StrictCausalTrainingError("Graph node IDs must be integers.")

    target_values = np.asarray(targets)
    if target_values.ndim != 1:
        raise StrictCausalTrainingError("Timestep targets must be one-dimensional.")

    observation_count = len(node_ids)
    if observation_count == 0:
        raise StrictCausalTrainingError("Timestep training observations cannot be empty.")
    if len(temporal_batch.values) != observation_count:
        raise StrictCausalTrainingError("Temporal and graph observation counts differ.")
    if len(target_values) != observation_count:
        raise StrictCausalTrainingError("Target and graph observation counts differ.")
    if batch_size < 1:
        raise StrictCausalTrainingError("Temporal microbatch size must be positive.")
    if np.any(node_ids < 0):
        raise StrictCausalTrainingError("Graph node IDs cannot be negative.")
    if np.any(node_ids >= graph_features.shape[0]):
        raise StrictCausalTrainingError("Graph node ID exceeds the causal feature-state range.")
    if not np.isin(target_values, (0, 1)).all():
        raise StrictCausalTrainingError("Timestep targets must be binary.")


def _temporal_microbatch_tensors(
    node_ids: np.ndarray,
    temporal_batch: TemporalSequenceBatch,
    *,
    start: int,
    stop: int,
    device: torch.device,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Move one aligned graph-temporal microbatch to the target device."""
    selected_nodes_array = np.array(
        node_ids[start:stop],
        dtype=np.int64,
        copy=True,
    )
    sequences_array = np.array(
        temporal_batch.values[start:stop],
        copy=True,
    )
    valid_mask_array = np.array(
        temporal_batch.valid_mask[start:stop],
        copy=True,
    )

    selected_nodes = torch.from_numpy(selected_nodes_array).to(
        device=device,
        dtype=torch.long,
        non_blocking=device.type == "cuda",
    )
    sequences = torch.from_numpy(sequences_array).to(
        device,
        non_blocking=device.type == "cuda",
    )
    valid_mask = torch.from_numpy(valid_mask_array).to(
        device,
        non_blocking=device.type == "cuda",
    )

    return selected_nodes, sequences, valid_mask


def train_joint_causal_timestep(
    model: JointGraphTemporalBinaryClassifier,
    *,
    graph_features: np.ndarray,
    edge_index: torch.Tensor,
    graph_node_ids: np.ndarray,
    temporal_batch: TemporalSequenceBatch,
    targets: np.ndarray,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    gradient_clip_norm: float,
    device: torch.device,
) -> float:
    """Train one causal timestep with one structural backward pass.

    Temporal and fusion gradients are accumulated over microbatches. Graph
    embedding gradients are accumulated explicitly and propagated through the
    graph branch once after all temporal microbatches have been processed.
    """
    _validate_timestep_training_inputs(
        graph_features=graph_features,
        graph_node_ids=graph_node_ids,
        temporal_batch=temporal_batch,
        targets=targets,
        batch_size=batch_size,
    )
    if gradient_clip_norm <= 0.0:
        raise StrictCausalTrainingError("gradient_clip_norm must be positive.")

    model.train()
    optimizer.zero_grad(set_to_none=True)

    features_tensor = torch.from_numpy(graph_features).to(
        device,
        non_blocking=device.type == "cuda",
    )
    edges_tensor = edge_index.to(
        device,
        non_blocking=device.type == "cuda",
    )

    graph_all = model.graph_branch(
        features_tensor,
        edges_tensor,
    )
    if graph_all.ndim != 2:
        raise StrictCausalTrainingError("Graph encoder must return rank-two embeddings.")
    if graph_all.shape != (
        graph_features.shape[0],
        GRAPH_EMBEDDING_DIM,
    ):
        raise StrictCausalTrainingError(
            "Graph encoder output does not match the frozen 32-D T18 contract."
        )
    if not torch.isfinite(graph_all).all():
        raise StrictCausalTrainingError("Graph encoder produced non-finite embeddings.")

    graph_gradient = torch.zeros_like(graph_all)
    node_ids = np.asarray(graph_node_ids, dtype=np.int64)
    target_values = np.asarray(targets, dtype=np.float32)
    observation_count = len(node_ids)
    total_loss = 0.0

    for start in range(0, observation_count, batch_size):
        stop = min(start + batch_size, observation_count)

        (
            selected_nodes,
            sequences,
            valid_mask,
        ) = _temporal_microbatch_tensors(
            node_ids,
            temporal_batch,
            start=start,
            stop=stop,
            device=device,
        )
        target_tensor = torch.from_numpy(target_values[start:stop]).to(
            device,
            non_blocking=device.type == "cuda",
        )

        selected_graph = (
            graph_all.index_select(
                0,
                selected_nodes,
            )
            .detach()
            .requires_grad_(True)
        )

        temporal_embeddings = model.temporal_branch(
            sequences,
            valid_mask,
        )
        logits = model.fusion(
            selected_graph,
            temporal_embeddings,
        )

        if logits.ndim != 1 or logits.shape[0] != stop - start:
            raise StrictCausalTrainingError(
                "Joint timestep microbatch produced an invalid logit shape."
            )
        if not torch.isfinite(logits).all():
            raise StrictCausalTrainingError("Joint timestep microbatch produced non-finite logits.")

        raw_loss = criterion(
            logits,
            target_tensor,
        )
        if raw_loss.ndim != 0:
            raise StrictCausalTrainingError("Joint criterion must return one scalar loss.")

        microbatch_fraction = (stop - start) / observation_count
        scaled_loss = raw_loss * microbatch_fraction

        if not torch.isfinite(scaled_loss):
            raise StrictCausalTrainingError("Joint timestep loss is non-finite.")

        torch.autograd.backward(scaled_loss)

        selected_gradient = selected_graph.grad
        if selected_gradient is None:
            raise StrictCausalTrainingError(
                "Fusion backward did not produce graph-embedding gradients."
            )
        if not torch.isfinite(selected_gradient).all():
            raise StrictCausalTrainingError("Graph-embedding gradients contain non-finite values.")

        with torch.no_grad():
            graph_gradient.index_add_(
                0,
                selected_nodes,
                selected_gradient,
            )

        total_loss += float(raw_loss.detach().cpu()) * microbatch_fraction

        del selected_gradient
        del selected_graph
        del temporal_embeddings
        del logits
        del scaled_loss
        del raw_loss
        del target_tensor
        del selected_nodes
        del sequences
        del valid_mask

    if not torch.isfinite(graph_gradient).all():
        raise StrictCausalTrainingError(
            "Accumulated structural gradient contains non-finite values."
        )

    graph_all.backward(graph_gradient)

    del graph_gradient
    del graph_all
    del features_tensor
    del edges_tensor

    gradient_norm = nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=gradient_clip_norm,
    )
    if not torch.isfinite(gradient_norm):
        raise StrictCausalTrainingError("Joint graph-temporal gradient norm is non-finite.")

    optimizer.step()

    if not np.isfinite(total_loss):
        raise StrictCausalTrainingError("Joint timestep training produced a non-finite loss.")

    return total_loss


def predict_joint_causal_timestep(
    model: JointGraphTemporalBinaryClassifier,
    *,
    graph_features: np.ndarray,
    edge_index: torch.Tensor,
    graph_node_ids: np.ndarray,
    temporal_batch: TemporalSequenceBatch,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    """Predict one causal timestep without retaining training gradients."""
    dummy_targets = np.zeros(
        len(graph_node_ids),
        dtype=np.int8,
    )
    _validate_timestep_training_inputs(
        graph_features=graph_features,
        graph_node_ids=graph_node_ids,
        temporal_batch=temporal_batch,
        targets=dummy_targets,
        batch_size=batch_size,
    )

    model.eval()

    features_tensor = torch.from_numpy(graph_features).to(
        device,
        non_blocking=device.type == "cuda",
    )
    edges_tensor = edge_index.to(
        device,
        non_blocking=device.type == "cuda",
    )
    node_ids = np.asarray(graph_node_ids, dtype=np.int64)

    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()

    with torch.inference_mode():
        graph_all = model.graph_branch(
            features_tensor,
            edges_tensor,
        )

        if graph_all.ndim != 2 or graph_all.shape[1] != GRAPH_EMBEDDING_DIM:
            raise StrictCausalTrainingError(
                "Graph encoder produced an invalid prediction representation."
            )

        score_parts: list[np.ndarray] = []

        for start in range(0, len(node_ids), batch_size):
            stop = min(start + batch_size, len(node_ids))

            (
                selected_nodes,
                sequences,
                valid_mask,
            ) = _temporal_microbatch_tensors(
                node_ids,
                temporal_batch,
                start=start,
                stop=stop,
                device=device,
            )

            graph_selected = graph_all.index_select(
                0,
                selected_nodes,
            )
            temporal_embeddings = model.temporal_branch(
                sequences,
                valid_mask,
            )
            logits = model.fusion(
                graph_selected,
                temporal_embeddings,
            )

            probabilities = torch.sigmoid(logits)
            if not torch.isfinite(probabilities).all():
                raise StrictCausalTrainingError(
                    "Joint prediction produced non-finite probabilities."
                )

            score_parts.append(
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

    scores = np.concatenate(score_parts)
    if len(scores) != len(node_ids):
        raise StrictCausalTrainingError(
            "Joint prediction score count differs from observation count."
        )

    return scores, elapsed
