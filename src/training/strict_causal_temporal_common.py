"""Shared causal temporal-sequence infrastructure for strict-causal models."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final, cast

import numpy as np
import pandas as pd

from src.training.strict_causal_common import StrictCausalTrainingError


@dataclass(frozen=True, slots=True)
class TemporalSequenceBatch:
    """One fixed-length causal sequence batch and its validity mask."""

    values: np.ndarray
    valid_mask: np.ndarray

    def __post_init__(self) -> None:
        """Validate sequence tensor and mask shapes."""
        if self.values.ndim != 3:
            raise StrictCausalTrainingError("Temporal sequence values must have shape [N, L, F].")
        if self.valid_mask.ndim != 2:
            raise StrictCausalTrainingError("Temporal sequence mask must have shape [N, L].")
        if self.values.shape[:2] != self.valid_mask.shape:
            raise StrictCausalTrainingError(
                "Temporal sequence values and mask have incompatible shapes."
            )
        if self.values.dtype != np.float32:
            raise StrictCausalTrainingError("Temporal sequence values must use float32.")
        if self.valid_mask.dtype != np.bool_:
            raise StrictCausalTrainingError("Temporal sequence validity mask must be Boolean.")
        if not np.isfinite(self.values).all():
            raise StrictCausalTrainingError("Temporal sequence values contain non-finite entries.")
        if not self.valid_mask[:, -1].all():
            raise StrictCausalTrainingError(
                "Every temporal sequence must end in one valid current state."
            )


@dataclass(frozen=True, slots=True)
class AddressHistory:
    """Sorted causal states for one blockchain address."""

    timesteps: np.ndarray
    values: np.ndarray

    def __post_init__(self) -> None:
        """Validate one address-specific causal history."""
        if self.timesteps.ndim != 1:
            raise StrictCausalTrainingError("Address history timesteps must be one-dimensional.")
        if self.values.ndim != 2:
            raise StrictCausalTrainingError("Address history values must be two-dimensional.")
        if len(self.timesteps) != len(self.values) or len(self.timesteps) == 0:
            raise StrictCausalTrainingError("Address history timestep/value lengths are invalid.")
        if np.any(np.diff(self.timesteps) <= 0):
            raise StrictCausalTrainingError(
                "Address history timesteps must be strictly increasing."
            )


class CausalSequenceIndex:
    """Index strict-causal snapshots for leakage-free temporal lookup."""

    def __init__(
        self,
        snapshots: pd.DataFrame,
        predictors: tuple[str, ...],
    ) -> None:
        """Build deterministic address histories from causal snapshots."""
        if len(predictors) != 9:
            raise StrictCausalTrainingError(
                "Temporal modeling requires exactly nine causal predictors."
            )
        required = {"address", "timestep", *predictors}
        missing = required.difference(snapshots.columns)
        if missing:
            raise StrictCausalTrainingError(
                f"Temporal snapshots are missing columns: {sorted(missing)}"
            )

        selected_columns = ["address", "timestep", *predictors]
        frame = pd.DataFrame(
            snapshots.loc[:, selected_columns],
            copy=True,
        )
        frame["address"] = pd.Series(
            frame["address"],
            dtype="string",
            copy=False,
        )
        timestep_values = np.asarray(
            pd.to_numeric(
                frame["timestep"],
                errors="raise",
            ),
            dtype=np.int64,
        )
        frame["timestep"] = timestep_values

        if bool(frame.duplicated(["address", "timestep"]).any()):
            raise StrictCausalTrainingError(
                "Temporal snapshots contain duplicate address/timestep keys."
            )

        predictor_columns = list(predictors)
        predictor_values = np.column_stack(
            [
                np.asarray(
                    pd.to_numeric(
                        frame[column],
                        errors="raise",
                    ),
                    dtype=np.float32,
                )
                for column in predictor_columns
            ]
        )
        if not np.isfinite(predictor_values).all():
            raise StrictCausalTrainingError(
                "Temporal snapshots contain non-finite predictor values."
            )
        frame.loc[:, predictor_columns] = predictor_values

        frame = pd.DataFrame(
            frame.sort_values(
                by=["address", "timestep"],
                kind="mergesort",
            ),
            copy=False,
        ).reset_index(drop=True)

        histories: dict[str, AddressHistory] = {}
        groupby = cast(
            Callable[..., Any],
            frame.groupby,
        )
        for address, group in groupby(
            "address",
            sort=False,
            observed=True,
        ):
            timestep_values = group["timestep"].to_numpy(
                dtype=np.int64,
                copy=True,
            )
            value_matrix = group.loc[:, list(predictors)].to_numpy(
                dtype=np.float32,
                copy=True,
            )
            histories[str(address)] = AddressHistory(
                timesteps=timestep_values,
                values=value_matrix,
            )

        if not histories:
            raise StrictCausalTrainingError("Temporal snapshot index cannot be empty.")

        self._predictors: Final[tuple[str, ...]] = predictors
        self._histories = histories

    @property
    def predictors(self) -> tuple[str, ...]:
        """Return the frozen predictor schema."""
        return self._predictors

    @property
    def address_count(self) -> int:
        """Return the number of indexed addresses."""
        return len(self._histories)

    def sequence_at(
        self,
        address: str,
        timestep: int,
        *,
        sequence_length: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the most recent causal states ending at or before timestep."""
        if sequence_length < 1:
            raise StrictCausalTrainingError("Temporal sequence length must be positive.")
        history = self._histories.get(str(address))
        if history is None:
            raise StrictCausalTrainingError(
                f"Address {address!r} is missing from causal snapshots."
            )

        stop = int(
            np.searchsorted(
                history.timesteps,
                int(timestep),
                side="right",
            )
        )
        if stop == 0:
            raise StrictCausalTrainingError(
                "No causal state exists at or before the requested timestep."
            )

        start = max(0, stop - sequence_length)
        selected = history.values[start:stop]
        selected_timesteps = history.timesteps[start:stop]
        if np.any(selected_timesteps > int(timestep)):
            raise StrictCausalTrainingError("Future temporal state entered a causal sequence.")

        feature_count = len(self._predictors)
        sequence = np.zeros(
            (sequence_length, feature_count),
            dtype=np.float32,
        )
        valid = np.zeros(sequence_length, dtype=np.bool_)
        used = len(selected)
        sequence[-used:] = selected
        valid[-used:] = True
        return sequence, valid

    def batch_for_frame(
        self,
        observations: pd.DataFrame,
        *,
        sequence_length: int,
    ) -> TemporalSequenceBatch:
        """Build fixed-length causal histories for one observation frame."""
        required = {"address", "timestep"}
        missing = required.difference(observations.columns)
        if missing:
            raise StrictCausalTrainingError(
                f"Temporal observations are missing columns: {sorted(missing)}"
            )
        if observations.empty:
            raise StrictCausalTrainingError("Temporal observations cannot be empty.")

        count = len(observations)
        features = len(self._predictors)
        values = np.zeros(
            (count, sequence_length, features),
            dtype=np.float32,
        )
        mask = np.zeros(
            (count, sequence_length),
            dtype=np.bool_,
        )

        addresses = np.asarray(
            observations["address"].astype(str),
            dtype=str,
        )
        timesteps = np.asarray(
            pd.to_numeric(
                observations["timestep"],
                errors="raise",
            ),
            dtype=np.int64,
        )

        for index, (address, timestep) in enumerate(zip(addresses, timesteps, strict=True)):
            sequence, valid = self.sequence_at(
                str(address),
                int(timestep),
                sequence_length=sequence_length,
            )
            values[index] = sequence
            mask[index] = valid

        return TemporalSequenceBatch(values=values, valid_mask=mask)


def fit_sequence_standardization(
    snapshots: pd.DataFrame,
    train_addresses: set[str],
    predictors: tuple[str, ...],
    *,
    train_cutoff: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-feature mean/std using unique Train-address states at <= cutoff."""
    if not train_addresses:
        raise StrictCausalTrainingError(
            "Train address set cannot be empty for temporal standardization."
        )
    subset = snapshots.loc[
        snapshots["address"].astype(str).isin(train_addresses)
        & (
            pd.to_numeric(
                snapshots["timestep"],
                errors="raise",
            )
            <= int(train_cutoff)
        ),
        list(predictors),
    ]
    if subset.empty:
        raise StrictCausalTrainingError("No causal Train states are available for standardization.")

    matrix = subset.apply(
        pd.to_numeric,
        errors="raise",
    ).to_numpy(dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise StrictCausalTrainingError("Temporal standardization data contain non-finite values.")

    mean = matrix.mean(axis=0)
    scale = matrix.std(axis=0, ddof=0)
    if np.any(scale <= 0.0) or not np.isfinite(scale).all():
        raise StrictCausalTrainingError(
            "Temporal standardization encountered a zero/non-finite scale."
        )
    return (
        np.asarray(mean, dtype=np.float32),
        np.asarray(scale, dtype=np.float32),
    )


def standardize_sequence_batch(
    batch: TemporalSequenceBatch,
    mean: np.ndarray,
    scale: np.ndarray,
) -> TemporalSequenceBatch:
    """Apply train-fitted standardization without altering padded positions."""
    feature_count = batch.values.shape[2]
    if mean.shape != (feature_count,) or scale.shape != (feature_count,):
        raise StrictCausalTrainingError(
            "Temporal standardization vectors have incompatible shapes."
        )
    if np.any(scale <= 0.0):
        raise StrictCausalTrainingError("Temporal standardization scale must be strictly positive.")

    standardized = np.zeros_like(batch.values, dtype=np.float32)
    valid_values = batch.values[batch.valid_mask]
    standardized[batch.valid_mask] = (valid_values - mean) / scale
    if not np.isfinite(standardized).all():
        raise StrictCausalTrainingError(
            "Standardized temporal sequences contain non-finite values."
        )
    return TemporalSequenceBatch(
        values=standardized,
        valid_mask=batch.valid_mask.copy(),
    )
