"""Audit Elliptic++ Actors features for possible future-feature leakage."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.audit.config_common import load_mapping, relative_project_path
from src.audit.config_common import required_mapping as require_config_mapping
from src.audit.dataset_audit import resolve_feature_columns, resolve_project_path
from src.utils.paths import PROJECT_ROOT
from src.utils.reproducibility import file_sha256


class TemporalFeatureAuditError(RuntimeError):
    """Raised when the temporal feature audit cannot be completed safely."""


# Bind the audit-specific exception to the shared configuration utilities.
load_yaml = partial(load_mapping, error_type=TemporalFeatureAuditError)
required_mapping = partial(require_config_mapping, error_type=TemporalFeatureAuditError)
project_path = partial(
    relative_project_path,
    error_type=TemporalFeatureAuditError,
    type_message="Expected a project-root-relative path string.",
)


def dataset_feature_path(dataset_config: Mapping[str, Any]) -> Path:
    """Resolve the Elliptic++ Actors feature CSV."""
    dataset = required_mapping(dataset_config, "dataset")
    schema = required_mapping(dataset_config, "schema")
    features = required_mapping(schema, "features")

    root_value = dataset.get("root")
    file_value = features.get("file")
    if not isinstance(root_value, str) or not isinstance(file_value, str):
        raise TemporalFeatureAuditError(
            "Dataset config must define string dataset.root and schema.features.file."
        )
    return resolve_project_path(root_value) / file_value


def feature_schema(
    feature_path: Path,
    dataset_config: Mapping[str, Any],
) -> tuple[str, str, list[str]]:
    """Resolve address, timestep, and predictor columns."""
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
        raise TemporalFeatureAuditError("Feature address-column candidates must be a sequence.")
    if not isinstance(timestep_candidates_raw, Sequence) or isinstance(
        timestep_candidates_raw, (str, bytes)
    ):
        raise TemporalFeatureAuditError("Feature timestep-column candidates must be a sequence.")

    _, address_column, timestep_column, predictors = resolve_feature_columns(
        feature_path,
        [str(value) for value in address_candidates_raw],
        [str(value) for value in timestep_candidates_raw],
    )
    if len(predictors) != 55:
        raise TemporalFeatureAuditError(
            f"Expected 55 behavioral predictors, found {len(predictors)}."
        )
    return address_column, timestep_column, predictors


def load_canonical_feature_snapshots(
    feature_path: Path,
    dataset_config: Mapping[str, Any],
    *,
    chunk_size: int,
) -> tuple[pd.DataFrame, list[str], int]:
    """Load snapshots and deterministically retain one row per address/timestep."""
    address_column, timestep_column, predictors = feature_schema(
        feature_path,
        dataset_config,
    )
    usecols = [address_column, timestep_column, *predictors]
    frames: list[pd.DataFrame] = []
    seen_keys: set[tuple[str, int]] = set()
    raw_rows = 0

    for chunk in pd.read_csv(
        feature_path,
        usecols=usecols,
        chunksize=chunk_size,
    ):
        raw_rows += len(chunk)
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

        keep_mask: list[bool] = []
        for address, timestep in zip(
            chunk[address_column].astype(str).tolist(),
            chunk[timestep_column].tolist(),
            strict=True,
        ):
            key = (str(address), int(timestep))
            keep = key not in seen_keys
            keep_mask.append(keep)
            if keep:
                seen_keys.add(key)

        selected = chunk.loc[keep_mask].copy()
        if not selected.empty:
            frames.append(selected)

    if not frames:
        raise TemporalFeatureAuditError("No feature rows were loaded.")

    frame = pd.concat(frames, ignore_index=True)
    frame = frame.rename(
        columns={
            address_column: "address",
            timestep_column: "timestep",
        }
    )
    frame["address"] = frame["address"].astype("string")
    frame["timestep"] = frame["timestep"].astype("int64")

    for predictor in predictors:
        frame[predictor] = pd.to_numeric(frame[predictor], errors="coerce")

    frame = frame.sort_values(
        ["address", "timestep"],
        kind="stable",
        ignore_index=True,
    )
    if frame.duplicated(["address", "timestep"]).any():
        raise TemporalFeatureAuditError(
            "Canonical temporal feature frame still contains duplicate keys."
        )
    return frame, predictors, raw_rows


def repeated_wallet_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return snapshots belonging to wallets observed in at least two timesteps."""
    counts = frame.groupby("address", sort=False)["timestep"].transform("size")
    repeated = frame.loc[counts >= 2].copy()
    if repeated.empty:
        raise TemporalFeatureAuditError("No repeated wallets were found.")
    return repeated


def _feature_category(feature: str) -> str:
    """Assign a conservative temporal-risk category."""
    if feature in {
        "last_block_appeared_in",
        "lifetime_in_blocks",
        "num_timesteps_appeared_in",
    }:
        return "future_sensitive_lifecycle"
    if feature in {
        "first_block_appeared_in",
        "first_sent_block",
        "first_received_block",
    }:
        return "event_origin"
    if feature.endswith("_total") or feature in {
        "total_txs",
        "num_txs_as_sender",
        "num_txs_as receiver",
        "num_addr_transacted_multiple",
    }:
        return "count_or_total"
    return "distribution_statistic"


def _per_wallet_transition_stats(
    repeated: pd.DataFrame,
    feature: str,
) -> tuple[int, int, int, int, int]:
    """Count valid, constant, increasing, decreasing, and changed transitions."""
    values = repeated[["address", feature]].copy()
    values["previous"] = values.groupby("address", sort=False)[feature].shift(1)
    valid = values[feature].notna() & values["previous"].notna()
    current = values.loc[valid, feature].to_numpy(dtype=np.float64)
    previous = values.loc[valid, "previous"].to_numpy(dtype=np.float64)
    equal = np.isclose(current, previous, equal_nan=False)
    greater = current > previous
    less = current < previous
    return (
        int(valid.to_numpy(dtype=bool, na_value=False).sum()),
        int(equal.sum()),
        int(greater.sum()),
        int(less.sum()),
        int((~equal).sum()),
    )


def build_feature_dynamics_report(
    repeated: pd.DataFrame,
    predictors: Sequence[str],
) -> pd.DataFrame:
    """Measure within-wallet feature dynamics across chronological snapshots."""
    grouped = repeated.groupby("address", sort=False)
    wallet_count = repeated["address"].nunique()
    records: list[dict[str, Any]] = []

    for feature in predictors:
        nunique = grouped[feature].nunique(dropna=True)
        constant_wallets = int((nunique.le(1)).to_numpy(dtype=bool, na_value=False).sum())
        varying_wallets = int((nunique.gt(1)).to_numpy(dtype=bool, na_value=False).sum())

        first = grouped[feature].first()
        last = grouped[feature].last()
        aligned = pd.concat([first.rename("first"), last.rename("last")], axis=1)
        comparable = aligned["first"].notna() & aligned["last"].notna()
        first_equals_last = int(
            np.isclose(
                aligned.loc[comparable, "first"].to_numpy(dtype=np.float64),
                aligned.loc[comparable, "last"].to_numpy(dtype=np.float64),
                equal_nan=False,
            ).sum()
        )
        comparable_wallets = int(comparable.to_numpy(dtype=bool, na_value=False).sum())

        (
            transition_count,
            equal_transitions,
            increasing_transitions,
            decreasing_transitions,
            changed_transitions,
        ) = _per_wallet_transition_stats(repeated, feature)

        category = _feature_category(feature)
        constant_fraction = constant_wallets / wallet_count
        changed_transition_fraction = (
            changed_transitions / transition_count if transition_count else float("nan")
        )
        nondecreasing_fraction = (
            (equal_transitions + increasing_transitions) / transition_count
            if transition_count
            else float("nan")
        )

        risk_signal = "none"
        if category == "future_sensitive_lifecycle":
            if constant_fraction >= 0.95:
                risk_signal = "high"
            else:
                risk_signal = "moderate" if constant_fraction >= 0.75 else "low"

        records.append(
            {
                "feature": feature,
                "category": category,
                "repeated_wallets": wallet_count,
                "constant_wallets": constant_wallets,
                "varying_wallets": varying_wallets,
                "constant_wallet_fraction": constant_fraction,
                "comparable_first_last_wallets": comparable_wallets,
                "first_equals_last_wallets": first_equals_last,
                "first_equals_last_fraction": (
                    first_equals_last / comparable_wallets if comparable_wallets else float("nan")
                ),
                "transition_count": transition_count,
                "equal_transitions": equal_transitions,
                "increasing_transitions": increasing_transitions,
                "decreasing_transitions": decreasing_transitions,
                "changed_transition_fraction": changed_transition_fraction,
                "nondecreasing_transition_fraction": nondecreasing_fraction,
                "risk_signal": risk_signal,
            }
        )

    return pd.DataFrame.from_records(records)


def build_num_timesteps_diagnostic(repeated: pd.DataFrame) -> dict[str, Any]:
    """Test whether num_timesteps_appeared_in is as-of-time or final-history based."""
    feature = "num_timesteps_appeared_in"
    if feature not in repeated.columns:
        return {"available": False}

    diagnostic = repeated[["address", "timestep", feature]].copy()
    diagnostic["occurrence_rank"] = diagnostic.groupby("address", sort=False).cumcount() + 1
    diagnostic["final_occurrence_count"] = diagnostic.groupby(
        "address",
        sort=False,
    )["timestep"].transform("size")

    valid = diagnostic[feature].notna()
    values = diagnostic.loc[valid, feature].to_numpy(dtype=np.float64)
    ranks = diagnostic.loc[valid, "occurrence_rank"].to_numpy(dtype=np.float64)
    finals = diagnostic.loc[valid, "final_occurrence_count"].to_numpy(dtype=np.float64)
    early = valid & diagnostic["occurrence_rank"].lt(diagnostic["final_occurrence_count"])
    early_values = diagnostic.loc[early, feature].to_numpy(dtype=np.float64)
    early_finals = diagnostic.loc[early, "final_occurrence_count"].to_numpy(dtype=np.float64)

    rank_match = np.isclose(values, ranks, equal_nan=False)
    final_match = np.isclose(values, finals, equal_nan=False)
    early_final_match = np.isclose(
        early_values,
        early_finals,
        equal_nan=False,
    )

    return {
        "available": True,
        "valid_rows": int(valid.to_numpy(dtype=bool, na_value=False).sum()),
        "as_of_occurrence_rank_match_fraction": float(rank_match.mean()),
        "final_occurrence_count_match_fraction": float(final_match.mean()),
        "early_rows": int(early.to_numpy(dtype=bool, na_value=False).sum()),
        "early_rows_matching_final_occurrence_count_fraction": (
            float(early_final_match.mean()) if len(early_final_match) else None
        ),
    }


def derive_decision(
    dynamics: pd.DataFrame,
    timestep_diagnostic: Mapping[str, Any],
) -> dict[str, Any]:
    """Derive a conservative audit decision without silently dropping features."""
    sensitive = dynamics.loc[dynamics["category"].eq("future_sensitive_lifecycle")].copy()
    high_features = (
        sensitive.loc[
            sensitive["risk_signal"] == "high",
            "feature",
        ]
        .astype(str)
        .tolist()
    )

    early_final_fraction = timestep_diagnostic.get(
        "early_rows_matching_final_occurrence_count_fraction"
    )
    decisive_num_timesteps_signal = (
        isinstance(early_final_fraction, (int, float)) and float(early_final_fraction) >= 0.95
    )

    if high_features or decisive_num_timesteps_signal:
        status = "L2_RISK_DETECTED"
        recommendation = (
            "Do not claim strict leakage-controlled temporal evaluation with all "
            "55 actor features. Build and validate a strict causal feature set "
            "before freezing downstream baselines."
        )
    else:
        status = "NO_STRONG_L2_SIGNAL_FROM_EMPIRICAL_AUDIT"
        recommendation = (
            "The empirical audit did not find a strong future-static signature "
            "in the designated lifecycle features. This is not a proof of causal "
            "feature construction; retain the audit artifact and document the "
            "remaining uncertainty."
        )

    return {
        "status": status,
        "high_risk_lifecycle_features": high_features,
        "decisive_num_timesteps_final_history_signal": decisive_num_timesteps_signal,
        "recommendation": recommendation,
    }


def run_audit(config_path: Path) -> dict[str, Any]:
    """Run the complete L2 temporal-feature audit."""
    config = load_yaml(config_path)
    dataset_config_path = project_path(config.get("dataset_config"))
    dataset_config = load_yaml(dataset_config_path)

    audit_config = required_mapping(config, "audit")
    chunk_size = int(audit_config.get("chunk_size", 100_000))
    if chunk_size <= 0:
        raise TemporalFeatureAuditError("'audit.chunk_size' must be positive.")

    outputs = required_mapping(config, "outputs")
    dynamics_path = project_path(outputs.get("feature_dynamics"))
    summary_path = project_path(outputs.get("summary"))

    feature_path = dataset_feature_path(dataset_config)
    frame, predictors, raw_rows = load_canonical_feature_snapshots(
        feature_path,
        dataset_config,
        chunk_size=chunk_size,
    )
    repeated = repeated_wallet_frame(frame)
    dynamics = build_feature_dynamics_report(repeated, predictors)
    timestep_diagnostic = build_num_timesteps_diagnostic(repeated)
    decision = derive_decision(dynamics, timestep_diagnostic)

    dynamics_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    dynamics.to_csv(dynamics_path, index=False)

    summary: dict[str, Any] = {
        "status": "COMPLETED",
        "audit_name": str(config.get("name", "elliptic_pp_actors_l2_temporal_audit")),
        "dataset_config": str(dataset_config_path.relative_to(PROJECT_ROOT)),
        "dataset_config_sha256": file_sha256(dataset_config_path),
        "feature_file": str(feature_path.relative_to(PROJECT_ROOT)),
        "feature_file_sha256": file_sha256(feature_path),
        "raw_rows": raw_rows,
        "canonical_address_timestep_rows": len(frame),
        "duplicate_excess_rows_removed": raw_rows - len(frame),
        "unique_wallets": int(frame["address"].nunique()),
        "repeated_wallets": int(repeated["address"].nunique()),
        "repeated_wallet_rows": len(repeated),
        "predictor_count": len(predictors),
        "num_timesteps_diagnostic": timestep_diagnostic,
        "decision": decision,
        "feature_dynamics": str(dynamics_path.relative_to(PROJECT_ROOT)),
        "methodological_note": (
            "This audit detects empirical signatures consistent with future-feature "
            "leakage. It does not infer undocumented feature-generation code."
        ),
    }
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return summary


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description=(
            "Audit Elliptic++ Actors temporal features for possible future-feature leakage (L2)."
        )
    )
    parser.add_argument(
        "--config",
        default="configs/experiments/feature_temporal_audit.yaml",
        help="Project-root-relative audit configuration path.",
    )
    args = parser.parse_args()
    config_path = Path(args.config)
    if config_path.is_absolute():
        raise TemporalFeatureAuditError("Absolute configuration paths are forbidden.")

    summary = run_audit(PROJECT_ROOT / config_path)
    print("L2 temporal feature audit: COMPLETED")
    print(f"Decision: {summary['decision']['status']}")
    print(f"Canonical rows: {summary['canonical_address_timestep_rows']}")
    print(f"Repeated wallets: {summary['repeated_wallets']}")
    diagnostic = summary["num_timesteps_diagnostic"]
    if diagnostic.get("available"):
        print(
            "num_timesteps early->final match fraction: "
            f"{diagnostic['early_rows_matching_final_occurrence_count_fraction']:.6f}"
        )
    high_risk = summary["decision"]["high_risk_lifecycle_features"]
    print("High-risk lifecycle features: " + (", ".join(high_risk) if high_risk else "none"))


if __name__ == "__main__":
    main()
