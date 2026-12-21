"""Tests for Elliptic++ temporal feature leakage audit."""

from __future__ import annotations

import pandas as pd

from src.audit.feature_temporal_audit import (
    build_feature_dynamics_report,
    build_num_timesteps_diagnostic,
    derive_decision,
)


def _synthetic_frame(*, final_history: bool) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for address, base in (("a", 100), ("b", 200)):
        final_count = 3
        for rank, timestep in enumerate((1, 2, 3), start=1):
            rows.append(
                {
                    "address": address,
                    "timestep": timestep,
                    "last_block_appeared_in": (base + 30 if final_history else base + 10 * rank),
                    "lifetime_in_blocks": (30 if final_history else 10 * rank),
                    "num_timesteps_appeared_in": (final_count if final_history else rank),
                    "total_txs": (9 if final_history else 3 * rank),
                }
            )
    return pd.DataFrame(rows)


def test_num_timesteps_detects_final_history_signature() -> None:
    frame = _synthetic_frame(final_history=True)
    diagnostic = build_num_timesteps_diagnostic(frame)
    assert diagnostic["early_rows_matching_final_occurrence_count_fraction"] == 1.0


def test_num_timesteps_accepts_as_of_rank_signature() -> None:
    frame = _synthetic_frame(final_history=False)
    diagnostic = build_num_timesteps_diagnostic(frame)
    assert diagnostic["as_of_occurrence_rank_match_fraction"] == 1.0
    assert diagnostic["early_rows_matching_final_occurrence_count_fraction"] == 0.0


def test_decision_flags_future_static_lifecycle_features() -> None:
    frame = _synthetic_frame(final_history=True)
    predictors = [
        "last_block_appeared_in",
        "lifetime_in_blocks",
        "num_timesteps_appeared_in",
        "total_txs",
    ]
    dynamics = build_feature_dynamics_report(frame, predictors)
    diagnostic = build_num_timesteps_diagnostic(frame)
    decision = derive_decision(dynamics, diagnostic)
    assert decision["status"] == "L2_RISK_DETECTED"


def test_decision_does_not_flag_causal_synthetic_features() -> None:
    frame = _synthetic_frame(final_history=False)
    predictors = [
        "last_block_appeared_in",
        "lifetime_in_blocks",
        "num_timesteps_appeared_in",
        "total_txs",
    ]
    dynamics = build_feature_dynamics_report(frame, predictors)
    diagnostic = build_num_timesteps_diagnostic(frame)
    decision = derive_decision(dynamics, diagnostic)
    assert decision["status"] == "NO_STRONG_L2_SIGNAL_FROM_EMPIRICAL_AUDIT"
