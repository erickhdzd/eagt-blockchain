"""Tests for the canonical leakage validator."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from src.audit.exceptions import (
    FutureEvidenceLeakageError,
    FutureFeatureLeakageError,
    FutureGraphLeakageError,
    IdentityLeakageError,
)
from src.audit.leakage_validator import (
    EvidenceDocument,
    EvidenceMode,
    TemporalEdge,
    TemporalFeature,
    validate_evidence_time,
    validate_experiment,
    validate_feature_cutoff,
    validate_graph_cutoff,
    validate_identity_disclosure,
    validate_split_disjointness,
)


def _dt(day: int) -> datetime:
    return datetime(2026, 1, day, tzinfo=UTC)


def test_historical_graph_edge_is_accepted() -> None:
    edges = [TemporalEdge("A", "B", _dt(1))]
    validate_graph_cutoff(edges, cutoff=_dt(2))


def test_future_graph_edge_is_rejected() -> None:
    edges = [
        TemporalEdge("A", "B", _dt(1)),
        TemporalEdge("B", "C", _dt(4)),
    ]

    with pytest.raises(FutureGraphLeakageError):
        validate_graph_cutoff(edges, cutoff=_dt(2))


def test_historical_feature_is_accepted() -> None:
    features = [TemporalFeature("transaction_count", _dt(4))]
    validate_feature_cutoff(features, prediction_time=_dt(5))


def test_future_feature_is_rejected() -> None:
    features = [TemporalFeature("all_time_income", _dt(8))]

    with pytest.raises(FutureFeatureLeakageError):
        validate_feature_cutoff(features, prediction_time=_dt(5))


def test_historical_evidence_is_accepted() -> None:
    documents = [
        EvidenceDocument(
            document_id="doc-1",
            text="Historical laundering behavior report.",
            published_at=_dt(4),
        )
    ]
    validate_evidence_time(
        documents,
        prediction_time=_dt(5),
        mode=EvidenceMode.STRICT,
    )


def test_future_evidence_is_rejected() -> None:
    documents = [
        EvidenceDocument(
            document_id="doc-1",
            text="Future report.",
            published_at=_dt(10),
        )
    ]

    with pytest.raises(FutureEvidenceLeakageError):
        validate_evidence_time(
            documents,
            prediction_time=_dt(5),
            mode=EvidenceMode.STRICT,
        )


def test_future_evidence_is_allowed_only_in_oracle_mode() -> None:
    documents = [
        EvidenceDocument(
            document_id="doc-1",
            text="Future report.",
            published_at=_dt(10),
        )
    ]
    validate_evidence_time(
        documents,
        prediction_time=_dt(5),
        mode=EvidenceMode.ORACLE,
    )


def test_identity_match_is_rejected_in_strict_mode() -> None:
    documents = [
        EvidenceDocument(
            document_id="doc-identity",
            text="The address 0xABC123 has been identified as a phishing wallet.",
            published_at=_dt(4),
        )
    ]

    with pytest.raises(IdentityLeakageError):
        validate_identity_disclosure(
            documents,
            target_identifiers=["0xABC123"],
            mode=EvidenceMode.STRICT,
        )


def test_identity_match_is_allowed_in_historical_identity_mode() -> None:
    documents = [
        EvidenceDocument(
            document_id="doc-identity",
            text="The address 0xABC123 has been identified as a phishing wallet.",
            published_at=_dt(4),
        )
    ]
    validate_identity_disclosure(
        documents,
        target_identifiers=["0xABC123"],
        mode=EvidenceMode.HISTORICAL_IDENTITY,
    )


def test_identity_matching_is_case_insensitive() -> None:
    documents = [
        EvidenceDocument(
            document_id="doc-case",
            text="The address 0xabc123 was reported.",
            published_at=_dt(4),
        )
    ]

    with pytest.raises(IdentityLeakageError):
        validate_identity_disclosure(
            documents,
            target_identifiers=["0xABC123"],
            mode=EvidenceMode.STRICT,
        )


def test_identifier_substring_does_not_trigger_false_positive() -> None:
    documents = [
        EvidenceDocument(
            document_id="doc-substring",
            text="The address prefix0xABC123suffix was observed.",
            published_at=_dt(4),
        )
    ]
    validate_identity_disclosure(
        documents,
        target_identifiers=["0xABC123"],
        mode=EvidenceMode.STRICT,
    )


def test_split_overlap_is_rejected() -> None:
    splits = {
        "train": ["A", "B"],
        "validation": ["C"],
        "test": ["B", "D"],
    }

    with pytest.raises(ValueError, match="split overlap"):
        validate_split_disjointness(splits)


def test_disjoint_splits_are_accepted() -> None:
    splits = {
        "train": ["A", "B"],
        "validation": ["C"],
        "test": ["D", "E"],
    }
    validate_split_disjointness(splits)


def test_full_experiment_validation_accepts_valid_context() -> None:
    validate_experiment(
        edges=[TemporalEdge("A", "B", _dt(2))],
        features=[TemporalFeature("degree", _dt(3))],
        documents=[
            EvidenceDocument(
                document_id="doc-1",
                text="A behavioral phishing report without target identity.",
                published_at=_dt(4),
            )
        ],
        graph_cutoff=_dt(3),
        prediction_time=_dt(5),
        target_identifiers=["0xABC123"],
        evidence_mode=EvidenceMode.STRICT,
    )
