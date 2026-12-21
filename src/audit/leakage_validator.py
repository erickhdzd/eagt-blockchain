"""Leakage validation for temporal graph-learning experiments."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from src.audit.exceptions import (
    FutureEvidenceLeakageError,
    FutureFeatureLeakageError,
    FutureGraphLeakageError,
    IdentityLeakageError,
)


class EvidenceMode(StrEnum):
    """Supported evidence-validity regimes."""

    STRICT = "strict"
    HISTORICAL_IDENTITY = "historical_identity"
    ORACLE = "oracle"


@dataclass(frozen=True, slots=True)
class TemporalEdge:
    """Minimal temporal edge representation used by the leakage validator."""

    source: str
    target: str
    timestamp: datetime


@dataclass(frozen=True, slots=True)
class TemporalFeature:
    """A feature whose aggregation interval is explicitly known."""

    name: str
    available_until: datetime


@dataclass(frozen=True, slots=True)
class EvidenceDocument:
    """Minimal evidence record needed for leakage validation."""

    document_id: str
    text: str
    published_at: datetime


def validate_graph_cutoff(
    edges: Iterable[TemporalEdge],
    *,
    cutoff: datetime,
) -> None:
    """Reject graph edges whose timestamp is later than the allowed cutoff."""
    for edge in edges:
        if edge.timestamp > cutoff:
            raise FutureGraphLeakageError(
                "Future graph leakage detected: "
                f"edge ({edge.source!r}, {edge.target!r}) has timestamp "
                f"{edge.timestamp.isoformat()} after cutoff {cutoff.isoformat()}."
            )


def validate_feature_cutoff(
    features: Iterable[TemporalFeature],
    *,
    prediction_time: datetime,
) -> None:
    """Reject features that aggregate information unavailable at prediction time."""
    for feature in features:
        if feature.available_until > prediction_time:
            raise FutureFeatureLeakageError(
                "Future feature leakage detected: "
                f"feature {feature.name!r} is available until "
                f"{feature.available_until.isoformat()}, after prediction time "
                f"{prediction_time.isoformat()}."
            )


def validate_evidence_time(
    documents: Iterable[EvidenceDocument],
    *,
    prediction_time: datetime,
    mode: EvidenceMode,
) -> None:
    """Reject future evidence except in the explicit oracle diagnostic mode."""
    if mode is EvidenceMode.ORACLE:
        return

    for document in documents:
        if document.published_at > prediction_time:
            raise FutureEvidenceLeakageError(
                "Future evidence leakage detected: "
                f"document {document.document_id!r} was published at "
                f"{document.published_at.isoformat()}, after prediction time "
                f"{prediction_time.isoformat()}."
            )


def validate_identity_disclosure(
    documents: Iterable[EvidenceDocument],
    *,
    target_identifiers: Iterable[str],
    mode: EvidenceMode,
) -> None:
    """Reject direct target-identity disclosure in strict evidence mode."""
    if mode is not EvidenceMode.STRICT:
        return

    normalized_identifiers = tuple(
        identifier.strip() for identifier in target_identifiers if identifier.strip()
    )
    if not normalized_identifiers:
        return

    for document in documents:
        for identifier in normalized_identifiers:
            if _contains_identifier(document.text, identifier):
                raise IdentityLeakageError(
                    "Direct identity leakage detected in strict evidence mode: "
                    f"document {document.document_id!r} contains target identifier "
                    f"{identifier!r}."
                )


def validate_experiment(
    *,
    edges: Iterable[TemporalEdge],
    features: Iterable[TemporalFeature],
    documents: Iterable[EvidenceDocument],
    graph_cutoff: datetime,
    prediction_time: datetime,
    target_identifiers: Iterable[str],
    evidence_mode: EvidenceMode,
) -> None:
    """Run all currently implemented leakage checks for one prediction context."""
    edge_records = tuple(edges)
    feature_records = tuple(features)
    evidence_records = tuple(documents)
    identifiers = tuple(target_identifiers)

    validate_graph_cutoff(edge_records, cutoff=graph_cutoff)
    validate_feature_cutoff(feature_records, prediction_time=prediction_time)
    validate_evidence_time(
        evidence_records,
        prediction_time=prediction_time,
        mode=evidence_mode,
    )
    validate_identity_disclosure(
        evidence_records,
        target_identifiers=identifiers,
        mode=evidence_mode,
    )


def validate_split_disjointness(
    splits: Mapping[str, Iterable[str]],
) -> None:
    """Reject overlapping entity identifiers across named dataset splits."""
    materialized = {split_name: set(entity_ids) for split_name, entity_ids in splits.items()}
    split_names = tuple(materialized)

    for left_index, left_name in enumerate(split_names):
        left_ids = materialized[left_name]
        for right_name in split_names[left_index + 1 :]:
            overlap = left_ids.intersection(materialized[right_name])
            if overlap:
                examples = ", ".join(sorted(overlap)[:5])
                raise ValueError(
                    "Dataset split overlap detected between "
                    f"{left_name!r} and {right_name!r}. "
                    f"Example overlapping identifiers: {examples}"
                )


def _contains_identifier(text: str, identifier: str) -> bool:
    """Return whether text contains an identifier as a standalone literal token."""
    escaped = re.escape(identifier)
    pattern = rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None
