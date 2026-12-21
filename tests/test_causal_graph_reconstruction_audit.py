"""Tests for causal graph reconstruction audit."""

from __future__ import annotations

from src.audit.causal_graph_reconstruction_audit import derive_decision


def _file(columns: list[str]) -> dict[str, object]:
    return {
        "exists": True,
        "columns": columns,
    }


def test_requires_transaction_time_mapping_when_unavailable() -> None:
    decision = derive_decision(
        _file(["address1", "address2"]),
        _file(["address", "txId"]),
        _file(["txId", "address"]),
        {
            "causal_bipartite_reconstruction_possible": False,
        },
    )
    assert decision["status"] == "TRANSACTION_TIME_MAPPING_REQUIRED"
    assert decision["static_addraddr_allowed_in_strict_protocol"] is False


def test_accepts_timestamped_bipartite_reconstruction() -> None:
    decision = derive_decision(
        _file(["address1", "address2"]),
        _file(["address", "txId"]),
        _file(["txId", "address"]),
        {
            "causal_bipartite_reconstruction_possible": True,
        },
    )
    assert decision["status"] == "CAUSAL_BIPARTITE_GRAPH_RECOVERABLE"
    assert decision["timestamped_bipartite_edges_recoverable"] is True
    assert decision["static_addraddr_allowed_in_strict_protocol"] is False


def test_missing_actor_file_fails_decision() -> None:
    decision = derive_decision(
        {"exists": False, "columns": []},
        _file(["address", "txId"]),
        _file(["txId", "address"]),
        {
            "causal_bipartite_reconstruction_possible": True,
        },
    )
    assert decision["status"] == "MISSING_ACTOR_EDGE_FILES"
