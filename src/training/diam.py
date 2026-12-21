"""Train exact per-observation causal GraphSAGE baselines on audited DIAM datasets."""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import time
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from enum import StrEnum
from importlib import import_module
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.models.graphsage import GraphSAGEBinaryClassifier
from src.training.classical_common import MetricRow, evaluate_scores, select_threshold
from src.training.neural_common import resolve_torch_device
from src.utils.paths import PROJECT_ROOT
from src.utils.reproducibility import file_sha256, set_global_seed

f1_score: Any = import_module("sklearn.metrics").f1_score


class DiamError(RuntimeError):
    """Raised when the frozen DIAM causal protocol is violated."""


class DatasetName(StrEnum):
    """Supported audited DIAM datasets."""

    ETHEREUM_S = "ethereum-s"
    ETHEREUM_P = "ethereum-p"
    BITCOIN_M = "bitcoin-m"
    BITCOIN_TEMPORAL_GRAPH = "bitcoin-temporal-graph"


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    """Immutable audited contract for one DIAM dataset."""

    name: DatasetName
    display_name: str
    path: Path
    sha256: str
    expected_keys: frozenset[str]
    nodes: int
    edges: int
    label_counts: dict[int, int]
    split_counts: dict[str, int]
    timestamp_semantics: str
    expected_time_range: tuple[float, float]
    expected_cutoffs: tuple[float, float, float] | None
    calendar_interpretation: str
    edge_attr_columns: int = 2
    timestamp_column: int = -1
    storage_format: str = "torch"


DATASETS: Final = {
    DatasetName.ETHEREUM_S: DatasetSpec(
        name=DatasetName.ETHEREUM_S,
        display_name="Ethereum-S",
        path=Path("data/external/diam/original/EthereumS/data.pt"),
        sha256="6ec264676a150a5733630a9ca72f654ae7b2dc3537f9ee436537a24f2b5ce4a3",
        expected_keys=frozenset({"X", "y", "edge_attr", "edge_index"}),
        nodes=1_329_729,
        edges=6_794_521,
        label_counts={-1: 1_326_369, 0: 1_700, 1: 1_660},
        split_counts={
            "train": 2_016,
            "validation": 336,
            "test_near": 504,
            "test_far": 504,
        },
        timestamp_semantics="normalized_ordinal_only",
        expected_time_range=(0.0, 1.0),
        expected_cutoffs=None,
        calendar_interpretation="forbidden",
    ),
    DatasetName.ETHEREUM_P: DatasetSpec(
        name=DatasetName.ETHEREUM_P,
        display_name="Ethereum-P",
        path=Path("data/external/diam/original/EthereumP/data.pt"),
        sha256="effd042ddcd8673f7ca8b12b83c70c6d47037cb97dc03e3378c10ae1e2d4ac37",
        expected_keys=frozenset({"y", "edge_attr", "edge_index"}),
        nodes=2_973_489,
        edges=16_524_792,
        label_counts={-1: 2_968_906, 0: 3_419, 1: 1_164},
        split_counts={
            "train": 2_750,
            "validation": 458,
            "test_near": 687,
            "test_far": 688,
        },
        timestamp_semantics="unix_seconds",
        expected_time_range=(1_438_923_669.0, 1_547_889_862.0),
        expected_cutoffs=(
            1_536_442_350.2,
            1_542_131_988.4,
            1_546_892_334.0,
        ),
        calendar_interpretation="permitted_for_graph_temporal_ordering",
    ),
    DatasetName.BITCOIN_M: DatasetSpec(
        name=DatasetName.BITCOIN_M,
        display_name="Bitcoin-M",
        path=Path("data/external/diam/original/BitcoinM/BitcoinM_graph_dict.npz"),
        sha256="c8400675d350e149e3504896f5b19b54e050569042ada45ba4b925a0a595caf4",
        expected_keys=frozenset({"X", "y", "edge_attr", "edge_index"}),
        nodes=2_527_649,
        edges=19_187_400,
        label_counts={-1: 2_267_693, 0: 213_026, 1: 46_930},
        split_counts={
            "train": 156_092,
            "validation": 26_044,
            "test_near": 38_963,
            "test_far": 38_857,
        },
        timestamp_semantics="unix_seconds",
        expected_time_range=(1_433_088_535.0, 1_434_208_080.0),
        expected_cutoffs=(
            1_433_898_052.0,
            1_433_928_869.0,
            1_434_095_557.0,
        ),
        calendar_interpretation="permitted_for_graph_temporal_ordering",
        edge_attr_columns=5,
        timestamp_column=4,
        storage_format="numpy_npz",
    ),
}

QUANTILES: Final = (0.60, 0.70, 0.85)
SEEDS: Final = (42, 123, 2026, 2027, 2028)
FEATURE_NAMES: Final = (
    "log1p_out_degree",
    "log1p_in_degree",
    "log1p_incident_degree",
)
NUM_HOPS: Final = 2
MESSAGE_EDGE_BUDGET: Final = 1_000_000
EDGE_CHUNK_SIZE: Final = 50_000
MAX_EPOCHS: Final = 100
BTG_SIGNIFICANT_DELTA: Final = 0.005
BTG_SIGNIFICANT_PATIENCE: Final = 10
PATIENCE: Final = 12
MIN_DELTA: Final = 0.0001
LEARNING_RATE: Final = 0.001
WEIGHT_DECAY: Final = 0.0001
GRADIENT_CLIP_NORM: Final = 5.0


BTG_EDGE_PATH: Final = Path("data/external/bitcoin_temporal_graph/btg_edges_abr.bin")
BTG_INDEX_ROOT: Final = Path("data/external/bitcoin_temporal_graph/incidence_index")
BTG_OFFSETS_PATH: Final = BTG_INDEX_ROOT / "offsets.u64"
BTG_EDGE_IDS_PATH: Final = BTG_INDEX_ROOT / "edge_ids.u32"
BTG_INCIDENCE_REVEAL_PATH: Final = BTG_INDEX_ROOT / "incidence_reveal.u32"
BTG_DERIVED_BUILD_CHUNK: Final = 5_000_000
BTG_MANIFEST_PATH: Final = BTG_INDEX_ROOT / "manifest.json"
BTG_EDGE_SHA256: Final = "d5731d1dea34260004c7b4e391978727571d9080057a2b7f5ab06bf08d334854"
BTG_OFFSETS_SHA256: Final = "8f664b7eb5ec7b97fa70e1039b8fa5d71cf9557f80cb62f0ffa78e02bc917a89"
BTG_EDGE_IDS_SHA256: Final = "f1efd20ad687294b0dc26a78808459ec919d1fed26786e63c09c575caa844523"
BTG_MANIFEST_SHA256: Final = "038e07025807188c1c7ec0cab2ecda54a01611d734112124fd7f20a2081df025"
BTG_EDGE_COUNT: Final = 785_954_737
BTG_INCIDENCE_COUNT: Final = 1_571_909_474
BTG_MAX_ALIAS: Final = 1_293_517_897
BTG_PRIMARY_CLASSES: Final = (
    "BET",
    "EXCHANGE",
    "GAMBLING",
    "INDIVIDUAL",
    "MINING",
    "PONZI",
    "RANSOMWARE",
)
BTG_PRIMARY_SPLIT_COUNTS: Final = {
    "train": 20_386,
    "validation": 3_391,
    "test_near": 5_033,
    "test_far": 4_888,
}
BTG_EDGE_DTYPE: Final = np.dtype([("a", "<u4"), ("b", "<u4"), ("reveal", "<u4")])

BTG_CLASS_TO_INDEX: Final = {label: position for position, label in enumerate(BTG_PRIMARY_CLASSES)}
BTG_CHECKPOINT_ROOT: Final = Path("results/checkpoints/btg_exact_causal_graphsage")
BTG_METRICS_PATH: Final = Path("results/metrics/btg_exact_causal_graphsage.csv")
BTG_PROGRESS_INTERVAL: Final = 25
BTG_CHECKPOINT_BATCH_INTERVAL: Final = 100
BTG_SORTED_EDGE_IDS_PATH: Final = BTG_INDEX_ROOT / "edge_ids_by_reveal.u32"
BTG_SORTED_REVEAL_PATH: Final = BTG_INDEX_ROOT / "reveal_by_alias.u32"
BTG_SORTED_OUT_PREFIX_PATH: Final = BTG_INDEX_ROOT / "out_prefix_by_reveal.u32"
BTG_SORTED_NEIGHBOR_PATH: Final = BTG_INDEX_ROOT / "neighbor_by_reveal.u32"
BTG_SORTED_ALIAS_CHUNK: Final = 5_000_000
BTG_PREDICTIONS_PATH: Final = Path("results/predictions/btg_exact_causal_graphsage.csv")
BTG_CLASS_METRICS_PATH: Final = Path("results/metrics/btg_exact_causal_graphsage_by_class.csv")
BTG_GRAPH_CACHE_MAX_BYTES: Final = 256 * 1024**3
BTG_EVAL_GPU_MESSAGE_LIMIT: Final = 100_000
BTG_INCIDENCE_BUILD_CHUNK: Final = 250_000


@dataclass(frozen=True, slots=True)
class BtgObservation:
    """One frozen Bitcoin Temporal Graph primary-task observation."""

    alias: int
    observation_time: int
    label: str
    split: str


@dataclass(frozen=True, slots=True)
class BtgIndex:
    """Memory-mapped exact incidence index for Bitcoin Temporal Graph."""

    edges: np.ndarray
    offsets: np.ndarray
    edge_ids: np.ndarray
    incidence_reveal: np.ndarray
    sorted_edge_ids: np.ndarray
    sorted_reveal: np.ndarray
    sorted_out_prefix: np.ndarray
    sorted_neighbor: np.ndarray
    observations: tuple[BtgObservation, ...]


@dataclass(frozen=True, slots=True)
class BtgTargetedGraph:
    """Exact two-layer BTG computation graph restricted to required targets."""

    features: torch.Tensor
    layer1_edge_index: torch.Tensor
    layer1_root_positions: torch.Tensor
    layer2_edge_index: torch.Tensor
    layer2_root_position: int
    target: torch.Tensor

    @property
    def message_edge_count(self) -> int:
        """Return the exact number of directed messages actually evaluated."""
        return int(self.layer1_edge_index.shape[1] + self.layer2_edge_index.shape[1])


@dataclass(frozen=True, slots=True)
class BtgTargetedBatch:
    """Disconnected batch for exact target-restricted two-layer GraphSAGE."""

    features: torch.Tensor
    layer1_edge_index: torch.Tensor
    layer1_root_positions: torch.Tensor
    layer2_edge_index: torch.Tensor
    layer2_root_positions: torch.Tensor
    targets: torch.Tensor
    graph_count: int
    message_edge_count: int

    def to(self, device: torch.device) -> BtgTargetedBatch:
        """Move all batch tensors to one device."""
        return BtgTargetedBatch(
            features=self.features.to(device),
            layer1_edge_index=self.layer1_edge_index.to(device),
            layer1_root_positions=self.layer1_root_positions.to(device),
            layer2_edge_index=self.layer2_edge_index.to(device),
            layer2_root_positions=self.layer2_root_positions.to(device),
            targets=self.targets.to(device),
            graph_count=self.graph_count,
            message_edge_count=self.message_edge_count,
        )


def _btg_ensure_incidence_reveal_index(
    edges: np.memmap,
    edge_ids: np.memmap,
) -> np.memmap:
    """Build or load exact reveal heights aligned with the frozen incidence index."""
    path = PROJECT_ROOT / BTG_INCIDENCE_REVEAL_PATH
    expected_bytes = BTG_INCIDENCE_COUNT * np.dtype("<u4").itemsize
    if path.is_file() and path.stat().st_size == expected_bytes:
        return np.memmap(path, dtype="<u4", mode="r", shape=(BTG_INCIDENCE_COUNT,))
    if path.exists():
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    if temporary.exists():
        temporary.unlink()
    reveal_index = np.memmap(temporary, dtype="<u4", mode="w+", shape=(BTG_INCIDENCE_COUNT,))
    started = time.perf_counter()
    for start in range(0, BTG_INCIDENCE_COUNT, BTG_DERIVED_BUILD_CHUNK):
        stop = min(start + BTG_DERIVED_BUILD_CHUNK, BTG_INCIDENCE_COUNT)
        ids = np.asarray(edge_ids[start:stop], dtype=np.uint32)
        reveal_index[start:stop] = edges[ids]["reveal"]
        reveal_index.flush()
        elapsed = time.perf_counter() - started
        rate = stop / max(elapsed, 1e-9)
        eta = (BTG_INCIDENCE_COUNT - stop) / max(rate, 1e-9)
        print(
            f"BTG temporal incidence index: {stop:,}/{BTG_INCIDENCE_COUNT:,}; "
            f"incidences/s={rate:,.0f}; eta={eta / 60.0:.1f}min",
            flush=True,
        )
    del reveal_index
    temporary.replace(path)
    if path.stat().st_size != expected_bytes:
        raise DiamError("BTG temporal incidence index byte size changed.")
    print("BTG temporal incidence index: completed.", flush=True)
    return np.memmap(path, dtype="<u4", mode="r", shape=(BTG_INCIDENCE_COUNT,))


def _btg_ensure_sorted_incidence_index(
    offsets: np.memmap,
    edge_ids: np.memmap,
    incidence_reveal: np.memmap,
) -> tuple[np.memmap, np.memmap]:
    """Build exact per-alias incidence arrays sorted by reveal height once."""
    ids_path = PROJECT_ROOT / BTG_SORTED_EDGE_IDS_PATH
    reveal_path = PROJECT_ROOT / BTG_SORTED_REVEAL_PATH
    expected_bytes = BTG_INCIDENCE_COUNT * np.dtype("<u4").itemsize
    if (
        ids_path.is_file()
        and reveal_path.is_file()
        and ids_path.stat().st_size == expected_bytes
        and reveal_path.stat().st_size == expected_bytes
    ):
        return (
            np.memmap(ids_path, dtype="<u4", mode="r", shape=(BTG_INCIDENCE_COUNT,)),
            np.memmap(reveal_path, dtype="<u4", mode="r", shape=(BTG_INCIDENCE_COUNT,)),
        )

    for path in (ids_path, reveal_path):
        if path.exists():
            path.unlink()
        path.parent.mkdir(parents=True, exist_ok=True)
    ids_tmp = ids_path.with_suffix(".tmp")
    reveal_tmp = reveal_path.with_suffix(".tmp")
    for path in (ids_tmp, reveal_tmp):
        if path.exists():
            path.unlink()

    sorted_ids = np.memmap(ids_tmp, dtype="<u4", mode="w+", shape=(BTG_INCIDENCE_COUNT,))
    sorted_reveal = np.memmap(reveal_tmp, dtype="<u4", mode="w+", shape=(BTG_INCIDENCE_COUNT,))
    copy_chunk = BTG_DERIVED_BUILD_CHUNK
    for incidence_start in range(0, BTG_INCIDENCE_COUNT, copy_chunk):
        incidence_stop = min(incidence_start + copy_chunk, BTG_INCIDENCE_COUNT)
        sorted_ids[incidence_start:incidence_stop] = edge_ids[incidence_start:incidence_stop]
        sorted_reveal[incidence_start:incidence_stop] = incidence_reveal[
            incidence_start:incidence_stop
        ]
    sorted_ids.flush()
    sorted_reveal.flush()

    alias_count = BTG_MAX_ALIAS + 1
    started = time.perf_counter()
    sorted_segments = 0
    for alias_start in range(0, alias_count, BTG_SORTED_ALIAS_CHUNK):
        alias_stop = min(alias_start + BTG_SORTED_ALIAS_CHUNK, alias_count)
        local_offsets = np.asarray(offsets[alias_start : alias_stop + 1], dtype=np.uint64)
        degrees = np.diff(local_offsets)
        multi_local = np.flatnonzero(degrees > 1)
        for local_alias in multi_local:
            incidence_start = int(local_offsets[local_alias])
            incidence_stop = int(local_offsets[local_alias + 1])
            reveals = np.asarray(sorted_reveal[incidence_start:incidence_stop], dtype=np.uint32)
            order = np.argsort(reveals, kind="stable")
            if reveals.size > 1 and not bool(np.all(reveals[:-1] <= reveals[1:])):
                ids = np.asarray(sorted_ids[incidence_start:incidence_stop], dtype=np.uint32).copy()
                sorted_reveal[incidence_start:incidence_stop] = reveals[order]
                sorted_ids[incidence_start:incidence_stop] = ids[order]
            sorted_segments += 1
        sorted_ids.flush()
        sorted_reveal.flush()
        elapsed = time.perf_counter() - started
        processed_aliases = alias_stop
        rate = processed_aliases / max(elapsed, 1e-9)
        eta = (alias_count - processed_aliases) / max(rate, 1e-9)
        print(
            f"BTG sorted temporal index: {processed_aliases:,}/{alias_count:,} aliases; "
            f"multi_degree_segments={sorted_segments:,}; eta={eta / 60.0:.1f}min",
            flush=True,
        )

    del sorted_ids
    del sorted_reveal
    ids_tmp.replace(ids_path)
    reveal_tmp.replace(reveal_path)
    if ids_path.stat().st_size != expected_bytes or reveal_path.stat().st_size != expected_bytes:
        raise DiamError("BTG sorted temporal index byte size changed.")
    print("BTG sorted temporal index: completed.", flush=True)
    return (
        np.memmap(ids_path, dtype="<u4", mode="r", shape=(BTG_INCIDENCE_COUNT,)),
        np.memmap(reveal_path, dtype="<u4", mode="r", shape=(BTG_INCIDENCE_COUNT,)),
    )


def _btg_ensure_sorted_out_prefix(
    edges: np.memmap,
    offsets: np.memmap,
    sorted_edge_ids: np.memmap,
) -> np.memmap:
    """Build exact per-alias cumulative outgoing counts in reveal order once."""
    path = PROJECT_ROOT / BTG_SORTED_OUT_PREFIX_PATH
    expected_bytes = BTG_INCIDENCE_COUNT * np.dtype("<u4").itemsize
    if path.is_file() and path.stat().st_size == expected_bytes:
        return np.memmap(path, dtype="<u4", mode="r", shape=(BTG_INCIDENCE_COUNT,))
    if path.exists():
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    if temporary.exists():
        temporary.unlink()

    prefix = np.memmap(temporary, dtype="<u4", mode="w+", shape=(BTG_INCIDENCE_COUNT,))
    alias_count = BTG_MAX_ALIAS + 1
    started = time.perf_counter()
    for alias_start in range(0, alias_count, BTG_SORTED_ALIAS_CHUNK):
        alias_stop = min(alias_start + BTG_SORTED_ALIAS_CHUNK, alias_count)
        local_offsets = np.asarray(offsets[alias_start : alias_stop + 1], dtype=np.uint64)
        incidence_start = int(local_offsets[0])
        incidence_stop = int(local_offsets[-1])
        if incidence_stop > incidence_start:
            degrees = np.diff(local_offsets).astype(np.int64, copy=False)
            aliases = np.repeat(
                np.arange(alias_start, alias_stop, dtype=np.uint32),
                degrees,
            )
            ids = np.asarray(sorted_edge_ids[incidence_start:incidence_stop], dtype=np.uint32)
            selected = edges[ids]
            outgoing = np.asarray(selected["a"] == aliases, dtype=np.uint8)

            self_loop = np.logical_and(selected["a"] == aliases, selected["b"] == aliases)
            self_positions = np.flatnonzero(self_loop)
            if self_positions.size:
                self_keys = (aliases[self_positions].astype(np.uint64) << np.uint64(32)) | ids[
                    self_positions
                ].astype(np.uint64)
                _, first_local = np.unique(self_keys, return_index=True)
                outgoing[self_positions] = 0
                outgoing[self_positions[first_local]] = 1

            cumulative = np.cumsum(outgoing, dtype=np.uint64)
            relative_starts = (local_offsets[:-1] - local_offsets[0]).astype(np.int64, copy=False)
            base = np.zeros(degrees.size, dtype=np.uint64)
            has_previous = relative_starts > 0
            base[has_previous] = cumulative[relative_starts[has_previous] - 1]
            local_prefix = cumulative - np.repeat(base, degrees)
            if local_prefix.size and int(local_prefix.max()) > np.iinfo(np.uint32).max:
                raise DiamError("BTG outgoing degree exceeds uint32 capacity.")
            prefix[incidence_start:incidence_stop] = local_prefix.astype(np.uint32, copy=False)

        prefix.flush()
        elapsed = time.perf_counter() - started
        rate = alias_stop / max(elapsed, 1e-9)
        eta = (alias_count - alias_stop) / max(rate, 1e-9)
        print(
            f"BTG outgoing-rank index: {alias_stop:,}/{alias_count:,} aliases; "
            f"eta={eta / 60.0:.1f}min",
            flush=True,
        )

    del prefix
    temporary.replace(path)
    if path.stat().st_size != expected_bytes:
        raise DiamError("BTG outgoing-rank index byte size changed.")
    print("BTG outgoing-rank index: completed.", flush=True)
    return np.memmap(path, dtype="<u4", mode="r", shape=(BTG_INCIDENCE_COUNT,))


def _btg_ensure_sorted_neighbor_index(
    edges: np.memmap,
    offsets: np.memmap,
    sorted_edge_ids: np.memmap,
) -> np.memmap:
    """Build or load exact neighbor aliases aligned with reveal-sorted incidences.

    This one-time derived artifact removes T3 random gathers from every graph
    reconstruction.  Each entry stores the opposite endpoint for the incidence
    owned by the alias whose offset segment contains that entry.
    """
    path = PROJECT_ROOT / BTG_SORTED_NEIGHBOR_PATH
    expected_bytes = BTG_INCIDENCE_COUNT * np.dtype("<u4").itemsize
    if path.is_file() and path.stat().st_size == expected_bytes:
        return np.memmap(path, dtype="<u4", mode="r", shape=(BTG_INCIDENCE_COUNT,))
    if path.exists():
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    if temporary.exists():
        temporary.unlink()

    neighbors = np.memmap(temporary, dtype="<u4", mode="w+", shape=(BTG_INCIDENCE_COUNT,))
    alias_count = BTG_MAX_ALIAS + 1
    started = time.perf_counter()
    for alias_start in range(0, alias_count, BTG_SORTED_ALIAS_CHUNK):
        alias_stop = min(alias_start + BTG_SORTED_ALIAS_CHUNK, alias_count)
        local_offsets = np.asarray(offsets[alias_start : alias_stop + 1], dtype=np.uint64)
        incidence_start = int(local_offsets[0])
        incidence_stop = int(local_offsets[-1])
        if incidence_stop > incidence_start:
            degrees = np.diff(local_offsets).astype(np.int64, copy=False)
            owners = np.repeat(
                np.arange(alias_start, alias_stop, dtype=np.uint32),
                degrees,
            )
            ids = np.asarray(sorted_edge_ids[incidence_start:incidence_stop], dtype=np.uint32)
            selected = edges[ids]
            a_matches = selected["a"] == owners
            b_matches = selected["b"] == owners
            if not bool(np.all(a_matches | b_matches)):
                raise DiamError("BTG sorted incidence index contains a non-incident edge.")
            neighbors[incidence_start:incidence_stop] = np.where(
                a_matches, selected["b"], selected["a"]
            ).astype(np.uint32, copy=False)
        neighbors.flush()
        elapsed = time.perf_counter() - started
        rate = alias_stop / max(elapsed, 1e-9)
        eta = (alias_count - alias_stop) / max(rate, 1e-9)
        print(
            f"BTG neighbor index: {alias_stop:,}/{alias_count:,} aliases; eta={eta / 60.0:.1f}min",
            flush=True,
        )

    del neighbors
    temporary.replace(path)
    if path.stat().st_size != expected_bytes:
        raise DiamError("BTG sorted neighbor index byte size changed.")
    print("BTG neighbor index: completed.", flush=True)
    return np.memmap(path, dtype="<u4", mode="r", shape=(BTG_INCIDENCE_COUNT,))


def _verify_derived_indices(entries: Iterable[tuple[Path, str]]) -> None:
    """Reject missing or altered frozen indices before any reconstruction."""
    for relative, digest in entries:
        path = PROJECT_ROOT / relative
        if not path.is_file() or file_sha256(path) != digest:
            raise DiamError(f"BTG derived index missing or changed: {relative}")


def load_btg_index() -> BtgIndex:
    """Load and fail closed on every frozen BTG structural artifact."""
    paths_and_hashes = (
        (BTG_EDGE_PATH, BTG_EDGE_SHA256),
        (BTG_OFFSETS_PATH, BTG_OFFSETS_SHA256),
        (BTG_EDGE_IDS_PATH, BTG_EDGE_IDS_SHA256),
        (BTG_MANIFEST_PATH, BTG_MANIFEST_SHA256),
    )
    for relative_path, expected_sha256 in paths_and_hashes:
        path = PROJECT_ROOT / relative_path
        if not path.is_file():
            raise DiamError(f"BTG artifact is missing: {relative_path}")
        actual_sha256 = file_sha256(path)
        if actual_sha256 != expected_sha256:
            raise DiamError(
                f"BTG artifact SHA-256 changed: {relative_path}; "
                f"actual={actual_sha256}, expected={expected_sha256}"
            )

    edge_path = PROJECT_ROOT / BTG_EDGE_PATH
    offsets_path = PROJECT_ROOT / BTG_OFFSETS_PATH
    edge_ids_path = PROJECT_ROOT / BTG_EDGE_IDS_PATH
    manifest_path = PROJECT_ROOT / BTG_MANIFEST_PATH

    if edge_path.stat().st_size != BTG_EDGE_COUNT * BTG_EDGE_DTYPE.itemsize:
        raise DiamError("BTG causal edge artifact byte size changed.")
    expected_offsets = BTG_MAX_ALIAS + 2
    if offsets_path.stat().st_size != expected_offsets * np.dtype("<u8").itemsize:
        raise DiamError("BTG incidence offset artifact byte size changed.")
    if edge_ids_path.stat().st_size != BTG_INCIDENCE_COUNT * np.dtype("<u4").itemsize:
        raise DiamError("BTG incidence edge-ID artifact byte size changed.")

    edges = np.memmap(edge_path, dtype=BTG_EDGE_DTYPE, mode="r", shape=(BTG_EDGE_COUNT,))
    offsets = np.memmap(offsets_path, dtype="<u8", mode="r", shape=(expected_offsets,))
    edge_ids = np.memmap(
        edge_ids_path,
        dtype="<u4",
        mode="r",
        shape=(BTG_INCIDENCE_COUNT,),
    )
    derived_hashes = (
        (
            BTG_INCIDENCE_REVEAL_PATH,
            "c915356b668db073a8303ff4a6e7b6f8d24fbbd2bc68df0c3156b64d4329ad39",
        ),
        (
            BTG_SORTED_EDGE_IDS_PATH,
            "d50c380dbb8472c879fda7bb6bc2d1f261744b10ba930cc64948e2764c9572aa",
        ),
        (
            BTG_SORTED_REVEAL_PATH,
            "b917c2262183106b184a06fa1c6c926a692445fba30c02de465409507f9821f7",
        ),
        (
            BTG_SORTED_NEIGHBOR_PATH,
            "9caa976d59d137fb3b6effcf41a47bc6f7bfa2a4650c74012b3eadcd6494c9d3",
        ),
        (
            BTG_SORTED_OUT_PREFIX_PATH,
            "56e68426a19ba5012a3e8cbf7bceb11f6a5ffcdada995883d47b7838f1ddbd93",
        ),
    )
    _verify_derived_indices(derived_hashes)
    incidence_reveal = _btg_ensure_incidence_reveal_index(edges, edge_ids)
    sorted_edge_ids, sorted_reveal = _btg_ensure_sorted_incidence_index(
        offsets, edge_ids, incidence_reveal
    )
    sorted_out_prefix = _btg_ensure_sorted_out_prefix(edges, offsets, sorted_edge_ids)
    sorted_neighbor = _btg_ensure_sorted_neighbor_index(edges, offsets, sorted_edge_ids)
    if int(offsets[0]) != 0 or int(offsets[-1]) != BTG_INCIDENCE_COUNT:
        raise DiamError("BTG incidence offset boundary changed.")
    offset_validation_chunk = 10_000_000
    previous = int(offsets[0])
    for start in range(1, expected_offsets, offset_validation_chunk):
        stop = min(start + offset_validation_chunk, expected_offsets)
        block = np.asarray(offsets[start:stop], dtype=np.uint64)
        if block.size == 0:
            continue
        if int(block[0]) < previous or bool(np.any(block[1:] < block[:-1])):
            raise DiamError("BTG incidence offsets are not monotonic.")
        previous = int(block[-1])

    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    section = manifest.get("labeled_observations")
    if not isinstance(section, dict):
        raise DiamError("BTG labeled-observation manifest section is missing.")
    records = section.get("records")
    if not isinstance(records, list) or len(records) != 34_088:
        raise DiamError("BTG temporal labeled-observation count changed.")

    observations: list[BtgObservation] = []
    for record in records:
        if not bool(record["primary_7_class"]):
            continue
        label = str(record["label"])
        split = str(record["split"])
        if label not in BTG_PRIMARY_CLASSES or split not in BTG_PRIMARY_SPLIT_COUNTS:
            raise DiamError("BTG primary-task observation contract changed.")
        observations.append(
            BtgObservation(
                alias=int(record["alias"]),
                observation_time=int(record["observation_time"]),
                label=label,
                split=split,
            )
        )

    actual_split_counts = {
        split: sum(observation.split == split for observation in observations)
        for split in BTG_PRIMARY_SPLIT_COUNTS
    }
    if actual_split_counts != BTG_PRIMARY_SPLIT_COUNTS:
        raise DiamError(
            "BTG seven-class split counts changed: "
            f"actual={actual_split_counts}, expected={BTG_PRIMARY_SPLIT_COUNTS}"
        )
    if len(observations) != sum(BTG_PRIMARY_SPLIT_COUNTS.values()):
        raise DiamError("BTG seven-class observation total changed.")

    observations.sort(key=lambda item: (item.observation_time, item.alias))
    return BtgIndex(
        edges,
        offsets,
        edge_ids,
        incidence_reveal,
        sorted_edge_ids,
        sorted_reveal,
        sorted_out_prefix,
        sorted_neighbor,
        tuple(observations),
    )


def _btg_incident_edge_ids(nodes: np.ndarray, index: BtgIndex) -> np.ndarray:
    """Return unique original edge IDs incident to sorted unique BTG aliases."""
    if nodes.size == 0:
        return np.empty(0, dtype=np.uint32)
    if nodes.dtype != np.uint32:
        nodes = nodes.astype(np.uint32, copy=False)
    parts: list[np.ndarray] = []
    for alias_value in nodes:
        alias = int(alias_value)
        if alias < 0 or alias > BTG_MAX_ALIAS:
            raise DiamError(f"BTG alias is outside the frozen range: {alias}")
        start = int(index.offsets[alias])
        stop = int(index.offsets[alias + 1])
        if stop > start:
            parts.append(np.asarray(index.edge_ids[start:stop], dtype=np.uint32))
    if not parts:
        return np.empty(0, dtype=np.uint32)
    concatenated = np.concatenate(parts)
    return np.unique(concatenated)


def _btg_ordered_memmap_gather(
    array: np.ndarray,
    positions: np.ndarray,
) -> np.ndarray:
    """Read scattered memmap positions in physical order, restoring input order."""
    positions = np.asarray(positions, dtype=np.int64)
    if positions.ndim != 1:
        raise DiamError("BTG memmap gather requires one-dimensional positions.")
    if positions.size == 0:
        return np.empty(0, dtype=array.dtype)

    if positions.size <= 1 or bool(np.all(positions[1:] >= positions[:-1])):
        return np.asarray(array[positions]).copy()

    order = np.argsort(positions, kind="stable")
    ordered_positions = positions[order]
    ordered_values = np.asarray(array[ordered_positions]).copy()

    values = np.empty_like(ordered_values)
    values[order] = ordered_values
    return values


def btg_causal_prefix_bounds(
    nodes: np.ndarray,
    cutoff: int,
    index: BtgIndex,
) -> tuple[np.ndarray, np.ndarray]:
    """Return incidence starts and exact causal prefix lengths for BTG aliases."""
    if nodes.size == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    if nodes.dtype != np.uint32:
        nodes = nodes.astype(np.uint32, copy=False)
    if int(nodes[-1]) > BTG_MAX_ALIAS:
        raise DiamError(f"BTG alias is outside the frozen range: {int(nodes[-1])}")

    aliases = nodes.astype(np.int64, copy=False)
    starts = np.asarray(_btg_ordered_memmap_gather(index.offsets, aliases), dtype=np.int64)
    stops = np.asarray(_btg_ordered_memmap_gather(index.offsets, aliases + 1), dtype=np.int64)
    degrees = stops - starts
    counts = np.zeros(nodes.size, dtype=np.int64)

    nonempty = degrees > 0
    if not bool(np.any(nonempty)):
        return starts, counts

    positions = np.flatnonzero(nonempty)
    segment_starts = starts[positions]
    first_reveal = np.asarray(
        _btg_ordered_memmap_gather(index.sorted_reveal, segment_starts), dtype=np.uint32
    )
    potentially_eligible = first_reveal <= cutoff
    if not bool(np.any(potentially_eligible)):
        return starts, counts

    eligible_positions = positions[potentially_eligible]
    eligible_stops = stops[eligible_positions]
    last_reveal = np.asarray(
        _btg_ordered_memmap_gather(index.sorted_reveal, eligible_stops - 1), dtype=np.uint32
    )
    fully_eligible = last_reveal <= cutoff
    full_positions = eligible_positions[fully_eligible]
    counts[full_positions] = degrees[full_positions]

    mixed_positions = eligible_positions[~fully_eligible]
    if mixed_positions.size == 0:
        return starts, counts

    low = starts[mixed_positions].copy()
    high = stops[mixed_positions].copy()
    while True:
        active = low < high
        if not bool(np.any(active)):
            break
        active_positions = np.flatnonzero(active)
        middle = low[active_positions] + np.floor_divide(
            high[active_positions] - low[active_positions], 2
        )
        middle_reveal = np.asarray(
            _btg_ordered_memmap_gather(index.sorted_reveal, middle), dtype=np.uint32
        )
        move_right = middle_reveal <= cutoff
        right_positions = active_positions[move_right]
        left_positions = active_positions[~move_right]
        low[right_positions] = middle[move_right] + 1
        high[left_positions] = middle[~move_right]

    counts[mixed_positions] = low - starts[mixed_positions]
    return starts, counts


def _btg_exact_causal_degrees(
    nodes: np.ndarray,
    cutoff: int,
    index: BtgIndex,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact causal out/in degrees with vectorized segmented searches."""
    starts, counts = btg_causal_prefix_bounds(nodes, cutoff, index)
    out_degree = np.zeros(nodes.size, dtype=np.float32)
    if counts.size == 0:
        return out_degree, out_degree.copy()

    eligible = counts > 0
    if bool(np.any(eligible)):
        prefix_positions = starts[eligible] + counts[eligible] - 1
        outgoing = np.asarray(
            _btg_ordered_memmap_gather(index.sorted_out_prefix, prefix_positions), dtype=np.float32
        )
        out_degree[eligible] = outgoing

    in_degree = counts.astype(np.float32, copy=False) - out_degree
    return out_degree, in_degree


def _btg_eligible_incident_edge_ids(
    nodes: np.ndarray,
    cutoff: int,
    index: BtgIndex,
) -> np.ndarray:
    """Return unique exact causal edge IDs without per-alias Python searches."""
    starts, counts = btg_causal_prefix_bounds(nodes, cutoff, index)
    if counts.size == 0:
        return np.empty(0, dtype=np.uint32)
    nonzero = counts > 0
    if not bool(np.any(nonzero)):
        return np.empty(0, dtype=np.uint32)
    starts = starts[nonzero]
    counts = counts[nonzero]
    total = int(np.sum(counts, dtype=np.int64))
    cumulative = np.cumsum(counts, dtype=np.int64)
    group_bases = np.repeat(cumulative - counts, counts)
    incidence_bases = np.repeat(starts, counts)
    positions = incidence_bases + np.arange(total, dtype=np.int64) - group_bases
    edge_ids = np.asarray(index.sorted_edge_ids[positions], dtype=np.uint32)
    return np.unique(edge_ids)


def _btg_exact_causal_ego_summary(
    observation: BtgObservation,
    index: BtgIndex,
) -> tuple[int, int, int, int]:
    """Extract one exact two-hop causal BTG ego-graph and return size statistics."""
    reached = np.asarray([observation.alias], dtype=np.uint32)
    frontier = reached

    for _ in range(NUM_HOPS):
        eligible_ids = _btg_eligible_incident_edge_ids(
            frontier,
            observation.observation_time,
            index,
        )
        if eligible_ids.size == 0:
            break
        selected_edges = index.edges[eligible_ids]
        endpoints = np.concatenate((selected_edges["a"], selected_edges["b"]))
        next_nodes = np.unique(endpoints)
        next_frontier = np.setdiff1d(next_nodes, reached, assume_unique=True)
        if next_frontier.size == 0:
            break
        reached = np.union1d(reached, next_frontier).astype(np.uint32, copy=False)
        frontier = next_frontier.astype(np.uint32, copy=False)

    candidate_ids = _btg_eligible_incident_edge_ids(
        reached,
        observation.observation_time,
        index,
    )
    if candidate_ids.size == 0:
        return int(reached.size), 0, 0, 0

    selected_edges = index.edges[candidate_ids]
    source_positions = np.searchsorted(reached, selected_edges["a"])
    target_positions = np.searchsorted(reached, selected_edges["b"])
    source_inside = (source_positions < reached.size) & (
        reached[np.minimum(source_positions, reached.size - 1)] == selected_edges["a"]
    )
    target_inside = (target_positions < reached.size) & (
        reached[np.minimum(target_positions, reached.size - 1)] == selected_edges["b"]
    )
    induced_count = int(np.count_nonzero(source_inside & target_inside))

    # Full-causal-graph degree features are derived from every eligible edge
    # incident to an ego node, not merely from the induced ego-graph.
    source_local = source_positions[source_inside]
    target_local = target_positions[target_inside]
    out_degree = np.bincount(source_local, minlength=reached.size)
    in_degree = np.bincount(target_local, minlength=reached.size)
    if out_degree.size != reached.size or in_degree.size != reached.size:
        raise DiamError("BTG causal degree alignment changed.")
    if not np.isfinite(np.log1p(out_degree)).all() or not np.isfinite(np.log1p(in_degree)).all():
        raise DiamError("BTG causal degree features became non-finite.")

    maximum_incident_degree = int(np.max(out_degree + in_degree, initial=0))
    return (
        int(reached.size),
        induced_count,
        induced_count * 2,
        maximum_incident_degree,
    )


def _btg_causal_incidence_messages(
    nodes: np.ndarray,
    cutoff: int,
    index: BtgIndex,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact neighbor aliases and local targets from causal incidences.

    Neighbor aliases are read directly from the reveal-sorted derived incidence
    artifact, so graph reconstruction performs no random gathers from T3.
    """
    starts, counts = btg_causal_prefix_bounds(nodes, cutoff, index)
    if counts.size == 0 or not bool(np.any(counts > 0)):
        empty = np.empty(0, dtype=np.uint32)
        return empty, np.empty(0, dtype=np.int64)

    nonzero = counts > 0
    active_starts = starts[nonzero]
    active_counts = counts[nonzero]
    active_targets = np.flatnonzero(nonzero).astype(np.int64, copy=False)
    total = int(np.sum(active_counts, dtype=np.int64))
    # Estimate expansion memory including temporary graph-building arrays.
    _btg_reserve_graph_memory(total * 48)
    # Allocate only the final outputs. The former vectorized construction
    # materialized four additional int64 arrays of length ``total``.
    neighbors = np.empty(total, dtype=np.uint32)
    target_positions = np.empty(total, dtype=np.int64)
    cursor = 0
    for start, count, target in zip(active_starts, active_counts, active_targets, strict=True):
        segment_start = int(start)
        segment_count = int(count)
        target_value = int(target)
        for offset in range(0, segment_count, BTG_INCIDENCE_BUILD_CHUNK):
            length = min(BTG_INCIDENCE_BUILD_CHUNK, segment_count - offset)
            stop = cursor + length
            neighbors[cursor:stop] = index.sorted_neighbor[
                segment_start + offset : segment_start + offset + length
            ]
            target_positions[cursor:stop] = target_value
            cursor = stop
    if cursor != total:
        raise DiamError("BTG incidence construction changed the message count.")
    return neighbors, target_positions


def btg_exact_causal_graph(
    observation: BtgObservation,
    index: BtgIndex,
) -> BtgTargetedGraph:
    """Build the exact minimal two-layer computation required for one BTG target."""
    center = np.asarray([observation.alias], dtype=np.uint32)
    first_neighbors, layer2_source_targets = _btg_causal_incidence_messages(
        center, observation.observation_time, index
    )
    first_nodes = (
        np.unique(np.concatenate((center, first_neighbors))).astype(np.uint32, copy=False)
        if first_neighbors.size
        else center
    )

    second_neighbors, layer1_target_positions = _btg_causal_incidence_messages(
        first_nodes, observation.observation_time, index
    )
    reached = (
        np.unique(np.concatenate((first_nodes, second_neighbors))).astype(np.uint32, copy=False)
        if second_neighbors.size
        else first_nodes
    )

    out_degree, in_degree = _btg_exact_causal_degrees(reached, observation.observation_time, index)
    features = np.stack(
        (
            np.log1p(out_degree),
            np.log1p(in_degree),
            np.log1p(out_degree + in_degree),
        ),
        axis=1,
    ).astype(np.float32, copy=False)
    if not np.isfinite(features).all():
        raise DiamError("BTG exact causal features contain non-finite values.")

    first_positions = np.searchsorted(reached, first_nodes).astype(np.int64, copy=False)
    if second_neighbors.size:
        layer1_sources = np.searchsorted(reached, second_neighbors).astype(np.int64, copy=False)
        layer1_edges = np.stack((layer1_sources, layer1_target_positions), axis=0)
    else:
        layer1_edges = np.empty((2, 0), dtype=np.int64)

    center_in_first = int(np.searchsorted(first_nodes, observation.alias))
    if first_neighbors.size:
        layer2_sources = np.searchsorted(first_nodes, first_neighbors).astype(np.int64, copy=False)
        layer2_edges = np.stack((layer2_sources, layer2_source_targets), axis=0)
    else:
        layer2_edges = np.empty((2, 0), dtype=np.int64)

    return BtgTargetedGraph(
        features=torch.from_numpy(features),
        layer1_edge_index=torch.from_numpy(layer1_edges),
        layer1_root_positions=torch.from_numpy(first_positions),
        layer2_edge_index=torch.from_numpy(layer2_edges),
        layer2_root_position=center_in_first,
        target=torch.tensor([BTG_CLASS_TO_INDEX[observation.label]], dtype=torch.int64),
    )


def _btg_graph_cache_audit(index: BtgIndex) -> None:
    """Measure exact compact graph-cache storage and fail fast above the frozen cap."""
    total_compact_bytes = 0
    total_runtime_bytes = 0
    started = time.perf_counter()
    observations = index.observations
    for position, observation in enumerate(observations, start=1):
        graph = btg_exact_causal_graph(observation, index)
        feature_values = int(graph.features.numel())
        layer1_edges = int(graph.layer1_edge_index.shape[1])
        layer1_roots = int(graph.layer1_root_positions.numel())
        layer2_edges = int(graph.layer2_edge_index.shape[1])
        # A disk cache can losslessly store local graph indices as uint32: all
        # positions index arrays whose cardinalities are bounded by uint32 here.
        maximum_position = max(
            int(graph.features.shape[0]),
            int(graph.layer1_root_positions.shape[0]),
            graph.layer2_root_position + 1,
        )
        if maximum_position > np.iinfo(np.uint32).max:
            raise DiamError("BTG compact graph cache requires an index wider than uint32.")
        compact_bytes = (
            feature_values * np.dtype("<f4").itemsize
            + (2 * layer1_edges + layer1_roots + 2 * layer2_edges + 1) * np.dtype("<u4").itemsize
            + np.dtype("u1").itemsize
        )
        runtime_bytes = sum(
            int(tensor.numel()) * int(tensor.element_size())
            for tensor in (
                graph.features,
                graph.layer1_edge_index,
                graph.layer1_root_positions,
                graph.layer2_edge_index,
                graph.target,
            )
        )
        total_compact_bytes += compact_bytes
        total_runtime_bytes += runtime_bytes
        if position % BTG_PROGRESS_INTERVAL == 0 or position == len(observations):
            elapsed = time.perf_counter() - started
            rate = position / max(elapsed, 1e-9)
            print(
                f"BTG graph-cache audit: {position:,}/{len(observations):,}; "
                f"compact={total_compact_bytes / (1024**3):.2f}GiB; "
                f"runtime={total_runtime_bytes / (1024**3):.2f}GiB; "
                f"obs/s={rate:.3f}",
                flush=True,
            )
        if total_compact_bytes > BTG_GRAPH_CACHE_MAX_BYTES:
            print(
                "BTG graph-cache audit: ABORTED; exact compact cache already exceeds "
                f"{BTG_GRAPH_CACHE_MAX_BYTES / (1024**3):.0f}GiB at "
                f"{position:,}/{len(observations):,} observations. No cache files were written.",
                flush=True,
            )
            return
    print(
        "BTG graph-cache audit: PASSED; "
        f"exact compact total={total_compact_bytes / (1024**3):.2f}GiB; "
        f"runtime-equivalent={total_runtime_bytes / (1024**3):.2f}GiB.",
        flush=True,
    )


def _btg_short_benchmark() -> None:
    """Benchmark representative exact BTG graph builds without creating artifacts."""
    neighbor_path = PROJECT_ROOT / BTG_SORTED_NEIGHBOR_PATH
    expected_bytes = BTG_INCIDENCE_COUNT * np.dtype("<u4").itemsize
    if not neighbor_path.is_file() or neighbor_path.stat().st_size != expected_bytes:
        raise DiamError(
            "BTG short benchmark requires the existing exact neighbor index; "
            "it will not build a multi-GiB artifact implicitly."
        )

    _btg_verify_targeted_equivalence()
    index = load_btg_index()
    train = btg_split_observations(index)["train"]
    requested_positions = (2_300, 4_500, 5_500, 7_000)
    started = time.perf_counter()
    total_messages = 0
    for position in requested_positions:
        observation = train[position]
        graph_started = time.perf_counter()
        graph = btg_exact_causal_graph(observation, index)
        seconds = time.perf_counter() - graph_started
        total_messages += graph.message_edge_count
        print(
            f"BTG short benchmark: train_position={position:,}; "
            f"alias={observation.alias}; cutoff={observation.observation_time}; "
            f"reached_nodes={graph.features.shape[0]:,}; "
            f"messages={graph.message_edge_count:,}; build={seconds:.3f}s; "
            "mode=targeted_exact_neighbor_index",
            flush=True,
        )
    elapsed = time.perf_counter() - started
    print(
        f"BTG short benchmark: COMPLETED; cases={len(requested_positions)}; "
        f"messages={total_messages:,}; elapsed={elapsed:.3f}s.",
        flush=True,
    )


def _btg_require_available_memory() -> None:
    """Stop before the next exact graph when system RAM is critically low."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return
    values: dict[str, int] = {}
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition(":")
        if key in {"MemAvailable", "MemTotal"}:
            values[key] = int(value.strip().split()[0]) * 1024
    available = values.get("MemAvailable")
    if available is not None and available < 3 * 1024**3:
        raise DiamError(
            "BTG memory safety stop: available RAM is below 3 GiB; "
            "existing checkpoints were not modified by this guard."
        )


def _btg_reserve_graph_memory(required_bytes: int) -> None:
    """Fail before large graph allocations if RAM lacks sufficient headroom."""
    if required_bytes < 0:
        raise DiamError("BTG graph memory estimate is invalid.")

    path = Path("/proc/meminfo")
    if not path.is_file():
        return

    available_kib = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            available_kib = int(line.split()[1])
            break

    if available_kib is None:
        raise DiamError("BTG memory safety: MemAvailable is unavailable.")

    available = available_kib * 1024
    headroom = 3 * 1024**3

    if required_bytes > max(0, available - headroom):
        raise DiamError(
            "BTG memory safety stop: exact graph expansion requires "
            f"approximately {required_bytes / 1024**3:.2f} GiB, "
            f"but only {available / 1024**3:.2f} GiB is available "
            "before the 3 GiB safety reserve. No graph was truncated."
        )


def _btg_streamed_graphs(
    observations: tuple[BtgObservation, ...],
    index: BtgIndex,
    *,
    start_position: int = 0,
) -> Iterator[tuple[int, BtgObservation, BtgTargetedGraph, float]]:
    """Build exact target-restricted BTG graphs in temporal order."""
    for position in range(start_position, len(observations)):
        _btg_require_available_memory()
        observation = observations[position]
        started = time.perf_counter()
        graph = btg_exact_causal_graph(observation, index)
        yield position, observation, graph, time.perf_counter() - started


def _btg_merge_targeted_graphs(graphs: list[BtgTargetedGraph]) -> BtgTargetedBatch:
    """Merge exact target-restricted graphs without introducing cross-graph edges."""
    if not graphs:
        raise DiamError("Cannot merge an empty BTG targeted batch.")
    if len(graphs) == 1:
        graph = graphs[0]
        return BtgTargetedBatch(
            features=graph.features,
            layer1_edge_index=graph.layer1_edge_index,
            layer1_root_positions=graph.layer1_root_positions,
            layer2_edge_index=graph.layer2_edge_index,
            layer2_root_positions=torch.tensor([graph.layer2_root_position], dtype=torch.int64),
            targets=graph.target,
            graph_count=1,
            message_edge_count=graph.message_edge_count,
        )
    features: list[torch.Tensor] = []
    layer1_edges: list[torch.Tensor] = []
    layer1_roots: list[torch.Tensor] = []
    layer2_edges: list[torch.Tensor] = []
    layer2_roots: list[int] = []
    targets: list[torch.Tensor] = []
    source_offset = 0
    layer1_offset = 0
    message_edges = 0
    for graph in graphs:
        features.append(graph.features)
        adjusted_layer1 = graph.layer1_edge_index.clone()
        adjusted_layer1[0] += source_offset
        adjusted_layer1[1] += layer1_offset
        layer1_edges.append(adjusted_layer1)
        layer1_roots.append(graph.layer1_root_positions + source_offset)
        adjusted_layer2 = graph.layer2_edge_index.clone()
        adjusted_layer2[0] += layer1_offset
        adjusted_layer2[1] += len(layer2_roots)
        layer2_edges.append(adjusted_layer2)
        layer2_roots.append(layer1_offset + graph.layer2_root_position)
        targets.append(graph.target)
        source_offset += int(graph.features.shape[0])
        layer1_offset += int(graph.layer1_root_positions.shape[0])
        message_edges += graph.message_edge_count
    return BtgTargetedBatch(
        features=torch.cat(features, dim=0),
        layer1_edge_index=torch.cat(layer1_edges, dim=1),
        layer1_root_positions=torch.cat(layer1_roots, dim=0),
        layer2_edge_index=torch.cat(layer2_edges, dim=1),
        layer2_root_positions=torch.tensor(layer2_roots, dtype=torch.int64),
        targets=torch.cat(targets, dim=0),
        graph_count=len(graphs),
        message_edge_count=message_edges,
    )


def _btg_dynamic_batches(
    observations: tuple[BtgObservation, ...],
    index: BtgIndex,
    *,
    start_position: int = 0,
) -> Iterator[tuple[BtgTargetedBatch, tuple[int, ...], tuple[BtgObservation, ...], float]]:
    """Pack exact target-restricted graphs under the directed-message budget."""
    graphs: list[BtgTargetedGraph] = []
    positions: list[int] = []
    batch_observations: list[BtgObservation] = []
    build_seconds = 0.0
    message_edges = 0
    for position, observation, graph, seconds in _btg_streamed_graphs(
        observations, index, start_position=start_position
    ):
        would_exceed = bool(graphs) and (
            message_edges + graph.message_edge_count > MESSAGE_EDGE_BUDGET
        )
        if would_exceed:
            yield (
                _btg_merge_targeted_graphs(graphs),
                tuple(positions),
                tuple(batch_observations),
                build_seconds,
            )
            graphs = []
            positions = []
            batch_observations = []
            build_seconds = 0.0
            message_edges = 0
        graphs.append(graph)
        positions.append(position)
        batch_observations.append(observation)
        build_seconds += seconds
        message_edges += graph.message_edge_count
        if graph.message_edge_count > MESSAGE_EDGE_BUDGET:
            yield (
                _btg_merge_targeted_graphs(graphs),
                tuple(positions),
                tuple(batch_observations),
                build_seconds,
            )
            graphs = []
            positions = []
            batch_observations = []
            build_seconds = 0.0
            message_edges = 0
    if graphs:
        yield (
            _btg_merge_targeted_graphs(graphs),
            tuple(positions),
            tuple(batch_observations),
            build_seconds,
        )


def _btg_batch_logits(
    model: GraphSAGEBinaryClassifier,
    batch: BtgTargetedBatch,
    device: torch.device,
) -> torch.Tensor:
    """Return exact seven-class logits for all BTG targets in one batch."""
    device_batch = batch.to(device)
    logits = model.forward_targeted_two_layer(
        device_batch.features,
        device_batch.layer1_edge_index,
        device_batch.layer1_root_positions,
        device_batch.layer2_edge_index,
        device_batch.layer2_root_positions,
    )
    if logits.ndim != 2 or logits.shape != (batch.graph_count, len(BTG_PRIMARY_CLASSES)):
        raise DiamError("BTG targeted model produced an invalid logit shape.")
    return logits


def btg_split_observations(
    index: BtgIndex,
) -> dict[str, tuple[BtgObservation, ...]]:
    """Return temporally ordered frozen BTG observations by split."""
    result = {
        split: tuple(
            observation for observation in index.observations if observation.split == split
        )
        for split in BTG_PRIMARY_SPLIT_COUNTS
    }
    for split, expected in BTG_PRIMARY_SPLIT_COUNTS.items():
        if len(result[split]) != expected:
            raise DiamError(f"BTG split count changed: {split}")
    return result


def _btg_evaluation_checkpoint_path(seed: int, split: str) -> Path:
    """Return the resumable checkpoint path for one exact BTG evaluation split."""
    return PROJECT_ROOT / BTG_CHECKPOINT_ROOT / f"seed_{seed}_{split}_evaluation.npz"


def _audited_fingerprint(path: Path) -> str | None:
    """Return the recorded legacy fingerprint, without certifying its origin."""
    registry = Path(__file__).resolve().parents[2] / "configs/audited_artifacts.json"
    entries = json.loads(registry.read_text(encoding="utf-8"))
    return cast(str | None, entries.get(path.relative_to(PROJECT_ROOT).as_posix()))


def _array_fingerprint(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(str((array.dtype.str, array.shape)).encode())
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _model_fingerprint(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(_array_fingerprint(tensor.detach().cpu().numpy()).encode())
    return digest.hexdigest()


def _validate_evaluation_arrays(
    targets: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    count = len(BTG_PRIMARY_CLASSES)
    if (
        targets.ndim != 1
        or predictions.shape != targets.shape
        or probabilities.shape != (targets.size, count)
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
        or not np.allclose(probabilities.sum(axis=1), 1.0, rtol=0, atol=1e-6)
        or np.any((targets < 0) | (targets >= count))
        or not np.array_equal(predictions, probabilities.argmax(axis=1))
    ):
        raise DiamError("BTG evaluation arrays violate the probability contract.")


def _btg_save_evaluation_checkpoint(
    path: Path,
    *,
    seed: int,
    split: str,
    completed: int,
    best_epoch: int,
    best_macro_f1: float,
    targets: list[int],
    predictions: list[int],
    probabilities: list[np.ndarray],
    model_sha256: str,
    observations_sha256: str,
) -> None:
    """Atomically persist exact evaluation progress without graph artifacts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    probability_array = (
        np.concatenate(probabilities, axis=0).astype(np.float32, copy=False)
        if probabilities
        else np.empty((0, len(BTG_PRIMARY_CLASSES)), dtype=np.float32)
    )
    _validate_evaluation_arrays(np.asarray(targets), np.asarray(predictions), probability_array)
    if completed != len(targets):
        raise DiamError("BTG checkpoint progress does not match its arrays.")
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez(
            handle,
            model_sha256=np.asarray(model_sha256),
            observations_sha256=np.asarray(observations_sha256),
            seed=np.asarray(seed, dtype=np.int64),
            split=np.asarray(split),
            completed=np.asarray(completed, dtype=np.int64),
            best_epoch=np.asarray(best_epoch, dtype=np.int64),
            best_macro_f1=np.asarray(best_macro_f1, dtype=np.float64),
            targets=np.asarray(targets, dtype=np.int64),
            predictions=np.asarray(predictions, dtype=np.int64),
            probabilities=probability_array,
        )
    temporary.replace(path)


def _btg_load_evaluation_checkpoint(
    path: Path,
    *,
    seed: int,
    split: str,
    observation_count: int,
    model_sha256: str,
    observations_sha256: str,
    expected_targets: np.ndarray,
    best_epoch: int,
    best_macro_f1: float,
) -> tuple[int, list[int], list[int], list[np.ndarray]]:
    """Load validated exact evaluation progress or return an empty state."""
    if not path.is_file():
        return 0, [], [], []
    with np.load(path, allow_pickle=False) as payload:
        stored_seed = int(payload["seed"])
        stored_split = str(payload["split"])
        completed = int(payload["completed"])
        stored_best_epoch = int(payload["best_epoch"])
        stored_best_macro_f1 = float(payload["best_macro_f1"])
        targets = np.asarray(payload["targets"], dtype=np.int64)
        predictions = np.asarray(payload["predictions"], dtype=np.int64)
        probabilities = np.asarray(payload["probabilities"], dtype=np.float32)
        bound = {"model_sha256", "observations_sha256"} & set(payload.files)
        if bound:
            if bound != {"model_sha256", "observations_sha256"}:
                raise DiamError("Incomplete BTG checkpoint provenance.")
            if str(payload["observations_sha256"]) != observations_sha256:
                raise DiamError("BTG observation identity changed.")
            if str(payload["model_sha256"]) != model_sha256:
                raise DiamError(
                    "BTG model weights changed; preserve the checkpoint before restarting."
                )
        elif _audited_fingerprint(path) != file_sha256(path) or completed != observation_count:
            raise DiamError("Unverified legacy BTG checkpoint; refusing automatic resume.")
        else:
            print(
                "BTG: audited legacy evaluation; original weight binding unavailable.", flush=True
            )
    _validate_evaluation_arrays(targets, predictions, probabilities)
    if not np.array_equal(targets, expected_targets[:completed]):
        raise DiamError("BTG checkpoint targets changed.")
    valid = (
        stored_seed == seed
        and stored_split == split
        and stored_best_epoch == best_epoch
        and stored_best_macro_f1 == best_macro_f1
        and 0 <= completed <= observation_count
        and targets.shape == (completed,)
        and predictions.shape == (completed,)
        and probabilities.shape == (completed, len(BTG_PRIMARY_CLASSES))
    )
    if not valid:
        # Only a change of selected best model is recoverable.
        # Structural or identity mismatches remain fatal.
        structurally_valid = (
            stored_seed == seed
            and stored_split == split
            and 0 <= completed <= observation_count
            and targets.shape == (completed,)
            and predictions.shape == (completed,)
            and probabilities.shape == (completed, len(BTG_PRIMARY_CLASSES))
        )
        model_changed = stored_best_epoch != best_epoch or stored_best_macro_f1 != best_macro_f1
        if not structurally_valid or not model_changed:
            raise DiamError(f"BTG evaluation checkpoint contract changed: {path}")

        # Preserve the historical evaluation without mixing models.
        archive_dir = path.parent / "archived_evaluations"
        archive_dir.mkdir(parents=True, exist_ok=True)
        historical = archive_dir / (
            f"{path.stem}_epoch_{stored_best_epoch}_f1_{stored_best_macro_f1:.9f}.npz"
        )
        if historical.exists():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
            historical = archive_dir / f"{path.stem}_epoch_{stored_best_epoch}_{digest}.npz"
            if historical.exists():
                raise DiamError(f"Historical evaluation archive already exists: {historical}")
        path.replace(historical)
        print(
            f"BTG {split}: archived evaluation for epoch "
            f"{stored_best_epoch}; selected epoch is {best_epoch}. "
            "Restarting evaluation with the selected model.",
            flush=True,
        )
        return 0, [], [], []
    probability_parts = [probabilities] if completed else []
    return completed, targets.tolist(), predictions.tolist(), probability_parts


def btg_streaming_logits(
    model: GraphSAGEBinaryClassifier,
    observation: BtgObservation,
    index: BtgIndex,
    *,
    chunk_size: int = 16384,
    max_first_nodes: int = 5_000_000,
    aggregation: str = "auto",
) -> torch.Tensor:
    """Two-layer exact-causal BTG inference with bounded, grouped CPU reads.

    Grouping only changes the arithmetic reduction order. It never samples,
    truncates, deduplicates incidences, or changes the temporal cutoff.
    """
    if torch.is_grad_enabled():
        raise DiamError("BTG streaming logits require inference_mode/no_grad.")
    if chunk_size < 1 or max_first_nodes < 1:
        raise DiamError("BTG streaming limits must be positive.")
    if len(model.convolutions) != 2:
        raise DiamError("BTG streaming requires exactly two SAGEConv layers.")
    if next(model.parameters()).device.type != "cpu":
        raise DiamError("BTG streaming requires the CPU model.")
    conv1, conv2 = model.convolutions
    for conv in (conv1, conv2):
        model.validate_convolution(conv)

    cutoff = observation.observation_time
    center = np.asarray([observation.alias], dtype=np.uint32)
    center_starts, center_counts = btg_causal_prefix_bounds(center, cutoff, index)
    center_degree = int(center_counts[0])
    center_start = int(center_starts[0])
    if center_degree > max_first_nodes:
        raise DiamError(
            f"BTG first-hop degree {center_degree:,} exceeds safe limit "
            f"{max_first_nodes:,}; stopped before allocating."
        )
    first = np.empty(center_degree + 1, dtype=np.uint32)
    first[0] = observation.alias
    for offset in range(0, center_degree, chunk_size):
        length = min(chunk_size, center_degree - offset)
        first[offset + 1 : offset + length + 1] = index.sorted_neighbor[
            center_start + offset : center_start + offset + length
        ]
    first = np.unique(first)
    if first.size > max_first_nodes:
        raise DiamError("BTG first-hop frontier exceeded its safety limit.")

    starts, counts = btg_causal_prefix_bounds(first, cutoff, index)
    out_degree = np.zeros(first.size, dtype=np.float32)
    active = counts > 0
    if bool(np.any(active)):
        out_degree[active] = np.asarray(
            _btg_ordered_memmap_gather(
                index.sorted_out_prefix, starts[active] + counts[active] - 1
            ),
            dtype=np.float32,
        )
    in_degree = counts.astype(np.float32, copy=False) - out_degree
    root_values = np.stack(
        (np.log1p(out_degree), np.log1p(in_degree), np.log1p(out_degree + in_degree)),
        axis=1,
    ).astype(np.float32, copy=False)
    if not bool(np.isfinite(root_values).all()):
        raise DiamError("Non-finite causal BTG root features.")

    # Shared two-hop feature queries are amortized across *several* first-hop
    # roots, avoiding per-root memmap searches and tiny PyTorch kernels.
    feature_cache: dict[int, np.ndarray] = {}
    feature_cache_limit = 250_000

    def features(aliases: np.ndarray, *, use_cache: bool = True) -> np.ndarray:
        aliases = np.asarray(aliases, dtype=np.uint32).reshape(-1)
        if aliases.size == 0:
            return np.empty((0, 3), dtype=np.float32)
        values = np.empty((aliases.size, 3), dtype=np.float32)
        lookup_positions = np.searchsorted(first, aliases)
        inside = np.zeros(aliases.size, dtype=np.bool_)
        np.less(lookup_positions, first.size, out=inside)
        inside[inside] = first[lookup_positions[inside]] == aliases[inside]
        if bool(np.any(inside)):
            values[inside] = root_values[lookup_positions[inside]]
        if not use_cache:
            if bool(np.any(~inside)):
                absent = aliases[~inside]
                out, inc = _btg_exact_causal_degrees(absent, cutoff, index)
                computed = np.stack(
                    (np.log1p(out), np.log1p(inc), np.log1p(out + inc)), axis=1
                ).astype(np.float32, copy=False)
                if not bool(np.isfinite(computed).all()):
                    raise DiamError("Non-finite causal BTG features.")
                values[~inside] = computed
            return values
        absent_positions = np.flatnonzero(~inside)
        misses: list[int] = []
        missing_aliases: list[int] = []
        for missing_position in absent_positions:
            alias = int(aliases[missing_position])
            cached = feature_cache.get(alias)
            if cached is None:
                misses.append(int(missing_position))
                missing_aliases.append(alias)
            else:
                values[missing_position] = cached
        if missing_aliases:
            out, inc = _btg_exact_causal_degrees(
                np.asarray(missing_aliases, dtype=np.uint32), cutoff, index
            )
            computed = np.stack((np.log1p(out), np.log1p(inc), np.log1p(out + inc)), axis=1).astype(
                np.float32, copy=False
            )
            if not bool(np.isfinite(computed).all()):
                raise DiamError("Non-finite causal BTG features.")
            for position, alias, row in zip(misses, missing_aliases, computed, strict=True):
                values[position] = row
                if len(feature_cache) < feature_cache_limit:
                    feature_cache[alias] = row.copy()
        return values

    # Deduplicate globally only when the message count is memory-bounded.
    # Temporal cutoffs, parallel edges and exact message counts are unchanged.
    neighbor_totals = np.zeros((first.size, 3), dtype=np.float64)
    total_messages = int(np.sum(counts, dtype=np.int64))
    global_message_limit = 9_000_000

    if aggregation not in ("auto", "global", "grouped", "chunked", "indexed"):
        raise DiamError("BTG aggregation must be auto, global, grouped, chunked, or indexed.")
    if aggregation == "global" and total_messages > global_message_limit:
        raise DiamError("BTG global aggregation exceeds the memory safety limit.")

    # Heavy observations use disk-backed exact global deduplication.
    use_global = aggregation == "global" and total_messages > 0
    use_indexed = total_messages > 0 and (
        aggregation == "indexed" or (aggregation == "auto" and total_messages >= 4_000_000)
    )
    if aggregation == "auto" and total_messages >= 1_000_000:
        selected = "indexed" if use_indexed else "chunked"
        print(
            f"BTG aggregation: {selected}; messages={total_messages:,}",
            flush=True,
        )

    if use_global:
        profile = total_messages >= 1_000_000
        started = time.perf_counter()

        if profile:
            print(
                f"BTG global: messages={total_messages:,}; roots={first.size:,}; stage=read",
                flush=True,
            )

        neighbor_aliases = np.empty(total_messages, dtype=np.uint32)
        cursor = 0

        for first_start, first_count in zip(starts, counts, strict=True):
            degree = int(first_count)
            if degree:
                begin = int(first_start)
                neighbor_aliases[cursor : cursor + degree] = index.sorted_neighbor[
                    begin : begin + degree
                ]
                cursor += degree

        if cursor != total_messages:
            raise DiamError("BTG causal message count changed during grouped read.")

        read_seconds = time.perf_counter() - started

        unique_aliases, inverse = np.unique(neighbor_aliases, return_inverse=True)
        del neighbor_aliases

        unique_seconds = time.perf_counter() - started - read_seconds

        if profile:
            print(
                f"BTG global: unique={unique_aliases.size:,}; "
                f"read_s={read_seconds:.2f}; unique_s={unique_seconds:.2f}; "
                "stage=features",
                flush=True,
            )

        feature_values = np.empty((unique_aliases.size, 3), dtype=np.float32)
        batch_size = 131_072

        for left in range(0, unique_aliases.size, batch_size):
            right = min(left + batch_size, unique_aliases.size)
            feature_values[left:right] = features(unique_aliases[left:right], use_cache=False)

            if profile and (right == unique_aliases.size or right % (8 * batch_size) == 0):
                print(
                    f"BTG global: features={right:,}/{unique_aliases.size:,}; "
                    f"elapsed_s={time.perf_counter() - started:.1f}",
                    flush=True,
                )

        del unique_aliases

        feature_seconds = time.perf_counter() - started - read_seconds - unique_seconds

        # Reconstruct all message contributions using their original multiplicity.
        root_ids = np.repeat(np.arange(first.size, dtype=np.int32), counts)

        if root_ids.size != total_messages:
            raise DiamError("BTG causal destinations changed during aggregation.")

        for left in range(0, total_messages, batch_size):
            right = min(left + batch_size, total_messages)
            destination = root_ids[left:right]
            block_values = feature_values[inverse[left:right]]

            base = int(destination[0])
            width = int(destination[-1]) - base + 1
            relative = destination - base

            for column in range(3):
                neighbor_totals[base : base + width, column] += np.bincount(
                    relative,
                    weights=block_values[:, column],
                    minlength=width,
                )

        del inverse, feature_values, root_ids

        if profile:
            reduce_seconds = (
                time.perf_counter() - started - read_seconds - unique_seconds - feature_seconds
            )
            print(
                f"BTG global: complete; features_s={feature_seconds:.2f}; "
                f"reduce_s={reduce_seconds:.2f}; "
                f"total_s={time.perf_counter() - started:.2f}",
                flush=True,
            )
    elif use_indexed:
        # Exact two-pass aggregation with disk-backed unique aliases.
        import shutil
        import tempfile

        scratch_root = PROJECT_ROOT / "results/cache"
        scratch_root.mkdir(parents=True, exist_ok=True)
        estimated_scratch = 16 * total_messages + 256 * 1024**2
        if shutil.disk_usage(scratch_root).free < estimated_scratch:
            raise DiamError(
                "BTG indexed requires temporary disk space of at most "
                f"{estimated_scratch / 1024**3:.2f} GiB; "
                "no checkpoint was modified."
            )

        started = time.perf_counter()
        print(
            f"BTG indexed: messages={total_messages:,}; roots={first.size:,}; stage=read",
            flush=True,
        )

        with tempfile.TemporaryDirectory(prefix="btg_indexed_", dir=scratch_root) as scratch:
            directory = Path(scratch)
            all_aliases = np.memmap(
                directory / "aliases.u32",
                dtype=np.uint32,
                mode="w+",
                shape=(total_messages,),
            )
            cursor = 0
            next_report = 5_000_000

            for first_start, first_count in zip(starts, counts, strict=True):
                degree = int(first_count)
                begin = int(first_start)
                for offset in range(0, degree, 131_072):
                    take = min(131_072, degree - offset)
                    all_aliases[cursor : cursor + take] = index.sorted_neighbor[
                        begin + offset : begin + offset + take
                    ]
                    cursor += take
                    if cursor >= next_report:
                        print(
                            f"BTG indexed: read={cursor:,}/{total_messages:,}; "
                            f"elapsed_s={time.perf_counter() - started:.1f}",
                            flush=True,
                        )
                        next_report = (cursor // 5_000_000 + 1) * 5_000_000

            if cursor != total_messages:
                raise DiamError("BTG indexed message count changed during read.")

            all_aliases.flush()
            read_seconds = time.perf_counter() - started
            print(
                f"BTG indexed: read_s={read_seconds:.1f}; stage=sort",
                flush=True,
            )

            all_aliases.sort(kind="quicksort")
            sort_seconds = time.perf_counter() - started - read_seconds
            print(
                f"BTG indexed: sort_s={sort_seconds:.1f}; stage=compact",
                flush=True,
            )

            # In-place global deduplication with bounded working arrays.
            distinct_count = 0
            previous_alias: int | None = None

            for left in range(0, total_messages, 2_000_000):
                right = min(left + 2_000_000, total_messages)
                block = all_aliases[left:right]
                keep = np.empty(block.size, dtype=np.bool_)
                keep[0] = previous_alias is None or int(block[0]) != previous_alias
                keep[1:] = block[1:] != block[:-1]
                previous_alias = int(block[-1])
                distinct = block[keep]
                width = int(distinct.size)
                all_aliases[distinct_count : distinct_count + width] = distinct
                distinct_count += width

            if not 0 < distinct_count <= total_messages:
                raise DiamError("BTG indexed unique-alias invariant failed.")

            unique_aliases = all_aliases[:distinct_count]
            print(
                f"BTG indexed: unique={distinct_count:,}; "
                f"reused_fraction="
                f"{1 - distinct_count / total_messages:.2%}; "
                "stage=features",
                flush=True,
            )

            # Exactly one causal feature computation per unique alias.
            feature_table = np.memmap(
                directory / "features.f32",
                dtype=np.float32,
                mode="w+",
                shape=(distinct_count, 3),
            )
            batch_size = 131_072
            feature_started = time.perf_counter()

            for left in range(0, distinct_count, batch_size):
                right = min(left + batch_size, distinct_count)
                feature_table[left:right] = features(
                    unique_aliases[left:right],
                    use_cache=False,
                )
                if right == distinct_count or (right // batch_size) % 8 == 0:
                    print(
                        f"BTG indexed: features="
                        f"{right:,}/{distinct_count:,}; "
                        f"elapsed_s="
                        f"{time.perf_counter() - feature_started:.1f}",
                        flush=True,
                    )

            feature_table.flush()
            print(
                f"BTG indexed: features_s="
                f"{time.perf_counter() - feature_started:.1f}; "
                "stage=reduce",
                flush=True,
            )

            # Revisit every original incidence in its root order.
            root_position = 0
            root_offset = 0
            block_limit = min(chunk_size * 8, 131_072)
            reduced = 0
            block_number = 0
            reduction_started = time.perf_counter()

            while root_position < first.size:
                base = root_position
                remaining = block_limit
                segments: list[np.ndarray] = []
                destinations: list[np.ndarray] = []

                while root_position < first.size and remaining and root_position - base < 1024:
                    degree = int(counts[root_position])
                    available = degree - root_offset

                    if available == 0:
                        root_position += 1
                        root_offset = 0
                        continue

                    take = min(available, remaining)
                    begin = int(starts[root_position]) + root_offset
                    segments.append(
                        np.asarray(
                            index.sorted_neighbor[begin : begin + take],
                            dtype=np.uint32,
                        ).copy()
                    )
                    destinations.append(
                        np.full(
                            take,
                            root_position - base,
                            dtype=np.int32,
                        )
                    )
                    root_offset += take
                    remaining -= take

                    if root_offset == degree:
                        root_position += 1
                        root_offset = 0

                if not segments:
                    continue

                neighbors = np.concatenate(segments)
                destination = np.concatenate(destinations)

                unique, inverse = np.unique(neighbors, return_inverse=True)
                mapped = np.searchsorted(unique_aliases, unique)

                if bool(np.any(mapped >= distinct_count)) or not bool(
                    np.array_equal(unique_aliases[mapped], unique)
                ):
                    raise DiamError("BTG indexed lookup lost an exact alias.")

                source_values = feature_table[mapped][inverse]
                width = int(destination[-1]) + 1

                for column in range(3):
                    neighbor_totals[base : base + width, column] += np.bincount(
                        destination,
                        weights=source_values[:, column],
                        minlength=width,
                    )

                reduced += int(neighbors.size)
                block_number += 1

                if block_number % 40 == 0 or reduced == total_messages:
                    elapsed = time.perf_counter() - reduction_started
                    print(
                        f"BTG indexed: reduce="
                        f"{reduced:,}/{total_messages:,}; "
                        f"blocks={block_number:,}; "
                        f"elapsed_s={elapsed:.1f}",
                        flush=True,
                    )

            if reduced != total_messages:
                raise DiamError("BTG indexed reduction changed message count.")

            del feature_table, unique_aliases, all_aliases

        print(
            f"BTG indexed: complete; total_s={time.perf_counter() - started:.1f}",
            flush=True,
        )

    else:
        root_position = 0
        root_offset = 0
        block_limit = min(chunk_size * 8, 131_072)
        chunked_started = time.perf_counter()
        chunked_processed = 0
        chunked_blocks = 0
        print(
            f"BTG chunked: messages={total_messages:,}; "
            f"roots={first.size:,}; block_limit={block_limit:,}; stage=read",
            flush=True,
        )
        while root_position < first.size:
            base = root_position
            remaining = block_limit
            block_segments: list[np.ndarray] = []
            block_destinations: list[np.ndarray] = []
            while root_position < first.size and remaining and root_position - base < 1024:
                degree = int(counts[root_position])
                available = degree - root_offset
                if available == 0:
                    root_position += 1
                    root_offset = 0
                    continue
                take = min(available, remaining)
                begin = int(starts[root_position]) + root_offset
                block_segments.append(
                    np.asarray(index.sorted_neighbor[begin : begin + take], dtype=np.uint32).copy()
                )
                block_destinations.append(np.full(take, root_position - base, dtype=np.int32))
                root_offset += take
                remaining -= take
                if root_offset == degree:
                    root_position += 1
                    root_offset = 0
            if not block_segments:
                continue
            neighbors = np.concatenate(block_segments)
            destination = np.concatenate(block_destinations)
            unique, inverse = np.unique(neighbors, return_inverse=True)
            # Deduplicate within the bounded block, then query features
            # in vectorized batches. The original message multiplicity
            # is restored by inverse before the exact destination sum.
            source_values = features(unique, use_cache=(aggregation == "grouped"))[inverse]
            width = int(destination[-1]) + 1
            for column in range(3):
                neighbor_totals[base : base + width, column] += np.bincount(
                    destination, weights=source_values[:, column], minlength=width
                )
            chunked_processed += len(neighbors)
            chunked_blocks += 1
            if chunked_blocks % 10 == 0 or chunked_processed == total_messages:
                elapsed = time.perf_counter() - chunked_started
                rate = chunked_processed / max(elapsed, 1e-9)
                eta = (total_messages - chunked_processed) / max(rate, 1e-9)
                print(
                    f"BTG chunked: {chunked_processed:,}/{total_messages:,}; "
                    f"blocks={chunked_blocks:,}; elapsed_s={elapsed:.1f}; "
                    f"messages_s={rate:,.0f}; eta_min={eta / 60:.1f}",
                    flush=True,
                )
        if chunked_processed != total_messages:
            raise DiamError("BTG chunked message count mismatch.")

    # Batched first convolution; the root order is the unchanged sorted frontier.
    hidden1 = torch.empty((first.size, cast(int, conv1.out_channels)), dtype=torch.float32)
    root_tensor = torch.from_numpy(root_values)
    for left in range(0, first.size, 4096):
        right = min(left + 4096, first.size)
        means = (neighbor_totals[left:right] / np.maximum(counts[left:right, None], 1)).astype(
            np.float32
        )
        hidden1[left:right] = torch.relu(
            model.finish_convolution(conv1, torch.from_numpy(means), root_tensor[left:right])
        )
    del neighbor_totals

    # Keep second-layer multiplicity and reduction order unchanged.
    center_position = int(np.searchsorted(first, observation.alias))
    center_hidden = hidden1[center_position : center_position + 1]
    neighbor_sum2 = torch.zeros_like(center_hidden)
    for offset in range(0, center_degree, chunk_size):
        length = min(chunk_size, center_degree - offset)
        neighbors = np.asarray(
            index.sorted_neighbor[center_start + offset : center_start + offset + length],
            dtype=np.uint32,
        )
        positions = np.searchsorted(first, neighbors)
        if not bool(np.all(positions < len(first))):
            raise DiamError("BTG first-hop frontier changed during inference.")
        if not bool(np.all(first[positions] == neighbors)):
            raise DiamError("BTG first-hop frontier changed during inference.")
        neighbor_sum2 += hidden1.index_select(0, torch.from_numpy(positions.astype(np.int64))).sum(
            dim=0, keepdim=True
        )
    mean2 = neighbor_sum2 / max(center_degree, 1)
    hidden2 = torch.relu(model.finish_convolution(conv2, mean2, center_hidden))
    return cast(torch.Tensor, model.classifier(hidden2))


def _btg_predict(
    model: GraphSAGEBinaryClassifier,
    observations: tuple[BtgObservation, ...],
    index: BtgIndex,
    *,
    split: str,
    device: torch.device,
    seed: int | None = None,
    best_epoch: int | None = None,
    best_macro_f1: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict one BTG split exactly with bounded GPU use and resumable progress."""
    model.eval()
    predictions: list[int] = []
    targets: list[int] = []
    probability_parts: list[np.ndarray] = []
    completed = 0
    checkpoint_path: Path | None = None
    model_sha256 = ""
    observations_sha256 = ""
    if seed is not None:
        if best_epoch is None or best_macro_f1 is None:
            raise DiamError("BTG resumable evaluation requires the selected checkpoint metadata.")
        model_sha256 = _model_fingerprint(model)
        observations_sha256 = hashlib.sha256(
            json.dumps([asdict(item) for item in observations], sort_keys=True).encode()
        ).hexdigest()
        resolved_checkpoint_path = _btg_evaluation_checkpoint_path(seed, split)
        checkpoint_path = resolved_checkpoint_path
        completed, targets, predictions, probability_parts = _btg_load_evaluation_checkpoint(
            resolved_checkpoint_path,
            seed=seed,
            split=split,
            observation_count=len(observations),
            model_sha256=model_sha256,
            observations_sha256=observations_sha256,
            expected_targets=np.asarray([BTG_CLASS_TO_INDEX[item.label] for item in observations]),
            best_epoch=best_epoch,
            best_macro_f1=best_macro_f1,
        )
        if completed:
            print(
                f"BTG {split}: resuming exact evaluation at {completed:,}/{len(observations):,}.",
                flush=True,
            )

    if completed == len(observations) and completed:
        return (
            np.asarray(targets, dtype=np.int64),
            np.asarray(predictions, dtype=np.int64),
            np.concatenate(probability_parts, axis=0),
        )
    cpu_device = torch.device("cpu")
    cpu_model = copy.deepcopy(model).to(cpu_device) if device.type == "cuda" else model
    cpu_model.eval()
    start = time.perf_counter()
    initial_completed = completed
    cumulative_graph_build_seconds = 0.0
    cumulative_model_seconds = 0.0
    cumulative_messages = 0
    # test_far bypasses graph materialization, batching and disk graph caches.
    if split == "test_far":
        # Persist every successful observation to avoid losing expensive work.
        recent_seconds: list[float] = []
        with torch.inference_mode():
            for position in range(completed, len(observations)):
                observation = observations[position]
                observation_started = time.perf_counter()
                logits = btg_streaming_logits(cpu_model, observation, index)
                probabilities = (
                    torch.softmax(logits, dim=1).cpu().numpy().astype(np.float32, copy=False)
                )
                if probabilities.shape != (1, len(BTG_PRIMARY_CLASSES)) or not bool(
                    np.isfinite(probabilities).all()
                ):
                    raise DiamError(f"BTG test_far invalid probabilities at position {position}.")
                predictions.append(int(np.argmax(probabilities[0])))
                targets.append(BTG_CLASS_TO_INDEX[observation.label])
                probability_parts.append(probabilities)
                completed += 1
                if checkpoint_path is not None:
                    assert seed is not None and best_epoch is not None
                    assert best_macro_f1 is not None
                    _btg_save_evaluation_checkpoint(
                        checkpoint_path,
                        seed=seed,
                        split=split,
                        completed=completed,
                        best_epoch=best_epoch,
                        best_macro_f1=best_macro_f1,
                        targets=targets,
                        predictions=predictions,
                        probabilities=probability_parts,
                        model_sha256=model_sha256,
                        observations_sha256=observations_sha256,
                    )
                seconds = time.perf_counter() - observation_started
                recent_seconds.append(seconds)
                if len(recent_seconds) > 25:
                    recent_seconds.pop(0)
                recent_mean = sum(recent_seconds) / len(recent_seconds)
                remaining = len(observations) - completed
                print(
                    f"BTG {split}: {completed:,}/{len(observations):,}; "
                    f"position={position}; observation_s={seconds:.2f}; "
                    f"recent_mean_s={recent_mean:.2f}; "
                    f"recent_eta_h={remaining * recent_mean / 3600:.2f}; "
                    f"checkpoint={'saved' if checkpoint_path is not None else 'disabled'}",
                    flush=True,
                )
        return (
            np.asarray(targets, dtype=np.int64),
            np.asarray(predictions, dtype=np.int64),
            np.concatenate(probability_parts, axis=0),
        )

    # Release inactive objects between large, independent graph evaluations.
    with torch.inference_mode():
        for batch, _, batch_observations, build_seconds in _btg_dynamic_batches(
            observations,
            index,
            start_position=completed,
        ):
            cumulative_graph_build_seconds += build_seconds
            cumulative_messages += batch.message_edge_count
            use_cpu = device.type == "cuda" and (
                batch.message_edge_count > BTG_EVAL_GPU_MESSAGE_LIMIT
            )
            execution_device = cpu_device if use_cpu else device
            execution_model = cpu_model if use_cpu else model
            model_started = time.perf_counter()
            logits = _btg_batch_logits(execution_model, batch, execution_device)
            if execution_device.type == "cuda":
                torch.cuda.synchronize(execution_device)
            cumulative_model_seconds += time.perf_counter() - model_started
            batch_probabilities = torch.softmax(logits, dim=1)
            batch_predictions = torch.argmax(batch_probabilities, dim=1)
            predictions.extend(int(value) for value in batch_predictions.cpu().tolist())
            targets.extend(
                BTG_CLASS_TO_INDEX[observation.label] for observation in batch_observations
            )
            probability_parts.append(
                batch_probabilities.cpu().numpy().astype(np.float32, copy=False)
            )
            completed += batch.graph_count
            del batch_probabilities, batch_predictions, logits
            if batch.message_edge_count > MESSAGE_EDGE_BUDGET:
                gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            should_checkpoint = checkpoint_path is not None and (
                completed % BTG_PROGRESS_INTERVAL < batch.graph_count
                or completed == len(observations)
            )
            if should_checkpoint:
                if (
                    checkpoint_path is None
                    or seed is None
                    or best_epoch is None
                    or best_macro_f1 is None
                ):
                    raise DiamError("BTG evaluation checkpoint metadata became unavailable.")
                _btg_save_evaluation_checkpoint(
                    checkpoint_path,
                    seed=seed,
                    split=split,
                    completed=completed,
                    best_epoch=best_epoch,
                    best_macro_f1=best_macro_f1,
                    targets=targets,
                    predictions=predictions,
                    probabilities=probability_parts,
                    model_sha256=model_sha256,
                    observations_sha256=observations_sha256,
                )
            if completed % BTG_PROGRESS_INTERVAL < batch.graph_count or completed == len(
                observations
            ):
                elapsed = time.perf_counter() - start
                processed = completed - initial_completed
                rate = processed / max(elapsed, 1e-9)
                eta = (len(observations) - completed) / max(rate, 1e-9)
                mode = "cpu_exact" if use_cpu else "gpu_exact_bounded"
                other_seconds = max(
                    0.0,
                    elapsed - cumulative_graph_build_seconds - cumulative_model_seconds,
                )
                print(
                    f"BTG {split}: {completed:,}/{len(observations):,}; "
                    f"obs/s={rate:.3f}; mode={mode}; "
                    f"build_s={cumulative_graph_build_seconds:.1f}; "
                    f"model_s={cumulative_model_seconds:.1f}; "
                    f"other_s={other_seconds:.1f}; "
                    f"messages={cumulative_messages:,}; "
                    f"eta={eta / 3600.0:.2f}h",
                    flush=True,
                )
    probabilities_array = np.concatenate(probability_parts, axis=0)
    return (
        np.asarray(targets, dtype=np.int64),
        np.asarray(predictions, dtype=np.int64),
        probabilities_array,
    )


def _btg_rng_state() -> dict[str, object]:
    """Capture Torch RNG state required for deterministic intra-epoch resume."""
    state: dict[str, object] = {"torch_rng_state": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return state


def _btg_checkpoint_int(
    payload: dict[str, object],
    key: str,
    *,
    default: int | None = None,
) -> int:
    """Return one validated integer field from a BTG checkpoint."""
    value = payload.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise DiamError(f"BTG checkpoint field {key!r} must be an integer.")
    return value


def _btg_checkpoint_float(payload: dict[str, object], key: str) -> float:
    """Return one validated numeric field from a BTG checkpoint."""
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DiamError(f"BTG checkpoint field {key!r} must be numeric.")
    return float(value)


def _btg_restore_rng_state(payload: dict[str, object]) -> None:
    """Restore Torch RNG state from an intra-epoch checkpoint."""
    torch_state = payload.get("torch_rng_state")
    if isinstance(torch_state, torch.Tensor):
        torch.set_rng_state(torch_state.detach().to(device="cpu", dtype=torch.uint8).contiguous())

    cuda_state = payload.get("cuda_rng_state_all")
    if torch.cuda.is_available() and isinstance(cuda_state, list):
        normalized_cuda_state: list[torch.Tensor] = []
        for state in cuda_state:
            if not isinstance(state, torch.Tensor):
                raise DiamError("BTG CUDA RNG checkpoint state is malformed.")
            normalized_cuda_state.append(
                state.detach().to(device="cpu", dtype=torch.uint8).contiguous()
            )
        torch.cuda.set_rng_state_all(normalized_cuda_state)


def _btg_save_latest_checkpoint(
    path: Path,
    *,
    model: GraphSAGEBinaryClassifier,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    next_position: int,
    best_macro_f1: float,
    best_epoch: int,
    stale_epochs: int,
) -> None:
    """Persist deterministic BTG training state, including intra-epoch progress."""
    payload: dict[str, object] = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "next_position": next_position,
        "best_macro_f1": best_macro_f1,
        "best_epoch": best_epoch,
        "stale_epochs": stale_epochs,
    }
    payload.update(_btg_rng_state())
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _btg_append_evaluation_rows(
    *,
    seed: int,
    split: str,
    observations: tuple[BtgObservation, ...],
    targets: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    best_epoch: int,
    best_macro_f1: float,
    metric_rows: list[dict[str, object]],
    class_rows: list[dict[str, object]],
    prediction_rows: list[dict[str, object]],
) -> None:
    """Append aggregate, per-class, and per-observation reproducibility rows."""
    _validate_evaluation_arrays(targets, predictions, probabilities)
    if len(observations) != targets.size:
        raise DiamError("BTG observation count changed.")
    for rows in (metric_rows, class_rows, prediction_rows):
        rows[:] = [row for row in rows if (row["seed"], row["split"]) != (seed, split)]
    labels = np.arange(len(BTG_PRIMARY_CLASSES))
    macro_f1 = float(
        f1_score(targets, predictions, labels=labels, average="macro", zero_division=0)
    )
    accuracy = float(np.mean(targets == predictions))
    metric_rows.append(
        {
            "model": "btg_exact_causal_graphsage",
            "seed": seed,
            "split": split,
            "macro_f1": macro_f1,
            "accuracy": accuracy,
            "best_epoch": best_epoch,
            "best_validation_macro_f1": best_macro_f1,
        }
    )
    for class_index, class_name in enumerate(BTG_PRIMARY_CLASSES):
        actual = targets == class_index
        predicted = predictions == class_index
        true_positive = int(np.sum(actual & predicted))
        false_positive = int(np.sum(~actual & predicted))
        false_negative = int(np.sum(actual & ~predicted))
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        class_f1 = (
            2.0 * precision * recall / (precision + recall) if precision + recall > 0.0 else 0.0
        )
        class_rows.append(
            {
                "seed": seed,
                "split": split,
                "class": class_name,
                "support": int(np.sum(actual)),
                "precision": precision,
                "recall": recall,
                "f1": class_f1,
            }
        )
    for row_index, observation in enumerate(observations):
        row: dict[str, object] = {
            "seed": seed,
            "split": split,
            "alias": observation.alias,
            "observation_time": observation.observation_time,
            "true_class": BTG_PRIMARY_CLASSES[int(targets[row_index])],
            "predicted_class": BTG_PRIMARY_CLASSES[int(predictions[row_index])],
        }
        for class_index, class_name in enumerate(BTG_PRIMARY_CLASSES):
            row[f"prob_{class_name.lower()}"] = float(probabilities[row_index, class_index])
        prediction_rows.append(row)


def _btg_verify_targeted_equivalence() -> None:
    """Fail closed unless targeted two-layer execution matches the full graph."""
    torch.manual_seed(7)
    full_model = GraphSAGEBinaryClassifier(
        input_dim=len(FEATURE_NAMES),
        hidden_dims=[8, 4],
        dropout=0.0,
        edge_chunk_size=3,
        output_dim=len(BTG_PRIMARY_CLASSES),
    )
    targeted_model = copy.deepcopy(full_model)
    full_model.eval()
    targeted_model.eval()

    original_edges = torch.tensor(
        [[0, 0, 1, 1, 2, 2, 1], [1, 2, 2, 3, 4, 5, 1]],
        dtype=torch.int64,
    )
    full_edges = torch.cat((original_edges, original_edges.flip(0)), dim=1)
    first_nodes = torch.tensor([0, 1, 2], dtype=torch.int64)
    layer1_mask = torch.isin(full_edges[1], first_nodes)
    layer1_edges = full_edges[:, layer1_mask].clone()
    layer2_mask = full_edges[1] == 0
    layer2_sources = full_edges[0, layer2_mask]
    layer2_edges = torch.stack((layer2_sources, torch.zeros_like(layer2_sources)), dim=0)

    features_full = torch.randn(6, len(FEATURE_NAMES), requires_grad=True)
    features_targeted = features_full.detach().clone().requires_grad_(True)
    full_logits = full_model(features_full, full_edges)[0:1]
    targeted_logits = targeted_model.forward_targeted_two_layer(
        features_targeted,
        layer1_edges,
        first_nodes,
        layer2_edges,
        torch.tensor([0], dtype=torch.int64),
    )
    if not torch.allclose(full_logits, targeted_logits, rtol=1e-6, atol=1e-7):
        error = float(torch.max(torch.abs(full_logits - targeted_logits)))
        raise DiamError(f"BTG targeted forward equivalence failed: max_error={error:.3e}")

    full_loss = torch.sum(full_logits.square())
    targeted_loss = torch.sum(targeted_logits.square())
    torch.autograd.backward(full_loss)
    torch.autograd.backward(targeted_loss)
    if features_full.grad is None or features_targeted.grad is None:
        raise DiamError("BTG targeted feature-gradient equivalence produced no gradient.")
    if not torch.allclose(features_full.grad, features_targeted.grad, rtol=1e-6, atol=1e-7):
        error = float(torch.max(torch.abs(features_full.grad - features_targeted.grad)))
        raise DiamError(f"BTG targeted feature-gradient equivalence failed: max_error={error:.3e}")
    for (full_name, full_parameter), (target_name, target_parameter) in zip(
        full_model.named_parameters(), targeted_model.named_parameters(), strict=True
    ):
        if full_name != target_name:
            raise DiamError("BTG targeted parameter alignment changed.")
        if full_parameter.grad is None or target_parameter.grad is None:
            raise DiamError(f"BTG targeted parameter gradient missing: {full_name}")
        if not torch.allclose(full_parameter.grad, target_parameter.grad, rtol=1e-6, atol=1e-7):
            error = float(torch.max(torch.abs(full_parameter.grad - target_parameter.grad)))
            raise DiamError(
                "BTG targeted parameter-gradient equivalence failed: "
                f"parameter={full_name}, max_error={error:.3e}"
            )
    print(
        "BTG targeted two-layer equivalence: forward and gradients PASSED.",
        flush=True,
    )


def _btg_persist_completed_split(
    *,
    seed: int,
    split: str,
    metric_rows: list[dict[str, object]],
    class_rows: list[dict[str, object]],
    prediction_rows: list[dict[str, object]],
) -> None:
    """Atomically retain completed splits and all unrelated seed results."""
    for relative, rows, keys in (
        (BTG_METRICS_PATH, metric_rows, ["seed", "split"]),
        (BTG_CLASS_METRICS_PATH, class_rows, ["seed", "split", "class"]),
        (BTG_PREDICTIONS_PATH, prediction_rows, ["seed", "split", "alias", "observation_time"]),
    ):
        path = PROJECT_ROOT / relative
        selected = pd.DataFrame(rows)
        selected = selected.loc[(selected["seed"] == seed) & (selected["split"] == split)]
        if selected.empty or selected.duplicated(subset=keys).any():
            raise DiamError(f"BTG output has missing or duplicate evaluation rows: {path}")
        if path.is_file():
            existing = pd.read_csv(path)
            if not {"seed", "split"}.issubset(existing.columns):
                raise DiamError(f"BTG output lacks seed/split columns: {path}")
            existing = existing.loc[~((existing["seed"] == seed) & (existing["split"] == split))]
            selected = pd.concat([existing, selected], ignore_index=True)
        if selected.duplicated(subset=keys).any():
            raise DiamError(f"BTG output contains unrelated duplicate identities: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".merge_tmp")
        selected.to_csv(temporary, index=False)
        temporary.replace(path)


def _btg_evaluate_only(seed: int, *, far_only: bool = False) -> pd.DataFrame:
    """Evaluate a frozen best BTG checkpoint without training or optimizer updates."""
    if seed not in SEEDS:
        raise DiamError(f"Unsupported BTG evaluation seed: {seed}")
    checkpoint_dir = PROJECT_ROOT / BTG_CHECKPOINT_ROOT
    best_path = checkpoint_dir / f"seed_{seed}_best.pt"
    latest_path = checkpoint_dir / f"seed_{seed}_latest.pt"
    if not best_path.is_file() or not latest_path.is_file():
        raise DiamError("Best and latest checkpoints are required for evaluation-only.")
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    latest = torch.load(latest_path, map_location="cpu", weights_only=True)
    best_epoch = _btg_checkpoint_int(best, "epoch")
    selected_epoch = _btg_checkpoint_int(latest, "best_epoch")
    best_macro_f1 = _btg_checkpoint_float(latest, "best_macro_f1")
    if best_epoch != selected_epoch or not np.isfinite(best_macro_f1):
        raise DiamError("Best checkpoint does not match latest checkpoint selection.")
    model_state = best.get("model_state")
    if not isinstance(model_state, dict):
        raise DiamError("Best checkpoint model state is missing.")
    _btg_verify_targeted_equivalence()
    index = load_btg_index()
    splits = btg_split_observations(index)
    device = resolve_torch_device("auto")
    model = GraphSAGEBinaryClassifier(
        input_dim=len(FEATURE_NAMES),
        hidden_dims=[64, 32],
        dropout=0.20,
        edge_chunk_size=EDGE_CHUNK_SIZE,
        output_dim=len(BTG_PRIMARY_CLASSES),
    ).to(device)
    model.load_state_dict(model_state, strict=True)
    model.eval()
    rows: list[dict[str, object]] = []
    class_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    for split in ("test_far",) if far_only else ("validation", "test_near"):
        targets, predictions, probabilities = _btg_predict(
            model,
            splits[split],
            index,
            split=split,
            device=device,
            seed=seed,
            best_epoch=best_epoch,
            best_macro_f1=best_macro_f1,
        )
        _btg_append_evaluation_rows(
            seed=seed,
            split=split,
            observations=splits[split],
            targets=targets,
            predictions=predictions,
            probabilities=probabilities,
            best_epoch=best_epoch,
            best_macro_f1=best_macro_f1,
            metric_rows=rows,
            class_rows=class_rows,
            prediction_rows=prediction_rows,
        )
        _btg_persist_completed_split(
            seed=seed,
            split=split,
            metric_rows=rows,
            class_rows=class_rows,
            prediction_rows=prediction_rows,
        )
        print(f"BTG evaluate-only seed={seed} split={split}: COMPLETED", flush=True)
    return pd.DataFrame(rows)


def _run_btg_training(
    *,
    prepare_only: bool,
    cache_audit_only: bool = False,
    benchmark_only: bool = False,
    seed: int | None = None,
    evaluate_only: bool = False,
    test_far_only: bool = False,
) -> pd.DataFrame:
    """Train exact seven-class BTG with a reveal-sorted temporal index and dynamic GPU batching."""
    if evaluate_only or test_far_only:
        if seed is None or prepare_only or cache_audit_only or benchmark_only:
            raise DiamError("BTG evaluation mode requires --seed and excludes other modes.")
        return _btg_evaluate_only(seed, far_only=test_far_only)
    if prepare_only:
        return _run_btg_prepare(prepare_only=True)
    if cache_audit_only:
        _btg_verify_targeted_equivalence()
        _btg_graph_cache_audit(load_btg_index())
        return pd.DataFrame()
    if benchmark_only:
        _btg_short_benchmark()
        return pd.DataFrame()

    _btg_verify_targeted_equivalence()
    index = load_btg_index()
    splits = btg_split_observations(index)
    device = resolve_torch_device("auto")
    rows: list[dict[str, object]] = []
    class_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    if seed is not None and seed not in SEEDS:
        raise DiamError(f"BTG seed must be one of {SEEDS}: {seed}")
    training_seeds = SEEDS if seed is None else (seed,)

    print(
        "BTG exact causal seven-class training: exact reveal-sorted incidence index "
        "and dynamic GPU batching enabled.",
        flush=True,
    )

    for seed in training_seeds:
        checkpoint_dir = PROJECT_ROOT / BTG_CHECKPOINT_ROOT
        latest_path = checkpoint_dir / f"seed_{seed}_latest.pt"
        best_path = checkpoint_dir / f"seed_{seed}_best.pt"
        metrics_path = PROJECT_ROOT / BTG_METRICS_PATH
        if latest_path.is_file() and best_path.is_file() and metrics_path.is_file():
            existing_metrics = pd.read_csv(metrics_path)
            if {"seed", "split"}.issubset(existing_metrics.columns):
                recorded = set(
                    existing_metrics.loc[existing_metrics["seed"] == seed, "split"].astype(str)
                )
                if {"validation", "test_near"}.issubset(recorded):
                    latest_state = torch.load(latest_path, map_location="cpu", weights_only=True)
                    best_state = torch.load(best_path, map_location="cpu", weights_only=True)
                    completed_epoch = _btg_checkpoint_int(latest_state, "epoch")
                    completed_position = _btg_checkpoint_int(
                        latest_state, "next_position", default=0
                    )
                    completed_stale = _btg_checkpoint_int(latest_state, "stale_epochs")
                    selected_epoch = _btg_checkpoint_int(latest_state, "best_epoch")
                    if (
                        _btg_checkpoint_int(best_state, "epoch") == selected_epoch
                        and completed_position >= len(splits["train"])
                        and (
                            completed_epoch >= MAX_EPOCHS
                            or completed_stale >= BTG_SIGNIFICANT_PATIENCE
                        )
                    ):
                        print(
                            f"BTG seed={seed}: finalized validation/test_near "
                            "already exist; skipping training.",
                            flush=True,
                        )
                        saved_records: list[dict[str, object]] = [
                            {str(key): value for key, value in record.items()}
                            for record in existing_metrics.loc[
                                (existing_metrics["seed"] == seed)
                                & (existing_metrics["split"].isin(("validation", "test_near")))
                            ].to_dict("records")
                        ]
                        rows.extend(saved_records)
                        continue
        set_global_seed(seed)
        model = GraphSAGEBinaryClassifier(
            input_dim=len(FEATURE_NAMES),
            hidden_dims=[64, 32],
            dropout=0.20,
            edge_chunk_size=EDGE_CHUNK_SIZE,
            output_dim=len(BTG_PRIMARY_CLASSES),
        ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
        )
        train_targets = np.asarray(
            [BTG_CLASS_TO_INDEX[item.label] for item in splits["train"]],
            dtype=np.int64,
        )
        class_counts = np.bincount(train_targets, minlength=len(BTG_PRIMARY_CLASSES)).astype(
            np.float64
        )
        if bool(np.any(class_counts == 0)):
            raise DiamError("BTG training split lost a primary class.")
        class_weights = train_targets.size / (len(BTG_PRIMARY_CLASSES) * class_counts)
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
        )

        checkpoint_dir = PROJECT_ROOT / BTG_CHECKPOINT_ROOT
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = checkpoint_dir / f"seed_{seed}_latest.pt"
        best_path = checkpoint_dir / f"seed_{seed}_best.pt"
        start_epoch = 1
        resume_position = 0
        best_macro_f1 = float("-inf")
        best_epoch = 0
        stale_epochs = 0

        if checkpoint_path.is_file():
            payload: dict[str, object] = torch.load(
                checkpoint_path, map_location=device, weights_only=True
            )
            model_state = payload["model_state"]
            optimizer_state = payload["optimizer_state"]
            if not isinstance(model_state, dict) or not isinstance(optimizer_state, dict):
                raise DiamError("BTG checkpoint state is malformed.")
            model.load_state_dict(model_state)
            optimizer.load_state_dict(optimizer_state)
            start_epoch = _btg_checkpoint_int(payload, "epoch")
            resume_position = _btg_checkpoint_int(payload, "next_position", default=0)
            best_macro_f1 = _btg_checkpoint_float(payload, "best_macro_f1")
            best_epoch = _btg_checkpoint_int(payload, "best_epoch")
            stale_epochs = _btg_checkpoint_int(payload, "stale_epochs")
            if resume_position >= len(splits["train"]):
                start_epoch += 1
                resume_position = 0
            _btg_restore_rng_state(payload)
            print(
                f"BTG seed={seed}: resuming epoch={start_epoch} position={resume_position:,}",
                flush=True,
            )
            if stale_epochs >= BTG_SIGNIFICANT_PATIENCE:
                start_epoch = MAX_EPOCHS + 1
                print(
                    f"BTG seed={seed}: early stopping already satisfied in checkpoint; "
                    "skipping further training and running final evaluation.",
                    flush=True,
                )

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        for epoch in range(start_epoch, MAX_EPOCHS + 1):
            model.train()
            epoch_start = time.perf_counter()
            completed = resume_position if epoch == start_epoch else 0
            epoch_start_position = completed
            running_loss = 0.0
            processed_for_loss = 0
            for batch_number, (
                batch,
                positions,
                _,
                build_seconds,
            ) in enumerate(
                _btg_dynamic_batches(
                    splits["train"],
                    index,
                    start_position=completed,
                ),
                start=1,
            ):
                oversized = batch.message_edge_count > MESSAGE_EDGE_BUDGET
                step_device = torch.device("cpu") if oversized else device
                if oversized:
                    _btg_reserve_graph_memory(
                        int(batch.features.numel() * batch.features.element_size())
                        + int(batch.layer1_edge_index.numel() * 16)
                        + int(batch.layer2_edge_index.numel() * 16)
                        + 512 * 1024**2
                    )
                    if device.type == "cuda":
                        model.to(step_device)
                        criterion.to(step_device)
                        for state in optimizer.state.values():
                            for key, value in state.items():
                                if isinstance(value, torch.Tensor):
                                    state[key] = value.to(step_device)
                        torch.cuda.empty_cache()
                    print(
                        f"BTG exact CPU training fallback: {batch.message_edge_count:,} messages",
                        flush=True,
                    )
                optimizer.zero_grad(set_to_none=True)
                logits = _btg_batch_logits(model, batch, step_device)
                batch_targets = batch.targets.to(step_device)
                loss = criterion(logits, batch_targets)
                if not bool(torch.isfinite(loss).item()):
                    raise DiamError("Non-finite BTG training loss encountered.")
                torch.autograd.backward(loss)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
                optimizer.step()
                if oversized and device.type == "cuda":
                    del logits, batch_targets
                    model.to(device)
                    criterion.to(device)
                    for state in optimizer.state.values():
                        for key, value in state.items():
                            if isinstance(value, torch.Tensor):
                                state[key] = value.to(device)

                completed = positions[-1] + 1
                processed_for_loss += batch.graph_count
                running_loss += float(loss.detach().cpu()) * batch.graph_count

                if batch_number % BTG_CHECKPOINT_BATCH_INTERVAL == 0:
                    _btg_save_latest_checkpoint(
                        checkpoint_path,
                        model=model,
                        optimizer=optimizer,
                        epoch=epoch,
                        next_position=completed,
                        best_macro_f1=best_macro_f1,
                        best_epoch=best_epoch,
                        stale_epochs=stale_epochs,
                    )

                if completed % BTG_PROGRESS_INTERVAL < batch.graph_count or completed == len(
                    splits["train"]
                ):
                    elapsed = time.perf_counter() - epoch_start
                    processed = completed - epoch_start_position
                    rate = processed / max(elapsed, 1e-9)
                    eta = (len(splits["train"]) - completed) / max(rate, 1e-9)
                    gpu_memory = (
                        int(torch.cuda.memory_allocated(device)) if device.type == "cuda" else 0
                    )
                    print(
                        f"BTG seed={seed} epoch={epoch} "
                        f"train={completed:,}/{len(splits['train']):,}; "
                        f"loss={running_loss / max(processed_for_loss, 1):.6f}; "
                        f"obs/s={rate:.3f}; batch={batch.graph_count}; "
                        f"edges={batch.message_edge_count:,}; mode=targeted_exact; "
                        f"batch_graph_build={build_seconds:.3f}s; "
                        f"gpu={gpu_memory / (1024**3):.2f}GiB; "
                        f"eta={eta / 3600.0:.2f}h",
                        flush=True,
                    )

            validation_targets, validation_predictions, _ = _btg_predict(
                model,
                splits["validation"],
                index,
                split="validation",
                device=device,
            )
            validation_macro_f1 = float(
                f1_score(
                    validation_targets,
                    validation_predictions,
                    labels=np.arange(len(BTG_PRIMARY_CLASSES)),
                    average="macro",
                    zero_division=0,
                )
            )
            previous_best = best_macro_f1
            improved = validation_macro_f1 > previous_best + MIN_DELTA
            significant = validation_macro_f1 >= previous_best + BTG_SIGNIFICANT_DELTA

            if improved:
                best_macro_f1 = validation_macro_f1
                best_epoch = epoch
                torch.save(
                    {"model_state": model.state_dict(), "epoch": epoch},
                    best_path,
                )

            if significant:
                stale_epochs = 0
            else:
                stale_epochs += 1

            _btg_save_latest_checkpoint(
                checkpoint_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                next_position=len(splits["train"]),
                best_macro_f1=best_macro_f1,
                best_epoch=best_epoch,
                stale_epochs=stale_epochs,
            )
            print(
                f"BTG seed={seed} epoch={epoch}: "
                f"validation_macro_f1={validation_macro_f1:.6f}; "
                f"best={best_macro_f1:.6f}@{best_epoch}; "
                f"stale={stale_epochs}/{BTG_SIGNIFICANT_PATIENCE}; "
                f"significant_delta={BTG_SIGNIFICANT_DELTA:.4f}",
                flush=True,
            )
            resume_position = 0
            if stale_epochs >= BTG_SIGNIFICANT_PATIENCE:
                break

        if not best_path.is_file():
            raise DiamError("BTG training did not produce a best checkpoint.")
        # Release training-only optimizer state before evaluation.
        del optimizer, criterion
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        best_payload = torch.load(best_path, map_location=device, weights_only=True)
        model.load_state_dict(best_payload["model_state"])

        for split in ("validation", "test_near"):
            targets, predictions, probabilities = _btg_predict(
                model,
                splits[split],
                index,
                split=split,
                device=device,
                seed=seed,
                best_epoch=best_epoch,
                best_macro_f1=best_macro_f1,
            )
            _btg_append_evaluation_rows(
                seed=seed,
                split=split,
                observations=splits[split],
                targets=targets,
                predictions=predictions,
                probabilities=probabilities,
                best_epoch=best_epoch,
                best_macro_f1=best_macro_f1,
                metric_rows=rows,
                class_rows=class_rows,
                prediction_rows=prediction_rows,
            )
            _btg_persist_completed_split(
                seed=seed,
                split=split,
                metric_rows=rows,
                class_rows=class_rows,
                prediction_rows=prediction_rows,
            )
            print(f"BTG seed={seed} split={split}: COMPLETED and saved", flush=True)

    metrics = pd.DataFrame(rows)
    print("BTG EXACT CAUSAL GRAPHSAGE: COMPLETED", flush=True)
    print(
        metrics.groupby("split", as_index=False)["macro_f1"]
        .agg(["mean", "std"])
        .reset_index()
        .to_string(index=False),
        flush=True,
    )
    return metrics


def _run_btg_prepare(*, prepare_only: bool) -> pd.DataFrame:
    """Validate and profile the exact causal BTG seven-class computation graphs."""
    if not prepare_only:
        raise DiamError(
            "BTG training remains intentionally blocked until exact causal ego-graph "
            "sizes are measured with --prepare-only; no truncation or sampling is allowed."
        )
    index = load_btg_index()
    class_to_index = {label: position for position, label in enumerate(BTG_PRIMARY_CLASSES)}
    split_statistics = {
        split: {
            "observations": 0,
            "maximum_ego_nodes": 0,
            "maximum_original_edges": 0,
            "maximum_message_edges": 0,
            "maximum_incident_degree": 0,
            "oversized_singletons": 0,
        }
        for split in BTG_PRIMARY_SPLIT_COUNTS
    }
    maximum_record: tuple[int, int, int, int, int] | None = None
    total = len(index.observations)

    print("BTG exact causal seven-class preparation: starting", flush=True)
    print(f"observations={total:,}", flush=True)
    print(f"classes={class_to_index}", flush=True)

    for position, observation in enumerate(index.observations, start=1):
        nodes, original_edges, message_edges, maximum_degree = _btg_exact_causal_ego_summary(
            observation,
            index,
        )
        stats = split_statistics[observation.split]
        stats["observations"] += 1
        stats["maximum_ego_nodes"] = max(stats["maximum_ego_nodes"], nodes)
        stats["maximum_original_edges"] = max(stats["maximum_original_edges"], original_edges)
        stats["maximum_message_edges"] = max(stats["maximum_message_edges"], message_edges)
        stats["maximum_incident_degree"] = max(stats["maximum_incident_degree"], maximum_degree)
        if message_edges > MESSAGE_EDGE_BUDGET:
            stats["oversized_singletons"] += 1
        candidate_record = (
            message_edges,
            nodes,
            observation.alias,
            observation.observation_time,
            class_to_index[observation.label],
        )
        if maximum_record is None or candidate_record > maximum_record:
            maximum_record = candidate_record

        if position % 25 == 0 or position == total:
            print(
                "BTG exact causal preparation: "
                f"{position:,}/{total:,}; "
                f"current_alias={observation.alias:,}; "
                f"ego_nodes={nodes:,}; message_edges={message_edges:,}",
                flush=True,
            )

    for split, expected in BTG_PRIMARY_SPLIT_COUNTS.items():
        if split_statistics[split]["observations"] != expected:
            raise DiamError(f"BTG prepared split count changed: {split}")

    print()
    print("BTG EXACT CAUSAL PREPARATION: COMPLETED")
    for split in ("train", "validation", "test_near", "test_far"):
        stats = split_statistics[split]
        print(
            f"{split}: observations={stats['observations']:,}, "
            f"maximum_ego_nodes={stats['maximum_ego_nodes']:,}, "
            f"maximum_original_edges={stats['maximum_original_edges']:,}, "
            f"maximum_message_edges={stats['maximum_message_edges']:,}, "
            f"maximum_incident_degree={stats['maximum_incident_degree']:,}, "
            f"oversized_singletons={stats['oversized_singletons']:,}",
            flush=True,
        )
    if maximum_record is not None:
        print(
            "global_maximum: "
            f"message_edges={maximum_record[0]:,}, "
            f"ego_nodes={maximum_record[1]:,}, "
            f"alias={maximum_record[2]:,}, "
            f"observation_block={maximum_record[3]:,}, "
            f"class_index={maximum_record[4]}",
            flush=True,
        )
    print("Training remains blocked until this exact-size gate is reviewed.")
    return pd.DataFrame()


def _model_name(spec: DatasetSpec) -> str:
    return f"diam_{spec.name.value.replace('-', '_')}_exact_causal_graphsage"


def _output_paths(spec: DatasetSpec) -> tuple[Path, Path, Path, Path]:
    stem = f"diam_{spec.name.value.replace('-', '_')}_causal_graphsage"
    return (
        Path(f"results/metrics/{stem}.csv"),
        Path(f"results/metrics/{stem}_efficiency.csv"),
        Path(f"results/predictions/{stem}"),
        Path(f"results/reproducibility/{stem}_manifest.json"),
    )


def _cache_root(
    spec: DatasetSpec,
    *,
    shared_timestamp: bool = False,
) -> Path:
    """Return one deterministic project-relative causal batch cache directory."""
    stem = spec.name.value.replace("-", "_")
    if shared_timestamp:
        if spec.name is not DatasetName.BITCOIN_M:
            raise DiamError("Shared-timestamp caching is restricted to Bitcoin-M.")
        stem = f"{stem}_shared_timestamp"
    return PROJECT_ROOT / "results" / "cache" / f"diam_{stem}_causal_graphsage"


@dataclass(frozen=True, slots=True)
class DiamData:
    """Validated tensors required by the causal experiment."""

    spec: DatasetSpec
    edge_index: torch.Tensor
    edge_time: torch.Tensor
    labels: torch.Tensor
    last_time: torch.Tensor
    cutoffs: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class IncidentEdgeIndex:
    """Exact source/target incidence index for causal ego extraction."""

    source_order: torch.Tensor
    source_offsets: torch.Tensor
    target_order: torch.Tensor
    target_offsets: torch.Tensor


@dataclass(frozen=True, slots=True)
class CausalEgoGraph:
    """One exact per-observation causal ego-graph."""

    features: torch.Tensor
    edge_index: torch.Tensor
    target: torch.Tensor
    center: int
    node_id: int
    observation_time: float

    @property
    def node_count(self) -> int:
        """Return the number of nodes in this ego-graph."""
        return int(self.features.shape[0])

    @property
    def message_edge_count(self) -> int:
        """Return the number of directed message-passing edges."""
        return int(self.edge_index.shape[1])


@dataclass(frozen=True, slots=True)
class CausalBatch:
    """Explicitly typed disconnected batch of causal ego-graphs."""

    features: torch.Tensor
    edge_index: torch.Tensor
    targets: torch.Tensor
    centers: torch.Tensor
    graph_count: int
    message_edge_count: int
    oversized_singleton: bool

    def to(self, device: torch.device) -> CausalBatch:
        """Move batch tensors to a device while preserving metadata."""
        return CausalBatch(
            features=self.features.to(device),
            edge_index=self.edge_index.to(device),
            targets=self.targets.to(device),
            centers=self.centers.to(device),
            graph_count=self.graph_count,
            message_edge_count=self.message_edge_count,
            oversized_singleton=self.oversized_singleton,
        )


@dataclass(frozen=True, slots=True)
class PreparedSplit:
    """Aligned observation metadata for one temporally ordered split."""

    node_ids: np.ndarray
    targets: np.ndarray
    observation_times: np.ndarray


@dataclass(frozen=True, slots=True)
class CachedBatch:
    """Metadata and path for one exact causal batch stored on disk."""

    path: Path
    graph_count: int
    node_count: int
    message_edge_count: int
    oversized_singleton: bool


@dataclass(frozen=True, slots=True)
class StreamingGraphSummary:
    """Streaming graph statistics retained without keeping ego-graphs in RAM."""

    ego_graphs: int
    total_nodes_with_repetition: int
    total_message_edges_with_repetition: int
    maximum_ego_nodes: int
    maximum_ego_message_edges: int


@dataclass(frozen=True, slots=True)
class TrainingResult:
    """Training outcome for one random seed."""

    model: GraphSAGEBinaryClassifier
    device: str
    parameter_count: int
    best_epoch: int
    trained_epochs: int
    best_validation_pr_auc: float
    fit_seconds: float
    peak_gpu_memory_bytes: int


def _load_data(spec: DatasetSpec) -> DiamData:
    """Load and fail closed on any change to the selected audited artifact."""
    path = PROJECT_ROOT / spec.path
    if not path.is_file():
        raise DiamError(f"DIAM dataset is missing: {spec.path}")
    digest = file_sha256(path)
    if digest != spec.sha256:
        raise DiamError(
            f"DIAM {spec.display_name} SHA-256 changed: actual={digest}, expected={spec.sha256}"
        )

    if spec.storage_format == "numpy_npz":
        with np.load(path, allow_pickle=False) as raw_npz:
            keys = set(raw_npz.files)
            if keys != set(spec.expected_keys):
                raise DiamError(
                    f"DIAM {spec.display_name} keys changed: actual={sorted(keys)}, "
                    f"expected={sorted(spec.expected_keys)}"
                )
            edge_index = torch.from_numpy(np.asarray(raw_npz["edge_index"]))
            edge_attr = torch.from_numpy(np.asarray(raw_npz["edge_attr"]))
            labels = torch.from_numpy(np.asarray(raw_npz["y"]))
    elif spec.storage_format == "torch":
        raw = torch.load(path, map_location="cpu", weights_only=False)
        keys = set(raw.keys())
        if keys != set(spec.expected_keys):
            raise DiamError(
                f"DIAM {spec.display_name} keys changed: actual={sorted(keys)}, "
                f"expected={sorted(spec.expected_keys)}"
            )
        edge_index = raw.edge_index
        edge_attr = raw.edge_attr
        labels = raw.y
    else:
        raise DiamError(f"Unsupported DIAM storage format: {spec.storage_format}")

    if tuple(edge_index.shape) != (2, spec.edges):
        raise DiamError(f"Unexpected edge_index shape: {tuple(edge_index.shape)}")
    if tuple(edge_attr.shape) != (spec.edges, spec.edge_attr_columns):
        raise DiamError(f"Unexpected edge_attr shape: {tuple(edge_attr.shape)}")
    if tuple(labels.shape) != (spec.nodes,):
        raise DiamError(f"Unexpected label shape: {tuple(labels.shape)}")
    if edge_index.dtype != torch.int64:
        raise DiamError(f"Unexpected edge_index dtype: {edge_index.dtype}")

    if spec.name is DatasetName.ETHEREUM_S:
        if edge_attr.dtype != torch.float32 or labels.dtype != torch.float32:
            raise DiamError("DIAM Ethereum-S floating tensors must remain float32.")
    else:
        if edge_attr.dtype != torch.float64:
            raise DiamError(f"Unexpected edge_attr dtype: {edge_attr.dtype}")
        if labels.dtype != torch.int64:
            raise DiamError(f"Unexpected label dtype: {labels.dtype}")

    edge_time = edge_attr[:, spec.timestamp_column].contiguous()
    if not torch.isfinite(edge_time).all():
        raise DiamError("DIAM edge timestamps contain non-finite values.")
    actual_range = (float(edge_time.min()), float(edge_time.max()))
    if actual_range != spec.expected_time_range:
        raise DiamError(
            f"DIAM {spec.display_name} timestamp range changed: "
            f"actual={actual_range}, expected={spec.expected_time_range}"
        )

    values, counts = torch.unique(labels.to(torch.int64), return_counts=True)
    actual_counts = {
        int(value): int(count)
        for value, count in zip(values.tolist(), counts.tolist(), strict=True)
    }
    if actual_counts != spec.label_counts:
        raise DiamError(
            f"DIAM label counts changed: actual={actual_counts}, expected={spec.label_counts}"
        )

    last_time = torch.full((spec.nodes,), float("-inf"), dtype=edge_time.dtype)
    for nodes in (edge_index[0], edge_index[1]):
        last_time.scatter_reduce_(0, nodes, edge_time, reduce="amax", include_self=True)

    labeled = (labels == 0) | (labels == 1)
    labeled_times = last_time[labeled]
    if not torch.isfinite(labeled_times).all():
        raise DiamError("At least one labeled node has no incident transaction.")

    q = torch.tensor(QUANTILES, dtype=labeled_times.dtype)
    cutoff_values = torch.quantile(labeled_times, q).tolist()
    cutoffs = tuple(float(value) for value in cutoff_values)
    if not (cutoffs[0] < cutoffs[1] < cutoffs[2]):
        raise DiamError(f"Invalid temporal cutoffs: {cutoffs}")
    if spec.expected_cutoffs is not None and not all(
        abs(actual - expected) <= 1e-6
        for actual, expected in zip(cutoffs, spec.expected_cutoffs, strict=True)
    ):
        raise DiamError(
            f"DIAM {spec.display_name} temporal cutoffs changed: "
            f"actual={cutoffs}, expected={spec.expected_cutoffs}"
        )

    return DiamData(
        spec=spec,
        edge_index=edge_index,
        edge_time=edge_time,
        labels=labels,
        last_time=last_time,
        cutoffs=(cutoffs[0], cutoffs[1], cutoffs[2]),
    )


def _split_masks(data: DiamData) -> dict[str, torch.Tensor]:
    """Assign labeled nodes using last incident transaction time."""
    train_end, validation_end, near_end = data.cutoffs
    labeled = (data.labels == 0) | (data.labels == 1)
    times = data.last_time
    masks = {
        "train": labeled & (times <= train_end),
        "validation": labeled & (times > train_end) & (times <= validation_end),
        "test_near": labeled & (times > validation_end) & (times <= near_end),
        "test_far": labeled & (times > near_end),
    }

    actual = {name: int(mask.sum()) for name, mask in masks.items()}
    if actual != data.spec.split_counts:
        raise DiamError(
            f"DIAM temporal split counts changed: actual={actual}, "
            f"expected={data.spec.split_counts}"
        )

    covered = torch.zeros(data.spec.nodes, dtype=torch.int8)
    for mask in masks.values():
        covered += mask.to(torch.int8)
    if bool((covered[labeled] != 1).any()):
        raise DiamError("Labeled nodes are not partitioned exactly once.")

    for name, mask in masks.items():
        if torch.unique(data.labels[mask]).numel() != 2:
            raise DiamError(f"DIAM split lacks both classes: {name}")
    return masks


def _build_incident_edge_index(data: DiamData) -> IncidentEdgeIndex:
    """Build deterministic source/target CSR-style edge indexes once."""
    source_order = torch.argsort(data.edge_index[0], stable=True)
    target_order = torch.argsort(data.edge_index[1], stable=True)
    source_counts = torch.bincount(data.edge_index[0], minlength=data.spec.nodes)
    target_counts = torch.bincount(data.edge_index[1], minlength=data.spec.nodes)
    source_offsets = torch.zeros(data.spec.nodes + 1, dtype=torch.int64)
    target_offsets = torch.zeros(data.spec.nodes + 1, dtype=torch.int64)
    source_offsets[1:] = torch.cumsum(source_counts, dim=0)
    target_offsets[1:] = torch.cumsum(target_counts, dim=0)
    return IncidentEdgeIndex(
        source_order=source_order,
        source_offsets=source_offsets,
        target_order=target_order,
        target_offsets=target_offsets,
    )


def _incident_edge_ids(
    nodes: torch.Tensor,
    index: IncidentEdgeIndex,
) -> torch.Tensor:
    """Return unique original edge IDs incident to the supplied nodes."""
    parts: list[torch.Tensor] = []
    for node in nodes.tolist():
        source_start = int(index.source_offsets[node])
        source_stop = int(index.source_offsets[node + 1])
        if source_stop > source_start:
            parts.append(index.source_order[source_start:source_stop])
        target_start = int(index.target_offsets[node])
        target_stop = int(index.target_offsets[node + 1])
        if target_stop > target_start:
            parts.append(index.target_order[target_start:target_stop])
    if not parts:
        return torch.empty(0, dtype=torch.int64)
    concatenated = torch.cat(parts)
    ordered, _ = torch.sort(concatenated)
    unique_nodes: torch.Tensor = torch.unique_consecutive(ordered)
    return unique_nodes


def _indexed_causal_ego_subgraph(
    node_id: int,
    cutoff: float,
    data: DiamData,
    index: IncidentEdgeIndex,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Extract the exact causal undirected two-hop ego-graph via incidence indexes."""
    reached = torch.zeros(data.spec.nodes, dtype=torch.bool)
    reached[node_id] = True
    frontier = torch.tensor([node_id], dtype=torch.int64)

    for _ in range(NUM_HOPS):
        candidate_ids = _incident_edge_ids(frontier, index)
        if candidate_ids.numel() == 0:
            break
        eligible_ids = candidate_ids[data.edge_time[candidate_ids] <= cutoff]
        if eligible_ids.numel() == 0:
            break
        endpoints = data.edge_index[:, eligible_ids].reshape(-1)
        next_frontier = torch.unique(endpoints, sorted=True)
        next_frontier = next_frontier[~reached[next_frontier]]
        if next_frontier.numel() == 0:
            break
        reached[next_frontier] = True
        frontier = next_frontier

    subset = torch.nonzero(reached, as_tuple=False).flatten()
    candidate_ids = _incident_edge_ids(subset, index)
    if candidate_ids.numel():
        eligible_ids = candidate_ids[data.edge_time[candidate_ids] <= cutoff]
        if eligible_ids.numel():
            time_order = torch.argsort(data.edge_time[eligible_ids], stable=True)
            eligible_ids = eligible_ids[time_order]
        candidate_edges = data.edge_index[:, eligible_ids]
        induced = reached[candidate_edges[0]] & reached[candidate_edges[1]]
        original_edges = candidate_edges[:, induced]
    else:
        original_edges = torch.empty((2, 0), dtype=torch.int64)

    relabeled = torch.searchsorted(subset, original_edges)
    if relabeled.numel() and not torch.equal(subset[relabeled], original_edges):
        raise DiamError("DIAM ego-graph relabeling failed.")

    center_tensor = torch.searchsorted(subset, torch.tensor(node_id, dtype=subset.dtype))
    center = int(center_tensor)
    if center >= subset.numel() or int(subset[center]) != node_id:
        raise DiamError("DIAM ego-graph central-node mapping changed.")
    return subset, relabeled.contiguous(), center


def _save_batch(batch: CausalBatch, path: Path) -> CachedBatch:
    """Persist one exact causal batch and return its compact metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "features": batch.features,
            "edge_index": batch.edge_index,
            "targets": batch.targets,
            "centers": batch.centers,
            "graph_count": batch.graph_count,
            "message_edge_count": batch.message_edge_count,
            "oversized_singleton": batch.oversized_singleton,
        },
        path.with_suffix(".tmp"),
    )
    path.with_suffix(".tmp").replace(path)
    return CachedBatch(
        path=path,
        graph_count=batch.graph_count,
        node_count=int(batch.features.shape[0]),
        message_edge_count=batch.message_edge_count,
        oversized_singleton=batch.oversized_singleton,
    )


def _load_batch(cached: CachedBatch) -> CausalBatch:
    """Load one exact causal batch from the deterministic disk cache."""
    payload = torch.load(cached.path, map_location="cpu", weights_only=True)
    batch = CausalBatch(
        features=payload["features"],
        edge_index=payload["edge_index"],
        targets=payload["targets"],
        centers=payload["centers"],
        graph_count=int(payload["graph_count"]),
        message_edge_count=int(payload["message_edge_count"]),
        oversized_singleton=bool(payload["oversized_singleton"]),
    )
    if batch.graph_count != cached.graph_count:
        raise DiamError(f"Cached DIAM graph count changed: {cached.path}")
    if int(batch.features.shape[0]) != cached.node_count:
        raise DiamError(f"Cached DIAM node count changed: {cached.path}")
    if batch.message_edge_count != cached.message_edge_count:
        raise DiamError(f"Cached DIAM edge count changed: {cached.path}")
    return batch


def _iter_batches(batches: Iterable[CachedBatch]) -> Iterator[CausalBatch]:
    """Yield one cached causal batch at a time without retaining prior batches."""
    for cached in batches:
        yield _load_batch(cached)


def _merge_graphs(graphs: list[CausalEgoGraph]) -> CausalBatch:
    """Merge ego-graphs into one disconnected, explicitly typed batch."""
    if not graphs:
        raise DiamError("Cannot merge an empty DIAM graph batch.")

    feature_parts: list[torch.Tensor] = []
    edge_parts: list[torch.Tensor] = []
    target_parts: list[torch.Tensor] = []
    centers: list[int] = []
    node_offset = 0
    message_edge_count = 0

    for graph in graphs:
        feature_parts.append(graph.features)
        edge_parts.append(graph.edge_index + node_offset)
        target_parts.append(graph.target)
        centers.append(node_offset + graph.center)
        node_offset += graph.node_count
        message_edge_count += graph.message_edge_count

    return CausalBatch(
        features=torch.cat(feature_parts, dim=0),
        edge_index=torch.cat(edge_parts, dim=1),
        targets=torch.cat(target_parts, dim=0),
        centers=torch.tensor(centers, dtype=torch.int64),
        graph_count=len(graphs),
        message_edge_count=message_edge_count,
        oversized_singleton=(len(graphs) == 1 and message_edge_count > MESSAGE_EDGE_BUDGET),
    )


def _cache_contract(data: DiamData, shared_timestamp: bool) -> dict[str, object]:
    return {
        "version": 1,
        "dataset_sha256": data.spec.sha256,
        "cutoffs": list(data.cutoffs),
        "shared_timestamp": shared_timestamp,
        "features": list(FEATURE_NAMES),
        "hops": NUM_HOPS,
        "message_edge_budget": MESSAGE_EDGE_BUDGET,
    }


def _cache_split_fingerprint(split: PreparedSplit) -> str:
    return _array_fingerprint(split.node_ids, split.targets, split.observation_times)


def _existing_cached_batches(
    data: DiamData,
    masks: dict[str, torch.Tensor],
    *,
    shared_timestamp: bool = False,
) -> (
    tuple[
        dict[str, PreparedSplit],
        dict[str, tuple[CachedBatch, ...]],
    ]
    | None
):
    """Reuse a complete existing cache without rebuilding causal ego-graphs."""
    cache_root = _cache_root(
        data.spec,
        shared_timestamp=shared_timestamp,
    )
    split_names = tuple(masks)
    if not cache_root.is_dir():
        return None

    manifest_path = cache_root / "provenance.json"
    provenance = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
    if provenance is not None and provenance["contract"] != _cache_contract(data, shared_timestamp):
        raise DiamError("DIAM cache configuration changed.")
    prepared: dict[str, PreparedSplit] = {}
    cached: dict[str, tuple[CachedBatch, ...]] = {}
    for split_name in split_names:
        paths = tuple(sorted((cache_root / split_name).glob("batch_*.pt")))
        if not paths:
            return None

        descriptors: list[CachedBatch] = []
        graph_total = 0
        target_parts: list[np.ndarray] = []
        for path in paths:
            expected = (
                provenance["files"].get(path.relative_to(cache_root).as_posix())
                if provenance is not None
                else _audited_fingerprint(path)
            )
            if expected is None or file_sha256(path) != expected:
                raise DiamError(f"DIAM cache fingerprint unavailable or changed: {path}")
            payload = torch.load(path, map_location="cpu", weights_only=True)
            target_parts.append(payload["targets"].numpy().reshape(-1))
            descriptor = CachedBatch(
                path=path,
                graph_count=int(payload["graph_count"]),
                node_count=int(payload["features"].shape[0]),
                message_edge_count=int(payload["message_edge_count"]),
                oversized_singleton=bool(payload["oversized_singleton"]),
            )
            descriptors.append(descriptor)
            graph_total += descriptor.graph_count

        if graph_total != data.spec.split_counts[split_name]:
            return None

        ids_tensor = torch.nonzero(masks[split_name], as_tuple=False).flatten()
        order = torch.argsort(data.last_time[ids_tensor], stable=True)
        ids_tensor = ids_tensor[order]
        ids = ids_tensor.numpy().astype(np.int64, copy=False)
        targets = data.labels[ids_tensor].to(torch.int8).numpy()
        times = data.last_time[ids_tensor].to(torch.float64).numpy()
        prepared[split_name] = PreparedSplit(ids, targets, times)
        if not np.array_equal(np.concatenate(target_parts), targets):
            raise DiamError(f"DIAM cached targets changed: {split_name}")
        if provenance is not None and provenance["splits"].get(split_name) != (
            _cache_split_fingerprint(prepared[split_name])
        ):
            raise DiamError(f"DIAM observation identity changed: {split_name}")
        cached[split_name] = tuple(descriptors)

    if provenance is not None and set(provenance["files"]) != {
        batch.path.relative_to(cache_root).as_posix()
        for batches in cached.values()
        for batch in batches
    }:
        raise DiamError("DIAM cache file coverage changed.")
    if provenance is None:
        print("DIAM: audited legacy cache; original observation binding unavailable.", flush=True)
    print(
        f"DIAM {data.spec.display_name}: reusing "
        f"{'shared-timestamp' if shared_timestamp else 'independent'} "
        "causal batch cache",
        flush=True,
    )
    return prepared, cached


def _prepare_cached_batches(
    data: DiamData,
    masks: dict[str, torch.Tensor],
) -> tuple[
    dict[str, PreparedSplit],
    dict[str, tuple[CachedBatch, ...]],
    dict[str, StreamingGraphSummary],
]:
    """Prepare exact causal batches with optional exact timestamp sharing."""
    cache_root = _cache_root(
        data.spec,
        shared_timestamp=data.spec.name is DatasetName.BITCOIN_M,
    )
    if cache_root.exists() and any(cache_root.glob("**/*.pt")):
        raise DiamError(f"Refusing to overwrite existing DIAM cache: {cache_root}")

    split_by_node = torch.full(
        (data.spec.nodes,),
        -1,
        dtype=torch.int8,
    )
    split_names = tuple(masks)

    for split_index, name in enumerate(split_names):
        split_by_node[masks[name]] = split_index

    labeled_ids = torch.nonzero(
        split_by_node >= 0,
        as_tuple=False,
    ).flatten()

    order = torch.argsort(
        data.last_time[labeled_ids],
        stable=True,
    )
    ordered_ids = labeled_ids[order]

    incident_index = _build_incident_edge_index(data)

    edge_order = torch.argsort(
        data.edge_time,
        stable=True,
    )
    sorted_edges = data.edge_index[:, edge_order]
    sorted_times = data.edge_time[edge_order]

    out_degree = torch.zeros(
        data.spec.nodes,
        dtype=torch.float32,
    )
    in_degree = torch.zeros(
        data.spec.nodes,
        dtype=torch.float32,
    )
    edge_stop = 0

    node_ids: dict[str, list[int]] = {name: [] for name in split_names}
    targets: dict[str, list[int]] = {name: [] for name in split_names}
    observation_times: dict[str, list[float]] = {name: [] for name in split_names}
    cached: dict[str, list[CachedBatch]] = {name: [] for name in split_names}

    pending: dict[str, list[CausalEgoGraph]] = {name: [] for name in split_names}
    pending_edges = {name: 0 for name in split_names}

    graph_count = {name: 0 for name in split_names}
    total_nodes = {name: 0 for name in split_names}
    total_message_edges = {name: 0 for name in split_names}
    maximum_nodes = {name: 0 for name in split_names}
    maximum_message_edges = {name: 0 for name in split_names}

    def save(
        split_name: str,
        batch: CausalBatch,
    ) -> None:
        batch_index = len(cached[split_name])
        batch_path = cache_root / split_name / f"batch_{batch_index:05d}.pt"
        cached[split_name].append(_save_batch(batch, batch_path))

        graph_count[split_name] += batch.graph_count
        total_nodes[split_name] += int(batch.features.shape[0])
        total_message_edges[split_name] += batch.message_edge_count
        maximum_nodes[split_name] = max(
            maximum_nodes[split_name],
            int(batch.features.shape[0]),
        )
        maximum_message_edges[split_name] = max(
            maximum_message_edges[split_name],
            batch.message_edge_count,
        )

    def flush_independent(split_name: str) -> None:
        graphs = pending[split_name]
        if not graphs:
            return

        save(
            split_name,
            _merge_graphs(graphs),
        )

        pending[split_name] = []
        pending_edges[split_name] = 0

    def exact_shared_batch(
        center_ids: torch.Tensor,
        subsets: list[torch.Tensor],
        shared_cutoff: float,
    ) -> CausalBatch:
        if center_ids.numel() == 0 or not subsets:
            raise DiamError("Cannot build an empty shared DIAM batch.")

        concatenated = torch.cat(subsets)
        ordered_subset, _ = torch.sort(concatenated)
        union = torch.unique_consecutive(ordered_subset)

        selected = torch.zeros(
            data.spec.nodes,
            dtype=torch.bool,
        )
        selected[union] = True

        candidate_ids = _incident_edge_ids(
            union,
            incident_index,
        )

        if candidate_ids.numel():
            eligible_ids = candidate_ids[data.edge_time[candidate_ids] <= shared_cutoff]

            if eligible_ids.numel():
                time_order = torch.argsort(
                    data.edge_time[eligible_ids],
                    stable=True,
                )
                eligible_ids = eligible_ids[time_order]

                candidate_edges = data.edge_index[
                    :,
                    eligible_ids,
                ]

                induced = selected[candidate_edges[0]] & selected[candidate_edges[1]]

                original_edges = candidate_edges[
                    :,
                    induced,
                ]
            else:
                original_edges = torch.empty(
                    (2, 0),
                    dtype=torch.int64,
                )
        else:
            original_edges = torch.empty(
                (2, 0),
                dtype=torch.int64,
            )

        local_edges = torch.searchsorted(
            union,
            original_edges,
        )

        if local_edges.numel() and not torch.equal(
            union[local_edges],
            original_edges,
        ):
            raise DiamError("Shared DIAM graph relabeling failed.")

        shared_message_edges = torch.cat(
            (
                local_edges,
                local_edges.flip(0),
            ),
            dim=1,
        ).contiguous()

        centers = torch.searchsorted(
            union,
            center_ids,
        )

        if not torch.equal(
            union[centers],
            center_ids,
        ):
            raise DiamError("Shared DIAM center mapping failed.")

        shared_incident_degree = out_degree[union] + in_degree[union]

        shared_features = torch.stack(
            (
                torch.log1p(out_degree[union]),
                torch.log1p(in_degree[union]),
                torch.log1p(shared_incident_degree),
            ),
            dim=1,
        )

        if not torch.isfinite(shared_features).all():
            raise DiamError("Shared DIAM causal features contain non-finite values.")

        batch_targets = data.labels[center_ids].to(torch.float32)

        return CausalBatch(
            features=shared_features,
            edge_index=shared_message_edges,
            targets=batch_targets,
            centers=centers.to(torch.int64),
            graph_count=int(center_ids.numel()),
            message_edge_count=int(shared_message_edges.shape[1]),
            oversized_singleton=(
                center_ids.numel() == 1 and shared_message_edges.shape[1] > MESSAGE_EDGE_BUDGET
            ),
        )

    def save_shared_group(
        split_name: str,
        center_ids: torch.Tensor,
        subsets: list[torch.Tensor],
        shared_cutoff: float,
    ) -> None:
        """Recursively save exact shared graphs under the edge budget."""
        if center_ids.numel() != len(subsets):
            raise DiamError("Shared DIAM center/subset alignment changed.")

        batch = exact_shared_batch(
            center_ids,
            subsets,
            shared_cutoff,
        )

        if batch.message_edge_count <= MESSAGE_EDGE_BUDGET or center_ids.numel() == 1:
            save(split_name, batch)
            return

        midpoint = int(center_ids.numel()) // 2

        if midpoint <= 0:
            raise DiamError("Shared DIAM batch partitioning failed.")

        save_shared_group(
            split_name,
            center_ids[:midpoint],
            subsets[:midpoint],
            shared_cutoff,
        )
        save_shared_group(
            split_name,
            center_ids[midpoint:],
            subsets[midpoint:],
            shared_cutoff,
        )

    def advance_causal_degrees(observation_cutoff: float) -> None:
        """Advance full-graph causal degree state through one observation time."""
        nonlocal edge_stop
        new_stop = int(
            torch.searchsorted(
                sorted_times,
                torch.tensor(
                    observation_cutoff,
                    dtype=sorted_times.dtype,
                ),
                right=True,
            )
        )
        if new_stop < edge_stop:
            raise DiamError("DIAM causal edge prefix moved backwards.")
        if new_stop == edge_stop:
            return
        new_edges = sorted_edges[:, edge_stop:new_stop]
        increments = torch.ones(
            new_edges.shape[1],
            dtype=torch.float32,
        )
        out_degree.index_add_(0, new_edges[0], increments)
        in_degree.index_add_(0, new_edges[1], increments)
        edge_stop = new_stop

    total = int(ordered_ids.numel())

    if data.spec.name is DatasetName.BITCOIN_M:
        # Bitcoin-M has 259,956 labeled observations but only 1,875 distinct
        # labeled observation times. Observations at the same time therefore
        # share exactly the same causal graph G_{<=t}. The validated
        # optimization below materializes the union of their exact two-hop
        # computation graphs instead of duplicating overlapping nodes/edges.

        position = 0

        while position < total:
            first_node = int(ordered_ids[position])
            cutoff = float(data.last_time[first_node])

            group_stop = position + 1
            while (
                group_stop < total and float(data.last_time[int(ordered_ids[group_stop])]) == cutoff
            ):
                group_stop += 1

            group_ids = ordered_ids[position:group_stop]

            split_indices = split_by_node[group_ids]
            unique_split_indices = torch.unique(split_indices)

            if unique_split_indices.numel() != 1:
                raise DiamError("A shared Bitcoin-M timestamp crossed temporal split boundaries.")

            split_index = int(unique_split_indices[0])
            if split_index < 0:
                raise DiamError("Unassigned Bitcoin-M observation encountered.")

            split = split_names[split_index]

            advance_causal_degrees(cutoff)

            group_subsets: list[torch.Tensor] = []

            for node_tensor in group_ids:
                node_id = int(node_tensor)

                subset, _, center = _indexed_causal_ego_subgraph(
                    node_id,
                    cutoff,
                    data,
                    incident_index,
                )

                expected_center = int(
                    torch.searchsorted(
                        subset,
                        torch.tensor(
                            node_id,
                            dtype=subset.dtype,
                        ),
                    )
                )

                if center != expected_center or int(subset[center]) != node_id:
                    raise DiamError("Bitcoin-M indexed center alignment changed.")

                group_subsets.append(subset)

                node_ids[split].append(node_id)
                targets[split].append(int(data.labels[node_id]))
                observation_times[split].append(cutoff)

            # First partition by the number of centers using a conservative
            # deterministic recursion. The exact shared graph itself decides
            # whether further subdivision is required by MESSAGE_EDGE_BUDGET.
            save_shared_group(
                split,
                group_ids,
                group_subsets,
                cutoff,
            )

            position = group_stop

            if position % 250 == 0 or position == total:
                print(
                    f"DIAM shared causal preparation: {position:,}/{total:,}",
                    flush=True,
                )

    else:
        # Preserve the already frozen Ethereum-S / Ethereum-P preparation
        # semantics exactly.
        for position, node_tensor in enumerate(
            ordered_ids,
            start=1,
        ):
            node_id = int(node_tensor)
            cutoff = float(data.last_time[node_id])

            advance_causal_degrees(cutoff)

            subset, sub_edges, center = _indexed_causal_ego_subgraph(
                node_id,
                cutoff,
                data,
                incident_index,
            )

            incident_degree = out_degree[subset] + in_degree[subset]

            features = torch.stack(
                (
                    torch.log1p(out_degree[subset]),
                    torch.log1p(in_degree[subset]),
                    torch.log1p(incident_degree),
                ),
                dim=1,
            )

            if not torch.isfinite(features).all():
                raise DiamError("DIAM exact causal features contain non-finite values.")

            message_edges = torch.cat(
                (
                    sub_edges,
                    sub_edges.flip(0),
                ),
                dim=1,
            ).contiguous()

            graph = CausalEgoGraph(
                features=features,
                edge_index=message_edges,
                target=data.labels[node_id].to(torch.float32).view(1),
                center=center,
                node_id=node_id,
                observation_time=cutoff,
            )

            split_index = int(split_by_node[node_id])

            if split_index < 0:
                raise DiamError("Unassigned labeled DIAM observation encountered.")

            split = split_names[split_index]

            edge_count = graph.message_edge_count

            if pending[split] and pending_edges[split] + edge_count > MESSAGE_EDGE_BUDGET:
                flush_independent(split)

            pending[split].append(graph)
            pending_edges[split] += edge_count

            if pending_edges[split] >= MESSAGE_EDGE_BUDGET:
                flush_independent(split)

            node_ids[split].append(node_id)
            targets[split].append(int(data.labels[node_id]))
            observation_times[split].append(cutoff)

            if position % 250 == 0 or position == total:
                print(
                    f"DIAM causal preparation: {position:,}/{total:,}",
                    flush=True,
                )

        for split in split_names:
            flush_independent(split)

    prepared: dict[str, PreparedSplit] = {}
    summaries: dict[str, StreamingGraphSummary] = {}
    frozen_batches: dict[
        str,
        tuple[CachedBatch, ...],
    ] = {}

    for name in split_names:
        ids = np.asarray(
            node_ids[name],
            dtype=np.int64,
        )
        y = np.asarray(
            targets[name],
            dtype=np.int8,
        )
        times = np.asarray(
            observation_times[name],
            dtype=np.float64,
        )

        if ids.size != data.spec.split_counts[name]:
            raise DiamError(f"Unexpected prepared DIAM count for {name}.")

        if not np.all(np.diff(times) >= 0.0):
            raise DiamError(f"Prepared DIAM observations are not ordered: {name}.")

        cached_graph_count = sum(batch.graph_count for batch in cached[name])

        if cached_graph_count != ids.size:
            raise DiamError(
                "Cached DIAM graph alignment changed "
                f"for {name}: "
                f"{cached_graph_count:,} != {ids.size:,}."
            )

        prepared[name] = PreparedSplit(
            ids,
            y,
            times,
        )

        frozen_batches[name] = tuple(cached[name])

        summaries[name] = StreamingGraphSummary(
            ego_graphs=graph_count[name],
            total_nodes_with_repetition=(total_nodes[name]),
            total_message_edges_with_repetition=(total_message_edges[name]),
            maximum_ego_nodes=(maximum_nodes[name]),
            maximum_ego_message_edges=(maximum_message_edges[name]),
        )

    provenance = {
        "contract": _cache_contract(data, data.spec.name is DatasetName.BITCOIN_M),
        "splits": {name: _cache_split_fingerprint(value) for name, value in prepared.items()},
        "files": {
            batch.path.relative_to(cache_root).as_posix(): file_sha256(batch.path)
            for batches in frozen_batches.values()
            for batch in batches
        },
    }
    manifest_path = cache_root / "provenance.json"
    temporary = manifest_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(provenance, sort_keys=True, indent=2), encoding="utf-8")
    temporary.replace(manifest_path)
    return prepared, frozen_batches, summaries


def _central_logits(
    model: GraphSAGEBinaryClassifier,
    batch: CausalBatch,
) -> torch.Tensor:
    """Return one logit for the central observation in every graph."""
    logits = model(batch.features, batch.edge_index).reshape(-1)
    selected: torch.Tensor = logits[batch.centers]
    if selected.numel() != batch.graph_count:
        raise DiamError("DIAM batch did not produce one central logit per graph.")
    return selected


def _predict_batches(
    model: GraphSAGEBinaryClassifier,
    batches: Iterable[CachedBatch],
    *,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    """Predict aligned malicious-class probabilities for causal batches."""
    model.eval()
    scores: list[np.ndarray] = []
    start = time.perf_counter()
    with torch.no_grad():
        for batch in _iter_batches(batches):
            device_batch = batch.to(device)
            probabilities = torch.sigmoid(_central_logits(model, device_batch))
            scores.append(probabilities.detach().cpu().numpy())
    elapsed = time.perf_counter() - start
    result = np.concatenate(scores).astype(np.float64, copy=False)
    if not np.isfinite(result).all():
        raise DiamError("Non-finite DIAM scores were produced.")
    return result, elapsed


def _require_independent_training_batches(
    spec: DatasetSpec,
    batches: tuple[CachedBatch, ...],
) -> None:
    """Fail closed if shared graphs are accidentally supplied to training."""
    expected_root = _cache_root(spec).resolve()
    if not batches:
        raise DiamError("DIAM training cache is empty.")
    for batch in batches:
        try:
            batch.path.resolve().relative_to(expected_root)
        except ValueError as exc:
            raise DiamError(
                "DIAM training requires independent ego-graph batches; "
                f"unexpected cache path: {batch.path}"
            ) from exc


def _train(
    model: GraphSAGEBinaryClassifier,
    train_batches: tuple[CachedBatch, ...],
    validation_batches: tuple[CachedBatch, ...],
    validation_targets: np.ndarray,
    *,
    spec: DatasetSpec,
    seed: int,
    device: torch.device,
    model_name: str,
) -> TrainingResult:
    """Train exact causal ego-graphs with validation PR-AUC early stopping."""
    _require_independent_training_batches(spec, train_batches)
    set_global_seed(seed)
    model = model.to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    train_targets = np.concatenate(
        [_load_batch(batch).targets.numpy().reshape(-1) for batch in train_batches]
    ).astype(np.float32, copy=False)
    positives = float(train_targets.sum())
    negatives = float(train_targets.size - positives)
    if positives <= 0.0 or negatives <= 0.0:
        raise DiamError("DIAM training split must contain both classes.")
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(negatives / positives, device=device))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_state: dict[str, torch.Tensor] | None = None
    best_pr_auc = float("-inf")
    best_epoch = 0
    stale_epochs = 0
    trained_epochs = 0
    start = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for batch in _iter_batches(train_batches):
            device_batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = _central_logits(model, device_batch)
            loss = criterion(logits, device_batch.targets.reshape(-1))
            if not torch.isfinite(loss):
                raise DiamError("Non-finite DIAM training loss encountered.")
            torch.autograd.backward(loss)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
            optimizer.step()

        validation_scores, _ = _predict_batches(model, validation_batches, device=device)
        validation_pr_auc = evaluate_scores(
            model_name=model_name,
            seed=seed,
            split="validation",
            evaluation_scope="temporal_all",
            y_true=validation_targets,
            scores=validation_scores,
            threshold=0.5,
            ece_bins=15,
        ).pr_auc
        trained_epochs = epoch
        if validation_pr_auc > best_pr_auc + MIN_DELTA:
            best_pr_auc = validation_pr_auc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1

        if stale_epochs >= PATIENCE:
            break

    fit_seconds = time.perf_counter() - start
    if best_state is None or best_epoch <= 0:
        raise DiamError("DIAM training failed to produce a validation checkpoint.")
    model.load_state_dict(best_state)
    peak_memory = int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    return TrainingResult(
        model=model,
        device=str(device),
        parameter_count=parameter_count,
        best_epoch=best_epoch,
        trained_epochs=trained_epochs,
        best_validation_pr_auc=best_pr_auc,
        fit_seconds=fit_seconds,
        peak_gpu_memory_bytes=peak_memory,
    )


def _evaluate(
    seed: int,
    split: str,
    targets: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    *,
    model_name: str,
) -> MetricRow:
    return evaluate_scores(
        model_name=model_name,
        seed=seed,
        split=split,
        evaluation_scope="temporal_all",
        y_true=targets,
        scores=scores,
        threshold=threshold,
        ece_bins=15,
    )


def _write_predictions(
    seed: int,
    split: str,
    node_ids: np.ndarray,
    targets: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    *,
    predictions_dir: Path,
) -> None:
    directory = PROJECT_ROOT / predictions_dir
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "node_id": node_ids,
            "target": targets,
            "score": scores,
            "prediction": (scores >= threshold).astype(np.int8),
        }
    ).to_csv(directory / f"seed_{seed}_{split}.csv", index=False)


def run(
    dataset: DatasetName = DatasetName.ETHEREUM_S,
    *,
    prepare_only: bool = False,
    cache_audit_only: bool = False,
    benchmark_only: bool = False,
    seed: int | None = None,
    evaluate_only: bool = False,
    test_far_only: bool = False,
) -> pd.DataFrame:
    """Run the exact per-observation causal DIAM GraphSAGE experiment."""
    if dataset is DatasetName.BITCOIN_TEMPORAL_GRAPH:
        return _run_btg_training(
            prepare_only=prepare_only,
            cache_audit_only=cache_audit_only,
            benchmark_only=benchmark_only,
            seed=seed,
            evaluate_only=evaluate_only,
            test_far_only=test_far_only,
        )
    if evaluate_only or test_far_only:
        raise DiamError("BTG evaluation-only modes require bitcoin-temporal-graph.")
    if seed is not None:
        raise DiamError("--seed is only valid for bitcoin-temporal-graph.")
    spec = DATASETS[dataset]
    model_name = _model_name(spec)
    metrics_rel, efficiency_rel, predictions_rel, manifest_rel = _output_paths(spec)

    data = _load_data(spec)
    masks = _split_masks(data)
    train_end, validation_end, near_end = data.cutoffs
    shared_cache = spec.name is DatasetName.BITCOIN_M
    existing_cache = _existing_cached_batches(
        data,
        masks,
        shared_timestamp=shared_cache,
    )
    if existing_cache is None:
        prepared, batches, graph_summaries = _prepare_cached_batches(data, masks)
    else:
        prepared, batches = existing_cache
        graph_summaries = None

    train_batches = batches["train"]
    if spec.name is DatasetName.BITCOIN_M and not prepare_only:
        independent_cache = _existing_cached_batches(
            data,
            masks,
            shared_timestamp=False,
        )
        if independent_cache is None:
            raise DiamError(
                "Bitcoin-M training requires the existing independent causal cache "
                "to preserve dropout and optimizer-step semantics."
            )
        independent_prepared, independent_batches = independent_cache
        if not np.array_equal(
            independent_prepared["train"].node_ids,
            prepared["train"].node_ids,
        ) or not np.array_equal(
            independent_prepared["train"].targets,
            prepared["train"].targets,
        ):
            raise DiamError("Bitcoin-M independent/shared training observation alignment changed.")
        train_batches = independent_batches["train"]

    if prepare_only:
        print()
        print(f"DIAM {spec.display_name} EXACT CAUSAL PREPARATION: COMPLETED")
        for split_name in ("train", "validation", "test_near", "test_far"):
            split_batches = batches[split_name]
            split_data = prepared[split_name]
            print(
                f"{split_name}: "
                f"observations={split_data.targets.size:,}, "
                f"batches={len(split_batches):,}, "
                f"cached_nodes={sum(batch.node_count for batch in split_batches):,}, "
                f"cached_message_edges="
                f"{sum(batch.message_edge_count for batch in split_batches):,}, "
                f"maximum_batch_nodes="
                f"{max(batch.node_count for batch in split_batches):,}, "
                f"maximum_batch_message_edges="
                f"{max(batch.message_edge_count for batch in split_batches):,}, "
                f"oversized_singletons="
                f"{sum(int(batch.oversized_singleton) for batch in split_batches):,}",
                flush=True,
            )
        print()
        print("Training skipped by --prepare-only.")
        return pd.DataFrame()

    device = resolve_torch_device("auto")
    metric_rows: list[MetricRow] = []
    efficiency_rows: list[dict[str, object]] = []

    for seed in SEEDS:
        print(f"DIAM {spec.display_name} seed={seed}: training", flush=True)
        set_global_seed(seed)
        model = GraphSAGEBinaryClassifier(
            input_dim=len(FEATURE_NAMES),
            hidden_dims=[64, 32],
            dropout=0.20,
            edge_chunk_size=EDGE_CHUNK_SIZE,
        )
        training = _train(
            model,
            train_batches,
            batches["validation"],
            prepared["validation"].targets,
            spec=spec,
            seed=seed,
            device=device,
            model_name=model_name,
        )

        scores: dict[str, np.ndarray] = {}
        timings: dict[str, float] = {}
        for split in ("validation", "test_near", "test_far"):
            split_scores, elapsed = _predict_batches(training.model, batches[split], device=device)
            if split_scores.shape != prepared[split].targets.shape:
                raise DiamError(f"DIAM score alignment changed for {split}.")
            scores[split] = split_scores
            timings[split] = elapsed

        threshold = select_threshold(
            prepared["validation"].targets,
            scores["validation"],
        )
        for split in ("validation", "test_near", "test_far"):
            split_data = prepared[split]
            metric_rows.append(
                _evaluate(
                    seed,
                    split,
                    split_data.targets,
                    scores[split],
                    threshold,
                    model_name=model_name,
                )
            )
            _write_predictions(
                seed,
                split,
                split_data.node_ids,
                split_data.targets,
                scores[split],
                threshold,
                predictions_dir=predictions_rel,
            )

        efficiency_rows.append(
            {
                "model": model_name,
                "seed": seed,
                "device": training.device,
                "parameter_count": training.parameter_count,
                "best_epoch": training.best_epoch,
                "trained_epochs": training.trained_epochs,
                "best_validation_pr_auc": training.best_validation_pr_auc,
                "fit_seconds": training.fit_seconds,
                "validation_inference_seconds": timings["validation"],
                "test_near_inference_seconds": timings["test_near"],
                "test_far_inference_seconds": timings["test_far"],
                "train_batches": len(train_batches),
                "validation_batches": len(batches["validation"]),
                "test_near_batches": len(batches["test_near"]),
                "test_far_batches": len(batches["test_far"]),
                "oversized_singleton_batches": sum(
                    int(batch.oversized_singleton)
                    for split_batches in batches.values()
                    for batch in split_batches
                ),
                "peak_gpu_memory_bytes": training.peak_gpu_memory_bytes,
            }
        )
        print(
            f"DIAM {spec.display_name} seed={seed}: "
            f"best_epoch={training.best_epoch}, "
            f"validation_pr_auc={training.best_validation_pr_auc:.6f}",
            flush=True,
        )

    metrics = pd.DataFrame([asdict(row) for row in metric_rows])
    efficiency = pd.DataFrame(efficiency_rows)
    metrics_path = PROJECT_ROOT / metrics_rel
    efficiency_path = PROJECT_ROOT / efficiency_rel
    manifest_path = PROJECT_ROOT / manifest_rel
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    efficiency_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(metrics_path, index=False)
    efficiency.to_csv(efficiency_path, index=False)

    split_summary = {
        name: {
            "count": int(split.targets.size),
            "benign": int((split.targets == 0).sum()),
            "illicit": int((split.targets == 1).sum()),
            "illicit_fraction": float(split.targets.mean()),
            "minimum_observation_time": float(split.observation_times.min()),
            "maximum_observation_time": float(split.observation_times.max()),
            "prepared_batches": len(batches[name]),
        }
        for name, split in prepared.items()
    }
    graph_summary: dict[str, dict[str, object]] = {}
    if graph_summaries is None:
        for name, split_batches in batches.items():
            summary: dict[str, object] = {
                "ego_graphs": sum(batch.graph_count for batch in split_batches),
                "total_nodes_with_repetition": sum(batch.node_count for batch in split_batches),
                "total_message_edges_with_repetition": sum(
                    batch.message_edge_count for batch in split_batches
                ),
                "maximum_cached_batch_nodes": max(batch.node_count for batch in split_batches),
                "maximum_cached_batch_message_edges": max(
                    batch.message_edge_count for batch in split_batches
                ),
                "summary_source": "validated_existing_batch_cache",
            }
            graph_summary[name] = summary
    else:
        graph_summary = {name: asdict(summary) for name, summary in graph_summaries.items()}

    manifest = {
        "name": model_name,
        "dataset": {
            "name": spec.display_name,
            "path": spec.path.as_posix(),
            "sha256": spec.sha256,
            "nodes": spec.nodes,
            "edges": spec.edges,
            "labels": spec.label_counts,
            "storage_format": spec.storage_format,
            "edge_attr_columns": spec.edge_attr_columns,
            "timestamp_column": spec.timestamp_column,
        },
        "temporal_protocol": {
            "timestamp_semantics": spec.timestamp_semantics,
            "observation_time": "maximum_incident_edge_timestamp",
            "split_quantiles": {
                "train_end": QUANTILES[0],
                "validation_end": QUANTILES[1],
                "test_near_end": QUANTILES[2],
            },
            "effective_cutoffs": {
                "train_end": train_end,
                "validation_end": validation_end,
                "test_near_end": near_end,
            },
            "split_summary": split_summary,
            "prediction_graph_cutoff": "exact_per_observation_time",
            "future_edge_policy": "exclude_before_feature_and_topology_construction",
            "calendar_interpretation": spec.calendar_interpretation,
        },
        "features": {
            "source": "exact_causally_censored_directed_edge_index",
            "names": FEATURE_NAMES,
            "precomputed_X_used": False,
            "edge_timestamp_used_as_predictor": False,
            "edge_amount_used": False,
            "degree_scope": "full_causal_graph_before_ego_subgraph_selection",
        },
        "graph": {
            "ego_hops": NUM_HOPS,
            "ego_graph_cutoff": "node_specific_observation_time",
            "reverse_edges_for_message_passing": True,
            "self_loops_added_explicitly": False,
            "ego_graphs_batched_as_disconnected_components": True,
            "message_edge_budget": MESSAGE_EDGE_BUDGET,
            "edge_chunk_size": EDGE_CHUNK_SIZE,
            "message_aggregation": "exact_chunked_mean",
            "batch_storage": "deterministic_disk_cache",
            "training_cache_root": _cache_root(spec).relative_to(PROJECT_ROOT).as_posix(),
            "evaluation_cache_root": _cache_root(
                spec,
                shared_timestamp=spec.name is DatasetName.BITCOIN_M,
            )
            .relative_to(PROJECT_ROOT)
            .as_posix(),
            "bitcoin_m_training_cache_policy": (
                "independent_ego_graphs_preserve_dropout_and_optimizer_steps"
                if spec.name is DatasetName.BITCOIN_M
                else "standard_independent_ego_graphs"
            ),
            "bitcoin_m_evaluation_cache_policy": (
                "shared_timestamp_exact_eval_only"
                if spec.name is DatasetName.BITCOIN_M
                else "standard_independent_ego_graphs"
            ),
            "oversized_singleton_policy": "allow_only_when_one_ego_graph_exceeds_budget",
            "oversized_singleton_batches_by_split": {
                name: sum(int(batch.oversized_singleton) for batch in split_batches)
                for name, split_batches in batches.items()
            },
            "graph_summary": graph_summary,
        },
        "model": {
            "type": "GraphSAGEBinaryClassifier",
            "hidden_dims": [64, 32],
            "dropout": 0.20,
            "aggregation": "mean",
            "loss": "weighted_bce",
            "optimizer": "adamw",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "min_delta": MIN_DELTA,
            "gradient_clip_norm": GRADIENT_CLIP_NORM,
        },
        "evaluation": {
            "primary_metric": "pr_auc",
            "threshold_selection": "validation_maximum_malicious_class_f1",
            "ece_bins": 15,
            "seeds": SEEDS,
        },
        "outputs": {
            "metrics": metrics_rel.as_posix(),
            "efficiency": efficiency_rel.as_posix(),
            "predictions": predictions_rel.as_posix(),
        },
    }
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print(f"DIAM {spec.display_name.upper()} EXACT CAUSAL GRAPHSAGE: COMPLETED")
    metric_summary = (
        metrics.groupby("split", as_index=False)["pr_auc"].agg(["mean", "std"]).reset_index()
    )
    print(metric_summary.to_string(index=False))
    return metrics


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Train or prepare exact causal DIAM/BTG GraphSAGE experiments."
    )
    parser.add_argument(
        "--dataset",
        choices=[item.value for item in DatasetName],
        default=DatasetName.ETHEREUM_S.value,
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Build/validate DIAM caches or run the exact BTG causal-size gate without training.",
    )
    parser.add_argument(
        "--cache-audit-only",
        action="store_true",
        help="Measure exact BTG compact graph-cache storage without writing cache artifacts.",
    )
    parser.add_argument(
        "--benchmark-only",
        action="store_true",
        help="Benchmark four representative exact BTG graph builds without writing artifacts.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        choices=SEEDS,
        default=None,
        help="Run or finalize one frozen BTG seed instead of all seeds.",
    )
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Evaluate the selected best BTG checkpoint without training.",
    )
    parser.add_argument(
        "--test-far-only",
        action="store_true",
        help="Run only resumable BTG test_far for --seed, without training.",
    )
    args = parser.parse_args()
    exclusive_modes = sum(
        (
            args.prepare_only,
            args.cache_audit_only,
            args.benchmark_only,
            args.evaluate_only,
            args.test_far_only,
        )
    )
    if exclusive_modes > 1:
        parser.error(
            "Preparation, benchmark, evaluate-only, and test-far-only modes are mutually exclusive."
        )
    run(
        DatasetName(args.dataset),
        prepare_only=args.prepare_only,
        cache_audit_only=args.cache_audit_only,
        benchmark_only=args.benchmark_only,
        seed=args.seed,
        evaluate_only=args.evaluate_only,
        test_far_only=args.test_far_only,
    )


if __name__ == "__main__":
    main()
