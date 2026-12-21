"""Censored degree features for degree-only baselines (pure NumPy, no torch).

For a target v observed at cutoff tau, an edge is eligible when its time is
<= tau. Following the GraphSAGE message policy used in diam.py (original edges
plus their reverses), the message multiset M(v) contains one entry per eligible
incident edge endpoint: the destination of each eligible out-edge and the source
of each eligible in-edge. A self-loop therefore contributes v twice, exactly as
in ``torch.cat((edges, edges.flip(0)), dim=1)``.

Feature blocks
--------------
node (3):  log1p(out), log1p(in), log1p(out + in) of v at tau  -- identical to
           the GraphSAGE inputs.
hop1 (6):  multiplicity-weighted mean of the three node features over M(v)
           (the exact first-layer GraphSAGE neighbor aggregate of the inputs),
           max log1p(total degree) over M(v), log1p(|unique neighbors|) and the
           share of messages that come from repeated (parallel) neighbors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NODE_FEATURES: tuple[str, ...] = ("log1p_out", "log1p_in", "log1p_total")
HOP1_FEATURES: tuple[str, ...] = (
    "hop1_mean_log1p_out",
    "hop1_mean_log1p_in",
    "hop1_mean_log1p_total",
    "hop1_max_log1p_total",
    "hop1_log1p_unique_neighbors",
    "hop1_parallel_message_share",
)


@dataclass(frozen=True, slots=True)
class CensoredGraph:
    """Sorted incidence structures for exact degree queries at any cutoff."""

    node_count: int
    unique_times: np.ndarray  # sorted distinct edge times
    out_keys: np.ndarray  # sorted src * T + time_rank
    in_keys: np.ndarray  # sorted dst * T + time_rank
    # Incidence CSR for message multisets, ordered by (node, time).
    inc_offsets: np.ndarray  # length node_count + 1
    inc_rank: np.ndarray  # time rank of each incidence
    inc_neighbor: np.ndarray  # other endpoint of each incidence

    @property
    def time_levels(self) -> int:
        return int(self.unique_times.size)


def build_censored_graph(
    src: np.ndarray, dst: np.ndarray, time: np.ndarray, node_count: int
) -> CensoredGraph:
    """Precompute everything needed for exact censored queries.

    Memory: about 6 int64 arrays of length E plus 3 of length 2E.
    """
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    unique_times, rank = np.unique(np.asarray(time), return_inverse=True)
    rank = rank.astype(np.int64)
    levels = np.int64(unique_times.size)
    if node_count * int(levels) >= np.iinfo(np.int64).max // 2:
        raise OverflowError("node_count * distinct_times does not fit in int64 keys.")

    out_keys = np.sort(src * levels + rank)
    in_keys = np.sort(dst * levels + rank)

    inc_node = np.concatenate((src, dst))
    inc_neighbor = np.concatenate((dst, src))
    inc_rank = np.concatenate((rank, rank))
    order = np.lexsort((inc_rank, inc_node))
    inc_node = inc_node[order]
    counts = np.bincount(inc_node, minlength=node_count)
    offsets = np.zeros(node_count + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    return CensoredGraph(
        node_count=node_count,
        unique_times=unique_times,
        out_keys=out_keys,
        in_keys=in_keys,
        inc_offsets=offsets,
        inc_rank=inc_rank[order],
        inc_neighbor=inc_neighbor[order],
    )


def cutoff_rank(graph: CensoredGraph, cutoffs: np.ndarray) -> np.ndarray:
    """Number of distinct edge times <= each cutoff."""
    return np.searchsorted(graph.unique_times, np.asarray(cutoffs), side="right").astype(np.int64)


def degrees_at(
    graph: CensoredGraph, nodes: np.ndarray, ranks: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact out/in degree of each node counting edges with time rank < rank."""
    nodes = np.asarray(nodes, dtype=np.int64)
    levels = np.int64(graph.time_levels)
    base = nodes * levels
    out_degree = np.searchsorted(graph.out_keys, base + ranks, side="left") - np.searchsorted(
        graph.out_keys, base, side="left"
    )
    in_degree = np.searchsorted(graph.in_keys, base + ranks, side="left") - np.searchsorted(
        graph.in_keys, base, side="left"
    )
    return out_degree.astype(np.float64), in_degree.astype(np.float64)


def _node_block(out_degree: np.ndarray, in_degree: np.ndarray) -> np.ndarray:
    return np.column_stack(
        (np.log1p(out_degree), np.log1p(in_degree), np.log1p(out_degree + in_degree))
    )


def target_features(
    graph: CensoredGraph,
    targets: np.ndarray,
    cutoffs: np.ndarray,
    *,
    max_pairs_per_chunk: int = 20_000_000,
) -> np.ndarray:
    """Return node + hop1 features (shape [n, 9]) for each (target, cutoff)."""
    targets = np.asarray(targets, dtype=np.int64)
    ranks = cutoff_rank(graph, cutoffs)
    result = np.zeros((targets.size, len(NODE_FEATURES) + len(HOP1_FEATURES)), dtype=np.float64)

    out_degree, in_degree = degrees_at(graph, targets, ranks)
    result[:, :3] = _node_block(out_degree, in_degree)

    starts = graph.inc_offsets[targets]
    stops = graph.inc_offsets[targets + 1]
    sizes = stops - starts

    position = 0
    while position < targets.size:
        # Grow a chunk until its incidence count reaches the budget (always >= 1 target).
        cumulative = np.cumsum(sizes[position:])
        end = position + int(np.searchsorted(cumulative, max_pairs_per_chunk, side="right"))
        end = max(end, position + 1)
        chunk = slice(position, end)
        _hop1_chunk(graph, starts[chunk], sizes[chunk], ranks[chunk], result[chunk, 3:])
        position = end
    return result


def _hop1_chunk(
    graph: CensoredGraph,
    starts: np.ndarray,
    sizes: np.ndarray,
    ranks: np.ndarray,
    out: np.ndarray,
) -> None:
    total = int(sizes.sum())
    if total == 0:
        return
    owner = np.repeat(np.arange(starts.size, dtype=np.int64), sizes)
    within = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    positions = np.repeat(starts, sizes) + within
    eligible = graph.inc_rank[positions] < ranks[owner]
    owner = owner[eligible]
    neighbor = graph.inc_neighbor[positions[eligible]]
    if owner.size == 0:
        return

    n_out, n_in = degrees_at(graph, neighbor, ranks[owner])
    features = _node_block(n_out, n_in)
    messages = np.bincount(owner, minlength=starts.size).astype(np.float64)
    safe = np.maximum(messages, 1.0)
    for column in range(3):
        out[:, column] = (
            np.bincount(owner, weights=features[:, column], minlength=starts.size) / safe
        )

    maxima = np.full(starts.size, 0.0)
    np.maximum.at(maxima, owner, features[:, 2])
    out[:, 3] = maxima

    pair_order = np.lexsort((neighbor, owner))
    owner_sorted = owner[pair_order]
    neighbor_sorted = neighbor[pair_order]
    first = np.ones(owner_sorted.size, dtype=bool)
    first[1:] = (owner_sorted[1:] != owner_sorted[:-1]) | (
        neighbor_sorted[1:] != neighbor_sorted[:-1]
    )
    unique_counts = np.bincount(owner_sorted[first], minlength=starts.size).astype(np.float64)
    out[:, 4] = np.log1p(unique_counts)
    out[:, 5] = np.where(messages > 0, 1.0 - unique_counts / safe, 0.0)


class HopAccumulator:
    """Streams one target's message multiset in chunks (for huge BTG hubs)."""

    def __init__(self) -> None:
        self.messages = 0.0
        self.sums = np.zeros(3, dtype=np.float64)
        self.maximum = 0.0
        self._unique: np.ndarray = np.empty(0, dtype=np.int64)

    def add(
        self,
        unique_neighbors: np.ndarray,
        multiplicity: np.ndarray,
        out_degree: np.ndarray,
        in_degree: np.ndarray,
    ) -> None:
        """Add a chunk: unique neighbor IDs with their message multiplicities."""
        if unique_neighbors.size == 0:
            return
        weights = multiplicity.astype(np.float64)
        block = _node_block(out_degree.astype(np.float64), in_degree.astype(np.float64))
        self.messages += float(weights.sum())
        self.sums += (block * weights[:, None]).sum(axis=0)
        self.maximum = max(self.maximum, float(block[:, 2].max()))
        self._unique = np.union1d(self._unique, unique_neighbors.astype(np.int64))

    def features(self) -> np.ndarray:
        if self.messages == 0:
            return np.zeros(len(HOP1_FEATURES), dtype=np.float64)
        unique = float(self._unique.size)
        mean = self.sums / self.messages
        return np.array(
            [
                mean[0],
                mean[1],
                mean[2],
                self.maximum,
                np.log1p(unique),
                1.0 - unique / self.messages,
            ]
        )
