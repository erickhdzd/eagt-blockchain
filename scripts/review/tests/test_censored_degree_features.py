"""Brute-force check of the censored degree features (no data files, no writes).

Run from the project root:  python -m pytest scripts/review/tests -q
"""

import numpy as np

from scripts.review.censored_degree_features import (
    HopAccumulator,
    build_censored_graph,
    cutoff_rank,
    degrees_at,
    target_features,
)


def _brute(src: np.ndarray, dst: np.ndarray, t: np.ndarray, v: int, tau: float) -> np.ndarray:
    eligible = t <= tau
    out_degree = np.sum((src == v) & eligible)
    in_degree = np.sum((dst == v) & eligible)
    node = [np.log1p(out_degree), np.log1p(in_degree), np.log1p(out_degree + in_degree)]
    neighbors = list(dst[(src == v) & eligible]) + list(src[(dst == v) & eligible])
    if not neighbors:
        return np.array(node + [0.0] * 6)
    rows = []
    for u in neighbors:
        o = np.sum((src == u) & eligible)
        i = np.sum((dst == u) & eligible)
        rows.append([np.log1p(o), np.log1p(i), np.log1p(o + i)])
    block = np.array(rows)
    unique = len(set(neighbors))
    return np.array(
        node
        + list(block.mean(0))
        + [block[:, 2].max(), np.log1p(unique), 1 - unique / len(neighbors)]
    )


def test_features_match_brute_force() -> None:
    rng = np.random.default_rng(0)
    for _ in range(30):
        n = int(rng.integers(2, 15))
        edges = int(rng.integers(1, 60))
        src = rng.integers(0, n, edges)  # self-loops and parallel edges included
        dst = rng.integers(0, n, edges)
        t = rng.choice(rng.random(6) * 10, edges)  # tied timestamps
        graph = build_censored_graph(src, dst, t, n)
        targets = rng.integers(0, n, 25)
        cutoffs = rng.choice(np.r_[t, rng.random(5) * 12, -1.0], 25)
        got = target_features(graph, targets, cutoffs, max_pairs_per_chunk=int(rng.integers(1, 40)))
        expected = np.array(
            [_brute(src, dst, t, int(v), float(c)) for v, c in zip(targets, cutoffs, strict=True)]
        )
        assert np.allclose(got, expected)

        for v, c in zip(targets[:5], cutoffs[:5], strict=True):
            eligible = t <= c
            messages = np.r_[dst[(src == v) & eligible], src[(dst == v) & eligible]]
            accumulator = HopAccumulator()
            for part in np.array_split(messages, max(1, len(messages) // 3)):
                if part.size == 0:
                    continue
                unique, multiplicity = np.unique(part, return_counts=True)
                o, i = degrees_at(graph, unique, cutoff_rank(graph, np.full(unique.size, c)))
                accumulator.add(unique, multiplicity, o, i)
            assert np.allclose(accumulator.features(), _brute(src, dst, t, int(v), float(c))[3:])
