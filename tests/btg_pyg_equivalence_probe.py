"""CPU-only, read-only GraphSAGE/PyG equivalence gate; no BTG dataset or checkpoint access."""

from __future__ import annotations

import argparse

import numpy as np
import torch

from src.models.graphsage import GraphSAGEBinaryClassifier


def targeted_edges(edges: torch.Tensor, roots: torch.Tensor) -> torch.Tensor:
    # Root positions are in the order of `roots`; retain duplicates and edge ordering.
    lookup = {int(node): i for i, node in enumerate(roots.tolist())}
    selected = [(int(s), lookup[int(t)]) for s, t in edges.T.tolist() if int(t) in lookup]
    if not selected:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(selected, dtype=torch.long).T.contiguous()


def run(cases: int, atol: float, rtol: float) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(20261024)
    rng = np.random.default_rng(20261024)
    max_diff = 0.0
    comparisons = 0
    for case in range(cases):
        n = int(rng.integers(2, 75))
        count = int(rng.integers(0, 550))
        if case % 11 == 0:
            count = 0
        src = rng.integers(0, n, size=count, dtype=np.int64)
        dst = rng.integers(0, n, size=count, dtype=np.int64)
        if count >= 4 and case % 3 == 0:
            src[1:4], dst[1:4] = src[0], dst[0]
        edges = torch.from_numpy(np.stack([src, dst]))
        x = torch.randn(n, 3)
        center = int(rng.integers(0, n))
        first = sorted({center} | {int(s) for s, t in zip(src, dst, strict=True) if t == center})
        roots = torch.tensor(first, dtype=torch.long)
        e1 = targeted_edges(edges, roots)
        e2 = targeted_edges(edges, torch.tensor([center], dtype=torch.long))
        remap = {v: i for i, v in enumerate(first)}
        if e2.shape[1]:
            e2[0] = torch.tensor([remap[int(v)] for v in e2[0].tolist()], dtype=torch.long)
        center_pos = torch.tensor([remap[center]], dtype=torch.long)
        model = GraphSAGEBinaryClassifier(3, (64, 32), 0.0, edge_chunk_size=None, output_dim=7)
        model.eval()
        with torch.no_grad():
            full = model(x, edges)[center : center + 1]
            for chunk in (1, 7, 50, 500):
                model.edge_chunk_size = chunk
                targeted = model.forward_targeted_two_layer(x, e1, roots, e2, center_pos)
                diff = float((full - targeted).abs().max())
                max_diff = max(max_diff, diff)
                if not torch.allclose(full, targeted, rtol=rtol, atol=atol):
                    raise AssertionError(
                        f"FAIL case={case}, chunk={chunk}, edges={count}, max_abs_diff={diff}"
                    )
                comparisons += 1
    print(f"PyG SAGEConv full-graph vs targeted two-layer: PASS ({cases} cases x 4 chunk sizes)")
    print(f"Maximum absolute logit difference: {max_diff:.9g}; rtol={rtol}; atol={atol}")
    print(f"Comparisons: {comparisons}; directed duplicate edges, self-loops, empty edges tested")
    print("Training: NONE; GPU: NONE; BTG files/checkpoints modified: NONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=int, default=100)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-5)
    args = parser.parse_args()
    run(args.cases, args.atol, args.rtol)
