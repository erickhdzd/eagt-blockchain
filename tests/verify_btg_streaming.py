from pathlib import Path

import numpy as np
import torch

# GraphSAGE initializes the canonical PyG compatibility shim.
from src.models.graphsage import GraphSAGEBinaryClassifier
from src.training import diam

p = Path("src/training/diam.py")
s = p.read_text(encoding="utf-8")
old = """        if not bool(np.all(positions < len(first))) or not bool(
            np.all(first[positions] == neighbors)
        ):
"""
new = """        if not bool(np.all(positions < len(first))):
            raise DiamError("BTG first-hop frontier changed during inference.")
        if not bool(np.all(first[positions] == neighbors)):
"""
if old in s:
    raise SystemExit(
        "diam.py requires the previously identified frontier fix; "
        "verifier will not modify production code."
    )
elif new in s:
    print("Frontier lookup already fixed.")
else:
    raise SystemExit("Unexpected diam.py layout; no changes made.")

# Tiny but nontrivial causal incidence index; duplicate edges and self loops.
raw = [
    (0, 1, 1),
    (0, 1, 1),
    (1, 2, 2),
    (2, 3, 3),
    (3, 4, 5),
    (0, 4, 6),
    (1, 1, 2),
    (2, 4, 4),
    (0, 2, 4),
    (4, 4, 7),
]
edges = np.array(raw, dtype=diam.BTG_EDGE_DTYPE)
N = 5
inc = []
for eid, (a, b, t) in enumerate(raw):
    inc.append((a, t, eid, b, 1))
    inc.append((b, t, eid, a, 0))
inc.sort(key=lambda r: (r[0], r[1], r[2], r[4]))
offsets = np.zeros(N + 1, dtype=np.uint64)
for a, *_ in inc:
    offsets[a + 1] += 1
offsets = np.cumsum(offsets, dtype=np.uint64)
prefix = []
for alias in range(N):
    running = 0
    for a, _t, _eid, _b, out in inc:
        if a == alias:
            running += out
            prefix.append(running)
# Synthetic in-memory arrays are intentionally not np.memmap.

idx = diam.BtgIndex(
    edges=edges,
    offsets=offsets,
    edge_ids=np.array([r[2] for r in inc], dtype=np.uint32),
    incidence_reveal=np.array([r[1] for r in inc], dtype=np.uint32),
    sorted_edge_ids=np.array([r[2] for r in inc], dtype=np.uint32),
    sorted_reveal=np.array([r[1] for r in inc], dtype=np.uint32),
    sorted_out_prefix=np.array(prefix, dtype=np.uint32),
    sorted_neighbor=np.array([r[3] for r in inc], dtype=np.uint32),
    observations=(),
)
model = GraphSAGEBinaryClassifier(3, (64, 32), 0.0, edge_chunk_size=None, output_dim=7).cpu().eval()
max_diff = 0.0
with torch.inference_mode():
    for alias in range(N):
        for cutoff in (0, 1, 2, 3, 4, 5, 6, 7):
            obs = diam.BtgObservation(alias, cutoff, "BET", "test_far")
            g = diam.btg_exact_causal_graph(obs, idx)
            ref = model.forward_targeted_two_layer(
                g.features,
                g.layer1_edge_index,
                g.layer1_root_positions,
                g.layer2_edge_index,
                torch.tensor([g.layer2_root_position], dtype=torch.long),
            )
            got = diam.btg_streaming_logits(model, obs, idx, chunk_size=2, max_first_nodes=100)
            diff = float((ref - got).abs().max())
            max_diff = max(max_diff, diff)
            if not torch.allclose(ref, got, atol=1e-5, rtol=1e-5):
                raise AssertionError(
                    f"FAIL alias={alias} cutoff={cutoff} diff={diff} ref={ref} got={got}"
                )
print(
    f"BTG causal streaming vs original graph: PASS (40 cases); "
    f"maximum absolute logit difference {max_diff:.9g}"
)
print("Only synthetic BTG index used; no real BTG data, training, or checkpoint access.")
