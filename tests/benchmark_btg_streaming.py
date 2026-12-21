import argparse
import resource
import time

import numpy as np
import torch

# Importing diam also loads GraphSAGE and its PyG compatibility shim.
from src.models.graphsage import GraphSAGEBinaryClassifier
from src.training import diam
from src.utils.paths import PROJECT_ROOT


def memory_gib() -> float:
    with open("/proc/self/status", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024**2
    return float("nan")


def report(label: str, started: float) -> None:
    elapsed = time.perf_counter() - started
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    print(
        f"{label}: elapsed={elapsed:.3f}s; RSS={memory_gib():.3f}GiB; peak_RSS={peak:.3f}GiB",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--position", type=int, default=0)
    parser.add_argument("--max-first-nodes", type=int, default=2_000_000)
    args = parser.parse_args()

    torch.set_num_threads(2)

    checkpoint = PROJECT_ROOT / diam.BTG_CHECKPOINT_ROOT / f"seed_{args.seed}_best.pt"

    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    started = time.perf_counter()
    payload = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    model = GraphSAGEBinaryClassifier(
        input_dim=len(diam.FEATURE_NAMES),
        hidden_dims=[64, 32],
        dropout=0.20,
        edge_chunk_size=diam.EDGE_CHUNK_SIZE,
        output_dim=len(diam.BTG_PRIMARY_CLASSES),
    )
    model.load_state_dict(payload["model_state"], strict=True)
    model.eval()
    report("CHECKPOINT", started)

    started = time.perf_counter()
    index = diam.load_btg_index()
    report("BTG_INDEX", started)
    splits = diam.btg_split_observations(index)
    observations = splits["test_far"]

    if not 0 <= args.position < len(observations):
        raise ValueError("Observation position outside test_far")

    observation = observations[args.position]
    starts, counts = diam.btg_causal_prefix_bounds(
        np.asarray([observation.alias], dtype=np.uint32),
        observation.observation_time,
        index,
    )

    print(
        f"OBSERVATION position={args.position}; "
        f"alias={observation.alias}; "
        f"first_hop_incidences={int(counts[0]):,}",
        flush=True,
    )

    # Inspect exact causal two-hop workload without materializing its edges.
    t_work = time.perf_counter()
    center_start = int(starts[0])
    center_count = int(counts[0])
    direct = np.asarray(
        index.sorted_neighbor[center_start : center_start + center_count],
        dtype=np.uint32,
    )
    frontier = np.unique(
        np.concatenate(
            (
                np.asarray([observation.alias], dtype=np.uint32),
                direct,
            )
        )
    )
    _, frontier_counts = diam.btg_causal_prefix_bounds(
        frontier, observation.observation_time, index
    )
    total_messages = int(sum(int(x) for x in frontier_counts))

    print(
        f"WORKLOAD first_layer_roots={len(frontier):,}; "
        f"first_layer_incidences={total_messages:,}; "
        f"max_root_incidences={int(max(map(int, frontier_counts), default=0)):,}",
        flush=True,
    )
    report("WORKLOAD_INSPECTION", t_work)

    started = time.perf_counter()
    with torch.inference_mode():
        logits = diam.btg_streaming_logits(
            model,
            observation,
            index,
            max_first_nodes=args.max_first_nodes,
        )

    report("STREAMING_INFERENCE", started)

    if not torch.isfinite(logits).all():
        raise RuntimeError("Non-finite logits")

    probabilities = torch.softmax(logits, dim=1)

    print("LOGITS:", logits.detach().cpu().numpy().tolist())
    print("PROBABILITIES:", probabilities.detach().cpu().numpy().tolist())
    print("PREDICTED_CLASS_INDEX:", int(probabilities.argmax(dim=1)[0]))
    print("BENCHMARK: PASS", flush=True)


if __name__ == "__main__":
    main()
