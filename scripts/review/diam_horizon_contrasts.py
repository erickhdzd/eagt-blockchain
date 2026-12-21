"""Far-minus-near and far-minus-validation contrasts for GraphSAGE on DIAM.

DIAM checkpoints are selected by validation AP, so a far-minus-validation
contrast mixes temporal change with selection optimism and with the shift
between the validation and test periods. Near and far are not used for
checkpoint selection; their difference avoids direct selection optimism but
remains a retrospective comparison of periods.

For each partition, observation-bootstrap draws are taken (common to the five
seeds, prevalence recomputed in every draw, single-class draws rejected and
counted). Partitions are resampled separately; independence between them is a
working assumption. Reported differences are point-estimate differences with
percentile intervals of the draw-wise differences. Graph dependence is ignored.

No model is trained or evaluated.

Run from the project root:

    python -m scripts.review.diam_horizon_contrasts
    python -m scripts.review.diam_horizon_contrasts --reference 0.01

Outputs (in results/review_analysis/diam/):
    graphsage_horizon_contrasts.csv          (reference 0.10)
    graphsage_horizon_contrasts_q0.01.csv    (any other reference)
    plus a .manifest.json next to each CSV with configuration, input hashes and
    rejected-draw counts. Existing outputs are never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.review._review_common import (
    SEEDS,
    sorted_structure,
    weighted_average_precision,
)

DATASETS: dict[str, str] = {
    "Ethereum-S": "diam_ethereum_s_causal_graphsage",
    "Ethereum-P": "diam_ethereum_p_causal_graphsage",
    "Bitcoin-M": "diam_bitcoin_m_causal_graphsage",
}
SPLIT_ORDER: tuple[str, ...] = ("validation", "test_near", "test_far")
CONTRASTS: tuple[tuple[str, str], ...] = (
    ("test_far", "test_near"),
    ("test_far", "validation"),
    ("test_near", "validation"),
)
METRICS: tuple[str, ...] = ("ap", "cap", "auc")
CHUNK = 50
MAX_ATTEMPT_FACTOR = 20  # give up after this many times the requested draws


class Split:
    """Labels, per-seed scores and input hashes for one partition."""

    def __init__(self, pred_dir: Path, split: str) -> None:
        self.ids: np.ndarray
        self.y: np.ndarray
        self.scores: list[np.ndarray] = []
        self.hashes: dict[str, str] = {}
        reference_ids: np.ndarray | None = None
        reference_y: np.ndarray | None = None
        for seed in SEEDS:
            path = pred_dir / f"seed_{seed}_{split}.csv"
            if not path.is_file():
                raise FileNotFoundError(path)
            self.hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            frame = pd.read_csv(path).sort_values("node_id", kind="stable")
            ids = frame["node_id"].to_numpy()
            y = frame["target"].to_numpy(np.int64)
            s = frame["score"].to_numpy(np.float64)
            where = f"{pred_dir.name}/{path.name}"
            if np.unique(ids).size != ids.size:
                raise ValueError(f"Duplicate node_id in {where}")
            if not np.isin(y, (0, 1)).all() or not (np.any(y == 0) and np.any(y == 1)):
                raise ValueError(f"Labels must be binary with both classes in {where}")
            if not np.isfinite(s).all() or s.min() < 0.0 or s.max() > 1.0:
                raise ValueError(f"Scores must be finite and in [0, 1] in {where}")
            if reference_ids is None:
                reference_ids, reference_y = ids, y
            elif reference_y is None or not (
                np.array_equal(ids, reference_ids) and np.array_equal(y, reference_y)
            ):
                raise ValueError(f"node_id or labels differ across seeds in {where}")
            self.scores.append(s)
        assert reference_ids is not None and reference_y is not None
        self.ids, self.y = reference_ids, reference_y


def weighted_auc(scores: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted ROC-AUC (ties count one half) for each row of ``weights``."""
    order = np.argsort(scores, kind="stable")
    s, yy, w = scores[order], y[order], weights[:, order]
    is_end = np.ones(s.size, dtype=bool)
    is_end[:-1] = s[1:] != s[:-1]
    group = np.cumsum(np.r_[0, is_end[:-1].astype(np.int64)])
    n_groups = int(group[-1]) + 1
    pos = np.zeros((w.shape[0], n_groups))
    neg = np.zeros((w.shape[0], n_groups))
    for g_w, target in ((w * yy, pos), (w * (1 - yy), neg)):
        for row in range(w.shape[0]):
            target[row] = np.bincount(group, weights=g_w[row], minlength=n_groups)
    neg_below = np.cumsum(neg, axis=1) - neg
    numerator = (pos * (neg_below + 0.5 * neg)).sum(axis=1)
    return numerator / (pos.sum(axis=1) * neg.sum(axis=1))


def chunk_metrics(
    split: Split,
    structures: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    w: np.ndarray,
    reference: float,
) -> dict[str, np.ndarray]:
    """Seed-mean AP, calibrated AP and ROC-AUC for each row of ``w``."""
    y = split.y
    p = (w * y).sum(axis=1) / w.sum(axis=1)
    cw = w * np.where(
        y[None, :] == 1, reference / p[:, None], (1.0 - reference) / (1.0 - p[:, None])
    )
    return {
        "ap": np.mean([weighted_average_precision(*st, w) for st in structures], axis=0),
        "cap": np.mean([weighted_average_precision(*st, cw) for st in structures], axis=0),
        "auc": np.mean([weighted_auc(s, y, w) for s in split.scores], axis=0),
    }


def metric_draws(
    split: Split, draws: int, reference: float, rng: np.random.Generator
) -> tuple[dict[str, np.ndarray], int]:
    """Point estimates (index 0) followed by bootstrap draws; also returns rejected draws.

    Metrics are computed chunk by chunk, so memory stays O(CHUNK * n).
    """
    y = split.y
    n = y.size
    structures = [sorted_structure(s, y) for s in split.scores]
    parts: dict[str, list[np.ndarray]] = {
        m: [v] for m, v in chunk_metrics(split, structures, np.ones((1, n)), reference).items()
    }
    accepted = rejected = attempted = 0
    while accepted < draws:
        if attempted >= MAX_ATTEMPT_FACTOR * draws:
            raise RuntimeError(
                f"Too many single-class draws ({rejected}); "
                f"bootstrap cannot reach {draws} accepted draws"
            )
        w = rng.multinomial(n, np.full(n, 1.0 / n), size=CHUNK).astype(np.float64)
        attempted += CHUNK
        positives = (w * y).sum(axis=1)
        keep = (positives > 0) & (positives < n)
        rejected += int((~keep).sum())
        w = w[keep][: draws - accepted]
        if w.shape[0] == 0:
            continue
        for m, v in chunk_metrics(split, structures, w, reference).items():
            parts[m].append(v)
        accepted += w.shape[0]
    return {m: np.concatenate(v) for m, v in parts.items()}, rejected


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Default: <project-root>/results/review_analysis/diam",
    )
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument(
        "--reference", type=float, default=0.10, help="Reference prevalence q for calibrated AP."
    )
    parser.add_argument("--rng-seed", type=int, default=20261208)
    args = parser.parse_args()
    if not 0.0 < args.reference < 1.0:
        parser.error("--reference must be in (0, 1)")
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")

    root: Path = args.project_root.resolve()
    out_dir: Path = (args.out_dir or root / "results/review_analysis/diam").resolve()
    suffix = "" if np.isclose(args.reference, 0.10) else f"_q{args.reference:g}"
    out_file = out_dir / f"graphsage_horizon_contrasts{suffix}.csv"
    manifest_file = out_file.with_suffix(".manifest.json")
    for path in (out_file, manifest_file):
        if path.exists():
            raise FileExistsError(f"{path} already exists; choose another --out-dir")
    rng = np.random.default_rng(args.rng_seed)

    rows: list[dict[str, float | str]] = []
    input_hashes: dict[str, dict[str, str]] = {}
    rejected_draws: dict[str, int] = {}
    for name, folder in DATASETS.items():
        pred_dir = root / "results/predictions" / folder
        if not pred_dir.is_dir():
            raise FileNotFoundError(pred_dir)
        splits = {split: Split(pred_dir, split) for split in SPLIT_ORDER}
        for a, b in ((x, z) for i, x in enumerate(SPLIT_ORDER) for z in SPLIT_ORDER[i + 1 :]):
            if np.intersect1d(splits[a].ids, splits[b].ids).size:
                raise ValueError(f"{name}: node_id overlap between {a} and {b}")
        draws: dict[str, dict[str, np.ndarray]] = {}
        for split_name, split in splits.items():
            draws[split_name], rejected = metric_draws(split, args.bootstrap, args.reference, rng)
            input_hashes[f"{folder}/{split_name}"] = split.hashes
            rejected_draws[f"{name}/{split_name}"] = rejected
        for later, earlier in CONTRASTS:
            row: dict[str, float | str] = {"dataset": name, "contrast": f"{later} - {earlier}"}
            for metric in METRICS:
                a_draws, b_draws = draws[later][metric], draws[earlier][metric]
                diff = a_draws[1:] - b_draws[1:]
                row[metric] = float(a_draws[0] - b_draws[0])
                row[f"{metric}_lo"], row[f"{metric}_hi"] = (
                    float(v) for v in np.percentile(diff, [2.5, 97.5])
                )
            rows.append(row)
        print(f"done {name}")

    out_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(out_file, index=False)
    manifest = {
        "script": "scripts/review/diam_horizon_contrasts.py",
        "bootstrap": args.bootstrap,
        "reference": args.reference,
        "rng_seed": args.rng_seed,
        "seeds": list(SEEDS),
        "inputs": input_hashes,
        "rejected_single_class_draws": rejected_draws,
        "output": {out_file.name: hashlib.sha256(out_file.read_bytes()).hexdigest()},
    }
    manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with pd.option_context("display.width", 250):
        print(table.round(3).to_string(index=False))
    print(f"\nWritten: {out_file}\nManifest: {manifest_file}")


if __name__ == "__main__":
    main()
