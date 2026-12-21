"""Exploratory observation bootstrap of archived DIAM GraphSAGE scores.

Run from project root: python -m scripts.review.diam_bootstrap_ci
All metrics use common draws across five fixed seeds. Validation/far contrasts
use independent draws across disjoint splits. Graph dependence is not modeled.
No training or inference. Existing outputs are never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

SEEDS = (42, 123, 2026, 2027, 2028)
SPLITS = ("validation", "test_near", "test_far")
DATASETS = {
    "Ethereum-S": ("diam_ethereum_s_causal_graphsage", ((336, 160), (504, 104), (504, 26))),
    "Ethereum-P": ("diam_ethereum_p_causal_graphsage", ((458, 72), (687, 42), (688, 19))),
    "Bitcoin-M": ("diam_bitcoin_m_causal_graphsage", ((26044, 1177), (38963, 8297), (38857, 6088))),
}
METRICS = ("ap", "cap0.1", "cap0.01", "auc")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_scores(path: Path, key: str) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=[key, "target", "score"])
    if (
        frame.empty
        or frame[key].isna().any()
        or not pd.api.types.is_integer_dtype(frame[key])
        or not frame[key].is_unique
    ):
        raise ValueError(f"Invalid or duplicate IDs: {path}")
    if (
        not frame.target.isin([0, 1]).all()
        or not np.isfinite(frame.score.to_numpy(dtype=float)).all()
    ):
        raise ValueError(f"Invalid targets or scores: {path}")
    return frame.sort_values(key, kind="stable").reset_index(drop=True)


def structure(y: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(-score, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(score[order])) + 1]
    return order, y[order], starts


def metrics(st: tuple[np.ndarray, np.ndarray, np.ndarray], weights: np.ndarray) -> np.ndarray:
    """Tie-aware weighted AP, calibrated AP at 10%/1%, and ROC-AUC."""
    order, y, starts = st
    w = weights[:, order]
    pos = np.add.reduceat(w * y, starts, axis=1)
    neg = np.add.reduceat(w * (1 - y), starts, axis=1)
    tp = np.cumsum(pos, axis=1)
    fp = np.cumsum(neg, axis=1)
    p, n = tp[:, -1:], fp[:, -1:]
    if np.any(p <= 0) or np.any(n <= 0):
        raise ValueError("Metrics require both classes in every draw")
    tpr, fpr = tp / p, fp / n
    recall_delta = pos / p
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=tp + fp > 0)
    values = [(recall_delta * precision).sum(axis=1)]
    for q in (0.10, 0.01):
        den = q * tpr + (1 - q) * fpr
        precision = np.divide(q * tpr, den, out=np.zeros_like(tpr), where=den > 0)
        values.append((recall_delta * precision).sum(axis=1))
    values.append(((neg / n) * (tpr - recall_delta / 2)).sum(axis=1))
    return np.column_stack(values)


def split_metrics(
    y: np.ndarray, scores: list[np.ndarray], replicates: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, int]:
    if replicates < 1 or y.size == 0 or set(np.unique(y)) != {0, 1} or not scores:
        raise ValueError("Positive replicate count, both classes and scores required")
    structures = [structure(y, score) for score in scores]
    point = np.mean([metrics(st, np.ones((1, y.size)))[0] for st in structures], axis=0)
    draws: list[np.ndarray] = []
    accepted = rejected = 0
    while accepted < replicates:
        count = min(20, replicates - accepted)
        w = rng.multinomial(y.size, np.full(y.size, 1 / y.size), size=count).astype(float)
        p = w @ y
        valid = (p > 0) & (p < y.size)
        rejected += int((~valid).sum())
        if rejected > 100 * replicates:
            raise ValueError("Too many single-class resamples")
        if valid.any():
            draws.append(np.mean([metrics(st, w[valid]) for st in structures], axis=0))
            accepted += int(valid.sum())
    return point, np.concatenate(draws), rejected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--rng-seed", type=int, default=20261208)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    root = args.project_root.resolve()
    out = (args.out_dir or root / "results/review_analysis/diam").resolve()
    names = (
        "graphsage_bootstrap_ci.csv",
        "graphsage_horizon_differences.csv",
        "graphsage_bootstrap_manifest.json",
    )
    if any((out / name).exists() for name in names):
        raise FileExistsError("Output exists; archive it or use a new --out-dir")
    rng = np.random.default_rng(args.rng_seed)
    inputs: dict[str, str] = {}
    rows, contrasts, rejects = [], [], {}
    for dataset, (folder, counts) in DATASETS.items():
        results = {}
        seen: set[int] = set()
        for split, expected in zip(SPLITS, counts, strict=True):
            frames = []
            for seed in SEEDS:
                path = root / "results/predictions" / folder / f"seed_{seed}_{split}.csv"
                inputs[str(path.relative_to(root))] = sha256(path)
                frames.append(read_scores(path, "node_id"))
            ref = frames[0][["node_id", "target"]]
            if any(not frame[["node_id", "target"]].equals(ref) for frame in frames[1:]):
                raise ValueError(f"ID/label mismatch: {dataset}/{split}")
            ids = set(ref.node_id)
            if seen & ids:
                raise ValueError(f"Overlapping splits: {dataset}/{split}")
            seen.update(ids)
            y = ref.target.to_numpy(dtype=np.int64)
            if (len(y), int(y.sum())) != expected:
                raise ValueError(f"Frozen support mismatch: {dataset}/{split}")
            point, draws, rejected = split_metrics(
                y, [f.score.to_numpy(dtype=float) for f in frames], args.bootstrap, rng
            )
            results[split] = (point, draws)
            rejects[f"{dataset}/{split}"] = rejected
            row = {"dataset": dataset, "split": split, "n": len(y), "positives": int(y.sum())}
            lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
            for i, name in enumerate(METRICS):
                row.update({name: point[i], f"{name}_lo": lo[i], f"{name}_hi": hi[i]})
            rows.append(row)
            print(f"done {dataset} {split}", flush=True)
        val, vd = results["validation"]
        far, fd = results["test_far"]
        lo, hi = np.quantile(fd - vd, [0.025, 0.975], axis=0)
        for i, name in enumerate(METRICS):
            contrasts.append(
                {
                    "dataset": dataset,
                    "contrast": "test_far-validation",
                    "metric": name,
                    "difference": far[i] - val[i],
                    "lo": lo[i],
                    "hi": hi[i],
                }
            )
    out.mkdir(parents=True, exist_ok=True)
    for name, records in zip(names[:2], (rows, contrasts), strict=True):
        with (out / name).open("x", encoding="utf-8", newline="") as handle:
            pd.DataFrame(records).to_csv(handle, index=False)
    manifest = {
        "rng_seed": args.rng_seed,
        "accepted_replicates_per_split": args.bootstrap,
        "single_class_rejected": rejects,
        "seeds": SEEDS,
        "inputs_sha256": inputs,
        "script_sha256": sha256(Path(__file__)),
        "outputs_sha256": {n: sha256(out / n) for n in names[:2]},
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "scope": (
            "exploratory; fixed models; observation exchangeability; "
            "independent split resamples; no graph dependence model"
        ),
    }
    with (out / names[2]).open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
