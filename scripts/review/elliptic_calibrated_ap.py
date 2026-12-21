"""Retrospective per-timestep AP at reference prevalence 0.10 (no fitting).

Run: python -m scripts.review.elliptic_calibrated_ap
Uses the frozen modeling split and temporal_all scores of eight models.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from scripts.review.diam_bootstrap_ci import SEEDS, SPLITS, read_scores, sha256

MODELS = (
    ("Logistic regression", "strict_causal_classical_baselines", "logistic_regression"),
    ("Random forest", "strict_causal_classical_baselines", "random_forest"),
    ("Hist. gradient boosting", "strict_causal_classical_baselines", "hist_gradient_boosting"),
    ("MLP", "strict_causal_mlp", "mlp"),
    ("GraphSAGE", "strict_causal_graphsage", "graphsage"),
    ("HGT", "strict_causal_hgt", "hgt"),
    ("Temporal Transformer", "strict_causal_temporal_transformer", "temporal_transformer"),
    ("Graph-temporal fusion", "strict_causal_graph_temporal", "graph_temporal"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--modeling-index", type=Path)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    root = args.project_root.resolve()
    index_path = args.modeling_index or root / "splits/elliptic_pp_actors_temporal_v1_modeling.csv"
    out = args.out_dir or root / "results/review_analysis/elliptic"
    names = (
        "calibrated_ap_per_timestep.csv",
        "calibrated_ap_by_period.csv",
        "calibrated_ap_manifest.json",
    )
    if any((out / name).exists() for name in names):
        raise FileExistsError("Output exists; archive it or use a new --out-dir")
    idx = pd.read_csv(
        index_path, usecols=["modeling_row_id", "timestep", "split", "label", "is_labeled"]
    )
    if not idx.modeling_row_id.is_unique:
        raise ValueError("Duplicate modeling IDs")
    inputs = {str(index_path.resolve().relative_to(root)): sha256(index_path)}
    rows = []
    for split, step_range, expected in zip(
        SPLITS, (range(31, 35), range(35, 42), range(42, 50)), (21602, 39865, 57891), strict=True
    ):
        ref = (
            idx.loc[(idx.split == split) & (idx.is_labeled == 1)]
            .sort_values("modeling_row_id")
            .reset_index(drop=True)
        )
        if (
            len(ref) != expected
            or set(ref.timestep) != set(step_range)
            or not ref.label.isin([1, 2]).all()
        ):
            raise ValueError(f"Frozen split mismatch: {split}")
        # Elliptic++ class 1 is illicit, class 2 licit.
        y = (ref.label == 1).to_numpy(dtype=np.int64)
        for model, folder, prefix in MODELS:
            for seed in SEEDS:
                path = (
                    root
                    / "results/predictions"
                    / folder
                    / f"{prefix}_seed_{seed}_{split}_temporal_all.csv"
                )
                inputs[str(path.relative_to(root))] = sha256(path)
                frame = read_scores(path, "modeling_row_id")
                if not np.array_equal(
                    frame.modeling_row_id, ref.modeling_row_id
                ) or not np.array_equal(frame.target, y):
                    raise ValueError(f"ID/label mismatch: {path}")
                for step in step_range:
                    mask = ref.timestep.to_numpy() == step
                    target, score = y[mask], frame.score.to_numpy()[mask]
                    p = float(target.mean())
                    if not 0 < p < 1:
                        raise ValueError(f"Single-class timestep: {step}")
                    rows.append(
                        {
                            "model": model,
                            "seed": seed,
                            "split": split,
                            "timestep": step,
                            "n": len(target),
                            "positives": int(target.sum()),
                            "prevalence": p,
                            "ap": average_precision_score(target, score),
                            "calibrated_ap": average_precision_score(
                                target,
                                score,
                                sample_weight=np.where(target == 1, 0.10 / p, 0.90 / (1 - p)),
                            ),
                        }
                    )
    data = pd.DataFrame(rows)
    if len(data) != 760:
        raise ValueError("Incomplete grid")
    data["period"] = np.select(
        [data.timestep <= 42, data.timestep <= 45],
        ["31\u201342", "43\u201345"],
        default="46\u201349",
    )
    summary = data.groupby(["model", "period"], sort=False, as_index=False)[
        ["ap", "calibrated_ap", "prevalence"]
    ].mean()
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in zip(names[:2], (data, summary), strict=True):
        with (out / name).open("x", encoding="utf-8", newline="") as handle:
            frame.to_csv(handle, index=False)
    with (out / names[2]).open("x", encoding="utf-8") as handle:
        json.dump(
            {
                "reference_prevalence": 0.10,
                "inputs_sha256": inputs,
                "script_sha256": sha256(Path(__file__)),
                "helper_sha256": sha256(Path(__file__).with_name("diam_bootstrap_ci.py")),
                "outputs_sha256": {n: sha256(out / n) for n in names[:2]},
                "scope": "exploratory, equal timestep and seed weights",
            },
            handle,
            indent=2,
        )
        handle.write("\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
