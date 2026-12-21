"""Elliptic++: how much do the original actor features inflate a temporal evaluation?

The L2 audit (results/reproducibility/elliptic_pp_actor_l2_temporal_audit.json)
shows that all 55 original wallet features are constant across timesteps for
every repeated wallet, i.e. whole-lifetime aggregates copied into each
address-timestep row. This script quantifies the consequence under the frozen
temporal split, with the frozen classical models, seeds and threshold policy.

Feature sets
------------
strict9                 the nine strict as-of features (must reproduce the archived
                        strict classical results; checked automatically)
strict_no_absolute_time strict9 without first_seen_timestep and
                        last_seen_timestep_so_far (calendar positions that are out
                        of the training range in the test horizons)
original55              the 55 original Elliptic++ wallet features (leaky)
original52              original55 without the three lifecycle features flagged
                        as high-risk by the audit

Run from the project root:

    python -m scripts.review.elliptic_price_of_strictness

Outputs: results/review_baselines/elliptic_pp/ (per-seed metrics, summary,
comparison.md, sanity check against the archived strict9 metrics).
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.review._review_common import SPLITS, markdown_table, summarize, write_json
from src.training.classical_common import (
    build_model,
    evaluate_scores,
    load_yaml,
    project_path,
    required_mapping,
    select_threshold,
)
from src.training.strict_causal_common import frozen_seeds, prepare_supervised_splits
from src.utils.paths import PROJECT_ROOT
from src.utils.reproducibility import file_sha256, set_global_seed

STRICT_CONFIG = Path("configs/experiments/strict_causal_classical_baselines.yaml")
DATASET_CONFIG = Path("configs/datasets/elliptic_pp_actors.yaml")
L2_AUDIT = Path("results/reproducibility/elliptic_pp_actor_l2_temporal_audit.json")
ARCHIVED_STRICT_METRICS = Path("results/metrics/strict_causal_classical_baselines.csv")
OUTPUT_DIR = Path("results/review_baselines/elliptic_pp")
MODEL_NAMES: tuple[str, ...] = ("logistic_regression", "random_forest", "hist_gradient_boosting")
ABSOLUTE_TIME = ("first_seen_timestep", "last_seen_timestep_so_far")
SANITY_TOLERANCE = 1e-6


class PriceOfStrictnessError(RuntimeError):
    """Raised when inputs differ from the frozen contracts."""


def _high_risk_features() -> list[str]:
    with (PROJECT_ROOT / L2_AUDIT).open("r", encoding="utf-8") as handle:
        audit = json.load(handle)
    return [str(name) for name in audit["decision"]["high_risk_lifecycle_features"]]


def _load_original_features() -> tuple[pd.DataFrame, list[str], dict[str, int]]:
    """Load wallets_features.csv, verify its digest and collapse duplicate keys."""
    dataset = load_yaml(PROJECT_ROOT / DATASET_CONFIG)
    root = project_path(required_mapping(dataset, "dataset").get("root"))
    files = required_mapping(required_mapping(dataset, "integrity"), "files")
    path = root / "wallets_features.csv"
    expected = required_mapping(files, "wallets_features.csv").get("sha256")
    digest = file_sha256(path)
    if digest != expected:
        raise PriceOfStrictnessError(f"wallets_features.csv SHA-256 changed: {digest}")

    raw = pd.read_csv(path, dtype={"address": "string"})
    raw = raw.rename(columns={"Time step": "timestep"})
    predictors = [c for c in raw.columns if c not in ("address", "timestep")]
    if len(predictors) != 55:
        raise PriceOfStrictnessError(f"Expected 55 original predictors, found {len(predictors)}.")

    duplicated_keys = raw.duplicated(["address", "timestep"], keep=False)
    duplicate_rows = raw.loc[duplicated_keys]
    distinct_values = duplicate_rows.groupby(["address", "timestep"])[predictors].nunique(
        dropna=False
    )
    conflicting = int(
        np.count_nonzero(distinct_values.to_numpy(dtype=np.int64).max(axis=1, initial=0) > 1)
    )
    collapsed = raw.drop_duplicates(["address", "timestep"], keep="first")
    stats = {
        "raw_rows": len(raw),
        "unique_keys": len(collapsed),
        "excess_duplicate_rows": len(raw) - len(collapsed),
        "keys_with_conflicting_feature_values": conflicting,
    }
    return collapsed, predictors, stats


def _feature_sets(
    strict: list[str], original: list[str], high_risk: list[str]
) -> dict[str, list[str]]:
    missing = [name for name in high_risk if name not in original]
    if missing:
        raise PriceOfStrictnessError(
            f"High-risk features not found in wallets_features.csv: {missing}"
        )
    return {
        "strict9": strict,
        "strict_no_absolute_time": [c for c in strict if c not in ABSOLUTE_TIME],
        "original55": original,
        "original52": [c for c in original if c not in high_risk],
    }


def _sanity_check(per_seed: pd.DataFrame) -> dict[str, float]:
    """strict9 must reproduce the archived strict classical metrics."""
    archived_path = PROJECT_ROOT / ARCHIVED_STRICT_METRICS
    if not archived_path.is_file():
        return {"checked": 0.0}
    archived = pd.read_csv(archived_path)
    ours = per_seed[per_seed["feature_set"] == "strict9"]
    merged = ours.merge(
        archived, on=["model", "seed", "split", "evaluation_scope"], suffixes=("", "_archived")
    )
    if merged.empty:
        raise PriceOfStrictnessError(
            "No overlap with the archived strict metrics; check model names."
        )
    worst = float((merged["pr_auc"] - merged["pr_auc_archived"]).abs().max())
    if worst > SANITY_TOLERANCE:
        print(
            f"WARNING: strict9 differs from archived metrics by up to {worst:.2e} AP. "
            "Check library versions before interpreting the other feature sets.",
            flush=True,
        )
    return {"checked": float(len(merged)), "max_abs_ap_difference": worst}


def run(models: list[str]) -> None:
    strict_config = load_yaml(PROJECT_ROOT / STRICT_CONFIG)
    reference_config = load_yaml(project_path(strict_config.get("reference_experiment_config")))
    expected = required_mapping(strict_config, "expected")
    strict_predictors = [str(c) for c in expected.get("predictors", [])]
    snapshot_path = project_path(
        required_mapping(strict_config, "inputs").get("strict_causal_snapshots")
    )

    # novel_by_split uses the full modeling index, including unlabeled rows, as in archived runs.
    _, frame, novel_by_split, _ = prepare_supervised_splits(
        reference_config, snapshot_path, strict_predictors
    )
    original, original_predictors, duplicate_stats = _load_original_features()
    merged = frame.merge(original, on=["address", "timestep"], how="left", validate="one_to_one")
    coverage = float(merged[original_predictors].notna().all(axis=1).mean())
    if coverage < 1.0:
        print(
            f"NOTE: {1 - coverage:.4%} of labeled observations lack original features "
            "(imputed by the model pipelines).",
            flush=True,
        )

    feature_sets = _feature_sets(strict_predictors, original_predictors, _high_risk_features())
    split_frames = {
        split: merged[merged["split"] == split].reset_index(drop=True)
        for split in ("train", *SPLITS)
    }
    model_configs: Mapping[str, object] = required_mapping(reference_config, "models")
    seeds = frozen_seeds(reference_config)

    rows: list[dict[str, object]] = []
    train = split_frames["train"]
    for feature_set, columns in feature_sets.items():
        for model_name in models:
            config = model_configs.get(model_name)
            if not isinstance(config, Mapping):
                raise PriceOfStrictnessError(f"Missing configuration for {model_name}.")
            for seed in seeds:
                far_ap = float("nan")
                far_auc = float("nan")
                set_global_seed(seed)
                model = build_model(model_name, config, seed=seed, predictors=columns)
                start = time.perf_counter()
                model.fit(train[columns], train["target"].to_numpy(dtype=np.int8))
                fit_seconds = time.perf_counter() - start
                scores = {
                    split: model.predict_proba(split_frames[split][columns])[:, 1]
                    for split in SPLITS
                }
                threshold = select_threshold(
                    split_frames["validation"]["target"].to_numpy(dtype=np.int8),
                    scores["validation"],
                )
                for split in SPLITS:
                    data = split_frames[split]
                    scopes = {
                        "temporal_all": np.ones(len(data), dtype=bool),
                        "novel_wallet": data["address"]
                        .astype(str)
                        .isin(novel_by_split[split])
                        .to_numpy(),
                    }
                    for scope, mask in scopes.items():
                        y = data["target"].to_numpy(dtype=np.int8)[mask]
                        metric = evaluate_scores(
                            model_name=model_name,
                            seed=seed,
                            split=split,
                            evaluation_scope=scope,
                            y_true=y,
                            scores=scores[split][mask],
                            threshold=threshold,
                            ece_bins=15,
                        )
                        prevalence = float(np.mean(y))
                        rows.append(
                            {
                                **asdict(metric),
                                "feature_set": feature_set,
                                "prevalence": prevalence,
                                "ap_normalized": (metric.pr_auc - prevalence) / (1 - prevalence),
                                "fit_seconds": fit_seconds,
                            }
                        )
                        if split == "test_far" and scope == "temporal_all":
                            far_ap = float(metric.pr_auc)
                            far_auc = float(metric.roc_auc)
                print(
                    f"{feature_set:>24} {model_name:>22} seed={seed}: "
                    f"far AP={far_ap:.4f} AUC={far_auc:.4f}",
                    flush=True,
                )

    out_dir = PROJECT_ROOT / OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(out_dir / "per_seed_metrics.csv", index=False)
    summary = summarize(
        per_seed,
        ["evaluation_scope", "model", "feature_set", "split"],
        ["prevalence", "pr_auc", "roc_auc", "f1", "ap_normalized"],
    )
    summary.to_csv(out_dir / "summary.csv", index=False)
    sanity = _sanity_check(per_seed)

    view = summary[summary["evaluation_scope"] == "temporal_all"]
    pivot = (
        view.pivot_table(index=["model", "feature_set"], columns="split", values="pr_auc_mean")
        .reindex(columns=list(SPLITS))
        .reset_index()
    )
    auc = (
        view.pivot_table(index=["model", "feature_set"], columns="split", values="roc_auc_mean")
        .reindex(columns=list(SPLITS))
        .reset_index()
    )
    report = [
        "# Elliptic++ price of strictness",
        "",
        f"Duplicate handling in wallets_features.csv: {duplicate_stats}",
        f"Sanity check (strict9 vs archived): {sanity}",
        "",
        "## Mean AP over seeds (temporal_all)",
        "",
        markdown_table(pivot),
        "",
        "## Mean ROC-AUC over seeds (temporal_all)",
        "",
        markdown_table(auc),
        "",
    ]
    (out_dir / "comparison.md").write_text("\n".join(report), encoding="utf-8")
    write_json(
        out_dir / "run_info.json",
        {
            "feature_sets": feature_sets,
            "duplicates": duplicate_stats,
            "sanity": sanity,
            "models": models,
        },
    )
    print("\n".join(report))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    args = parser.parse_args()
    run(list(args.models))


if __name__ == "__main__":
    main()
