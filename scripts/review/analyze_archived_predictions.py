"""Review analyses computed only from archived predictions (no training, no inference).

Run from the project root:

    python -m scripts.review.analyze_archived_predictions \
        --out-dir results/review_analysis \
        [--modeling-index data/processed/elliptic_pp/modeling_assignments.csv]

What it produces (all under --out-dir):
  elliptic/ metrics for each seed, seed summaries (mean, SD, median, min, max),
            bootstrap 95% CIs of the seed-mean AP and of paired AP differences,
            and, if --modeling-index is given, AP per timestep (t43 marked).
  diam/     AP, ROC-AUC, prevalence, AP lift and normalized AP per horizon.
  btg/      per-class metrics, mean confusion matrices, one-vs-rest AUC/AP,
            validation macro-F1 decomposition, prediction counts for classes
            absent from a split, and an unsupervised label-shift (EM) diagnostic.
  review_summary.md  compact Markdown with the key tables.

Archived files are only read. Checkpoint NPZ files are opened with
allow_pickle=False; .pt checkpoints are never loaded.

Integrity rules:
  * Every expected input must exist (135 Elliptic++ CSV, 45 DIAM CSV, 15 BTG
    NPZ, and the three novel-wallet ID files when a novel directory is used).
    A missing file stops the run; --allow-partial turns this into a recorded
    warning in run_info.json.
  * Inputs are validated before any conversion: integer non-null IDs without
    duplicates, labels and predictions exactly 0/1 (or valid BTG classes),
    finite scores in [0, 1], identical IDs and labels across models and seeds
    within a split, and disjoint IDs between splits.
  * The paper protocol needs --modeling-index (timestep-block bootstrap and
    per-timestep AP) and the novel-wallet masks. Without them the run stops;
    --exploratory allows a row-bootstrap run, recorded as such in
    run_info.json. Row and timestep-block intervals are not interchangeable.
  * BTG archives must match their seed and split, have an integer best_epoch,
    predictions equal to the argmax of the probabilities, and identical labels
    across seeds within a split.
  * An existing, non-empty --out-dir is refused unless --overwrite is given.
  * run_info.json records SHA-256 of every input, of this script and its
    helper, of every output, plus Python and package versions.
"""

from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from matplotlib.axes import Axes
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from scripts.review._review_common import (
    SEEDS,
    SPLITS,
    binary_metrics,
    bootstrap_weights,
    environment_versions,
    f1_at,
    hash_files,
    markdown_table,
    sha256_file,
    sorted_structure,
    summarize,
    weighted_average_precision,
    write_json,
)

# ---------------------------------------------------------------------------
# Elliptic++
# ---------------------------------------------------------------------------

ELLIPTIC_MODELS: tuple[tuple[str, str, str], ...] = (
    # (display name, prediction directory, file prefix)
    ("Logistic regression", "strict_causal_classical_baselines", "logistic_regression"),
    ("Random forest", "strict_causal_classical_baselines", "random_forest"),
    ("Hist. gradient boosting", "strict_causal_classical_baselines", "hist_gradient_boosting"),
    ("MLP", "strict_causal_mlp", "mlp"),
    ("GraphSAGE", "strict_causal_graphsage", "graphsage"),
    ("HGT", "strict_causal_hgt", "hgt"),
    ("Temporal Transformer", "strict_causal_temporal_transformer", "temporal_transformer"),
    ("Graph-temporal fusion", "strict_causal_graph_temporal", "graph_temporal"),
    (
        "GraphSAGE (transductive diagnostic)",
        "transductive_graphsage_diagnostic",
        "graphsage_transductive",
    ),
)
REFERENCE_MODEL = "Graph-temporal fusion"
SCORE_TOLERANCE = 1e-9
PROBABILITY_SUM_TOLERANCE = 1e-4
BOOTSTRAP_CHUNK = 50
DARK_MARKET_TIMESTEP = 43  # Weber et al. (2019): models degrade after this step.

# Reference palette (dataviz skill, light mode), fixed order, never cycled.
PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"


@dataclass(frozen=True, slots=True)
class EllipticFrame:
    model: str
    seed: int
    split: str
    row_ids: npt.NDArray[np.int64]
    target: npt.NDArray[np.int64]
    score: npt.NDArray[np.float64]
    prediction: npt.NDArray[np.int64]


def _check_ids(raw: pd.Series, where: str) -> npt.NDArray[np.int64]:
    if raw.isna().any() or not pd.api.types.is_integer_dtype(raw):
        raise ValueError(f"IDs must be non-null integers in {where}")
    ids = raw.to_numpy(np.int64)
    if np.unique(ids).size != ids.size:
        raise ValueError(f"Duplicate IDs in {where}")
    return ids


def _check_binary(raw: pd.Series, where: str, column: str) -> npt.NDArray[np.int64]:
    values = pd.Series(pd.to_numeric(raw, errors="coerce"), index=raw.index)
    if values.isna().any() or not values.isin((0, 1)).all():
        raise ValueError(f"Column {column!r} must be exactly 0 or 1 in {where}")
    return values.to_numpy(np.int64)


def _check_scores(raw: pd.Series, where: str) -> npt.NDArray[np.float64]:
    scores = pd.Series(pd.to_numeric(raw, errors="coerce"), index=raw.index).to_numpy(
        np.float64, na_value=np.nan
    )
    if (
        not np.isfinite(scores).all()
        or scores.min() < -SCORE_TOLERANCE
        or scores.max() > 1.0 + SCORE_TOLERANCE
    ):
        raise ValueError(f"Scores must be finite and in [0, 1] in {where}")
    return scores


def _read_binary_predictions(
    path: Path, id_column: str
) -> tuple[
    npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.int64]
]:
    """Validated (ids, target, score, prediction), sorted by ID."""
    where = path.as_posix()
    data = pd.read_csv(path)
    missing = {id_column, "target", "score", "prediction"} - set(data.columns)
    if missing or data.empty:
        raise ValueError(f"Empty file or missing columns {sorted(missing)} in {where}")
    _check_ids(data[id_column], where)
    _check_binary(data["target"], where, "target")
    _check_binary(data["prediction"], where, "prediction")
    _check_scores(data["score"], where)
    data = data.sort_values(id_column, kind="stable")
    return (
        data[id_column].to_numpy(np.int64),
        data["target"].to_numpy(np.int64),
        data["score"].to_numpy(np.float64),
        data["prediction"].to_numpy(np.int64),
    )


def _check_alignment(
    groups: dict[str, list[tuple[str, np.ndarray, np.ndarray]]], what: str
) -> None:
    """Same IDs and labels inside each split; no shared IDs between splits."""
    reference_ids: dict[str, np.ndarray] = {}
    for split, members in groups.items():
        label0, ids0, y0 = members[0]
        for label, ids, y in members[1:]:
            if not (np.array_equal(ids, ids0) and np.array_equal(y, y0)):
                raise ValueError(f"{what}/{split}: IDs or labels of {label} differ from {label0}")
        reference_ids[split] = ids0
    names = list(reference_ids)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if np.intersect1d(reference_ids[a], reference_ids[b]).size:
                raise ValueError(f"{what}: IDs shared between {a} and {b}")


def expected_inputs(root: Path, novel_dir: Path | None, modeling_index: Path | None) -> list[Path]:
    """Every file a complete review run reads."""
    pred_root = root / "results/predictions"
    paths = [
        pred_root / directory / f"{prefix}_seed_{seed}_{split}_temporal_all.csv"
        for _, directory, prefix in ELLIPTIC_MODELS
        for seed in SEEDS
        for split in SPLITS
    ]
    paths += [
        pred_root / directory / f"seed_{seed}_{split}.csv"
        for _, directory in DIAM_DATASETS
        for seed in SEEDS
        for split in SPLITS
    ]
    checkpoint_dir = root / BTG_CHECKPOINT_DIR
    paths += [
        checkpoint_dir / f"seed_{seed}_{split}_evaluation.npz" for seed in SEEDS for split in SPLITS
    ]
    if novel_dir is not None:
        paths += [novel_dir / f"novel_wallet_{split}_ids.txt" for split in SPLITS]
    if modeling_index is not None:
        paths.append(modeling_index)
    return paths


def _style_axes(ax: Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load_elliptic(pred_root: Path) -> list[EllipticFrame]:
    frames: list[EllipticFrame] = []
    for display, directory, prefix in ELLIPTIC_MODELS:
        for seed in SEEDS:
            for split in SPLITS:
                path = pred_root / directory / f"{prefix}_seed_{seed}_{split}_temporal_all.csv"
                if not path.is_file():
                    continue
                row_ids, target, score, prediction = _read_binary_predictions(
                    path, "modeling_row_id"
                )
                frames.append(
                    EllipticFrame(
                        model=display,
                        seed=seed,
                        split=split,
                        row_ids=row_ids,
                        target=target,
                        score=score,
                        prediction=prediction,
                    )
                )
    groups: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {}
    for f in frames:
        groups.setdefault(f.split, []).append((f"{f.model} seed {f.seed}", f.row_ids, f.target))
    if groups:
        _check_alignment(groups, "Elliptic++")
    return frames


def load_novel_masks(novel_dir: Path | None) -> dict[str, set[int]]:
    """Row-ID masks for the novel-wallet scope, if available."""
    masks: dict[str, set[int]] = {}
    if novel_dir is None:
        return masks
    for split in SPLITS:
        path = novel_dir / f"novel_wallet_{split}_ids.txt"
        if path.is_file():
            tokens = path.read_text(encoding="utf-8").split()
            if not all(token.lstrip("-").isdigit() for token in tokens):
                raise ValueError(f"Non-integer row ID in {path}")
            masks[split] = {int(token) for token in tokens}
    return masks


def load_timesteps(modeling_index: Path | None) -> pd.Series | None:
    if modeling_index is None:
        return None
    index = pd.read_csv(modeling_index, usecols=["modeling_row_id", "timestep"])
    return index.set_index("modeling_row_id")["timestep"]


def elliptic_per_seed(frames: list[EllipticFrame], novel: dict[str, set[int]]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for frame in frames:
        scopes: list[tuple[str, np.ndarray]] = [
            ("temporal_all", np.ones(frame.target.size, dtype=bool))
        ]
        if frame.split in novel:
            mask = np.isin(frame.row_ids, np.fromiter(novel[frame.split], dtype=np.int64))
            scopes.append(("novel_wallet", mask))
        for scope, mask in scopes:
            metrics = binary_metrics(frame.target[mask], frame.score[mask])
            metrics["f1_frozen_threshold"] = f1_at(frame.target[mask], frame.prediction[mask])
            rows.append(
                {
                    "model": frame.model,
                    "seed": frame.seed,
                    "split": frame.split,
                    "scope": scope,
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def elliptic_bootstrap(
    frames: list[EllipticFrame],
    timesteps: pd.Series | None,
    replicates: int,
    rng_seed: int,
) -> pd.DataFrame:
    """CI of the seed-mean AP and of paired differences vs the reference model.

    The same resampled rows (or timestep blocks) are applied to every model and
    seed within a split, so differences are paired. Seeds are averaged inside
    each replicate; this captures sampling uncertainty over observations, which
    seed SDs do not.
    """
    rows: list[dict[str, object]] = []
    for split in SPLITS:
        split_frames = [f for f in frames if f.split == split]
        if not split_frames:
            continue
        reference_ids = split_frames[0].row_ids
        for f in split_frames:
            if not np.array_equal(f.row_ids, reference_ids):
                raise ValueError(
                    f"Row IDs differ across prediction files in {split}: {f.model} seed {f.seed}"
                )
        blocks = None
        if timesteps is not None:
            blocks = timesteps.reindex(reference_ids).to_numpy()
            if np.isnan(blocks.astype(np.float64)).any():
                raise ValueError("Modeling index does not cover every prediction row.")
        models = list(dict.fromkeys(f.model for f in split_frames))
        structures = {(f.model, f.seed): sorted_structure(f.score, f.target) for f in split_frames}
        point_by_model = {
            model: float(
                np.mean(
                    [
                        average_precision_score(f.target, f.score)
                        for f in split_frames
                        if f.model == model
                    ]
                )
            )
            for model in models
        }
        replicate_means: dict[str, list[np.ndarray]] = {model: [] for model in models}
        rng = np.random.default_rng(rng_seed)
        remaining = replicates
        while remaining > 0:
            size = min(BOOTSTRAP_CHUNK, remaining)
            remaining -= size
            # One weight matrix per chunk, shared by every model and seed (paired design).
            weights = bootstrap_weights(rng, reference_ids.size, size, blocks)
            for model in models:
                per_seed = [
                    weighted_average_precision(*structures[(f.model, f.seed)], weights)
                    for f in split_frames
                    if f.model == model
                ]
                replicate_means[model].append(np.mean(np.vstack(per_seed), axis=0))
        mean_by_model = {model: np.concatenate(parts) for model, parts in replicate_means.items()}

        for model, values in mean_by_model.items():
            low, high = np.nanpercentile(values, [2.5, 97.5])
            row: dict[str, object] = {
                "split": split,
                "model": model,
                "resampling": "timestep_blocks" if blocks is not None else "rows",
                "seed_mean_ap": point_by_model[model],
                "ap_ci_low": float(low),
                "ap_ci_high": float(high),
            }
            if REFERENCE_MODEL in mean_by_model and model != REFERENCE_MODEL:
                diff = mean_by_model[REFERENCE_MODEL] - values
                d_low, d_high = np.nanpercentile(diff, [2.5, 97.5])
                row.update(
                    {
                        "diff_reference_minus_model": point_by_model[REFERENCE_MODEL]
                        - point_by_model[model],
                        "diff_ci_low": float(d_low),
                        "diff_ci_high": float(d_high),
                        "share_replicates_reference_better": float(np.mean(diff > 0)),
                    }
                )
            rows.append(row)
    return pd.DataFrame(rows)


def elliptic_per_timestep(frames: list[EllipticFrame], timesteps: pd.Series) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for f in frames:
        steps = timesteps.reindex(f.row_ids).to_numpy(dtype=np.int64)
        for step in np.unique(steps).tolist():
            mask: npt.NDArray[np.bool_] = np.equal(steps, step)
            y: npt.NDArray[np.int64] = f.target[mask]
            scores: npt.NDArray[np.float64] = f.score[mask]
            positives = int(np.count_nonzero(y))
            if positives == 0 or positives == y.size:
                continue
            rows.append(
                {
                    "model": f.model,
                    "seed": f.seed,
                    "split": f.split,
                    "timestep": int(step),
                    "n": int(y.size),
                    "positives": positives,
                    "prevalence": positives / y.size,
                    "ap": float(average_precision_score(y, scores)),
                    "roc_auc": float(roc_auc_score(y, scores)),
                }
            )
    return pd.DataFrame(rows)


def plot_per_timestep(per_step: pd.DataFrame, path: Path) -> None:
    models = ["Random forest", "MLP", "GraphSAGE", "Temporal Transformer", REFERENCE_MODEL]
    data = per_step[per_step["model"].isin(models)]
    mean = data.groupby(["model", "timestep"], as_index=False)[["ap", "prevalence"]].mean()
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=200)
    for color, model in zip(PALETTE, models, strict=False):
        part = mean[mean["model"] == model].sort_values("timestep")
        ax.plot(
            part["timestep"],
            part["ap"],
            color=color,
            linewidth=2,
            marker="o",
            markersize=3,
            label=model,
        )
    prev = mean.drop_duplicates("timestep").sort_values("timestep")
    ax.plot(
        prev["timestep"],
        prev["prevalence"],
        color=TEXT_SECONDARY,
        linewidth=1.2,
        linestyle="--",
        label="Prevalence",
    )
    ax.axvline(DARK_MARKET_TIMESTEP, color=TEXT_SECONDARY, linewidth=1, linestyle=":")
    ax.annotate(
        "t = 43",
        xy=(DARK_MARKET_TIMESTEP, 1),
        xycoords=("data", "axes fraction"),
        xytext=(3, -10),
        textcoords="offset points",
        color=TEXT_SECONDARY,
        fontsize=8,
    )
    for boundary in (34.5, 41.5):
        ax.axvline(boundary, color=GRID, linewidth=1)
    ax.set_xlabel("Timestep", color=TEXT_PRIMARY, fontsize=9)
    ax.set_ylabel("Average precision (mean of 5 seeds)", color=TEXT_PRIMARY, fontsize=9)
    steps = sorted(mean["timestep"].unique())
    ax.set_xticks(steps[::2] if len(steps) > 12 else steps)
    _style_axes(ax)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# DIAM datasets
# ---------------------------------------------------------------------------

DIAM_DATASETS: tuple[tuple[str, str], ...] = (
    ("Ethereum-S", "diam_ethereum_s_causal_graphsage"),
    ("Ethereum-P", "diam_ethereum_p_causal_graphsage"),
    ("Bitcoin-M", "diam_bitcoin_m_causal_graphsage"),
)


def diam_horizons(pred_root: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for display, directory in DIAM_DATASETS:
        groups: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {}
        for seed in SEEDS:
            for split in SPLITS:
                path = pred_root / directory / f"seed_{seed}_{split}.csv"
                if not path.is_file():
                    continue
                ids, y, score, prediction = _read_binary_predictions(path, "node_id")
                groups.setdefault(split, []).append((f"seed {seed}", ids, y))
                metrics = binary_metrics(y, score)
                metrics["f1_frozen_threshold"] = f1_at(y, prediction)
                rows.append({"dataset": display, "seed": seed, "split": split, **metrics})
        if groups:
            _check_alignment(groups, display)
    return pd.DataFrame(rows)


def plot_diam(summary: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.9), dpi=200, sharey=True)
    x = np.arange(len(SPLITS))
    labels = ["Val.", "Near", "Far"]
    for ax, (display, _) in zip(axes, DIAM_DATASETS, strict=True):
        part = summary[summary["dataset"] == display].set_index("split").reindex(SPLITS)
        ax.errorbar(
            x,
            part["ap_mean"],
            yerr=part["ap_sd"],
            color=PALETTE[0],
            linewidth=2,
            marker="o",
            markersize=4,
            capsize=2,
            label="AP",
        )
        ax.errorbar(
            x,
            part["roc_auc_mean"],
            yerr=part["roc_auc_sd"],
            color=PALETTE[1],
            linewidth=2,
            marker="s",
            markersize=4,
            capsize=2,
            label="ROC-AUC",
        )
        ax.plot(
            x,
            part["prevalence_mean"],
            color=TEXT_SECONDARY,
            linewidth=1.2,
            linestyle="--",
            label="Prevalence",
        )
        ax.set_xticks(x, labels)
        ax.set_title(display, fontsize=9, color=TEXT_PRIMARY)
        ax.set_ylim(0, 1.02)
        _style_axes(ax)
    axes[0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Bitcoin Temporal Graph
# ---------------------------------------------------------------------------

BTG_CLASSES: tuple[str, ...] = (
    "BET",
    "EXCHANGE",
    "GAMBLING",
    "INDIVIDUAL",
    "MINING",
    "PONZI",
    "RANSOMWARE",
)
BTG_CHECKPOINT_DIR = "results/checkpoints/btg_exact_causal_graphsage"
MAJORITY_CLASS = BTG_CLASSES.index("INDIVIDUAL")


def _as_float_array(values: object) -> npt.NDArray[np.float64]:
    """Normalize scikit-learn results typed as ``float | ndarray | None``."""
    return np.asarray(values, dtype=np.float64)


def _load_npz(path: Path, seed: int, split: str) -> dict[str, np.ndarray]:
    """Load a BTG evaluation archive and validate it before any conversion."""
    with np.load(path, allow_pickle=False) as archive:
        data = {key: np.asarray(archive[key]) for key in archive.files}
    missing = {
        "seed",
        "split",
        "completed",
        "targets",
        "probabilities",
        "predictions",
        "best_epoch",
    } - set(data)
    if missing:
        raise ValueError(f"Missing arrays {sorted(missing)} in {path}")
    k = len(BTG_CLASSES)
    targets, proba, pred = data["targets"], data["probabilities"], data["predictions"]
    for name, values in (("targets", targets), ("predictions", pred)):
        if values.ndim != 1 or values.size == 0 or not np.isfinite(values.astype(np.float64)).all():
            raise ValueError(f"{name} must be a non-empty finite vector in {path}")
        if not np.array_equal(values, np.round(values)) or values.min() < 0 or values.max() >= k:
            raise ValueError(f"{name} must be integer class indices in [0, {k}) in {path}")
    if proba.shape != (targets.size, k) or pred.size != targets.size:
        raise ValueError(f"probabilities must have shape (n, {k}) aligned with targets in {path}")
    proba64 = proba.astype(np.float64)
    if (
        not np.isfinite(proba64).all()
        or proba64.min() < 0
        or np.abs(proba64.sum(axis=1) - 1.0).max() > PROBABILITY_SUM_TOLERANCE
    ):
        raise ValueError(f"probabilities must be finite, non-negative and sum to 1 in {path}")
    if not np.array_equal(pred, proba64.argmax(axis=1)):
        raise ValueError(f"predictions differ from the argmax of probabilities in {path}")
    for name in ("seed", "completed", "best_epoch"):
        value = data[name]
        if value.ndim != 0 or not np.issubdtype(value.dtype, np.integer):
            raise ValueError(f"{name} must be an integer scalar in {path}")
    if int(data["seed"]) != seed or str(data["split"]) != split:
        raise ValueError(
            f"Archive metadata (seed={data['seed']}, split={data['split']}) "
            f"does not match {path.name}"
        )
    if int(data["completed"]) != targets.size or int(data["best_epoch"]) < 0:
        raise ValueError(
            f"completed must equal the number of rows and best_epoch must be non-negative in {path}"
        )
    return data


def _em_label_shift(
    probabilities: np.ndarray, source_prior: np.ndarray, iterations: int = 500
) -> tuple[np.ndarray, np.ndarray]:
    """Saerens et al. (2002) EM prior adjustment; uses no test labels."""
    source_prior = np.clip(source_prior, 1e-12, None)
    target_prior = source_prior.copy()
    adjusted = probabilities
    for _ in range(iterations):
        adjusted = probabilities * (target_prior / source_prior)
        adjusted /= adjusted.sum(axis=1, keepdims=True)
        new_prior = adjusted.mean(axis=0)
        if np.max(np.abs(new_prior - target_prior)) < 1e-10:
            target_prior = new_prior
            break
        target_prior = new_prior
    return adjusted, target_prior


def btg_analysis(checkpoint_dir: Path) -> dict[str, pd.DataFrame]:
    k = len(BTG_CLASSES)
    labels = list(range(k))
    per_seed: list[dict[str, object]] = []
    per_class: list[dict[str, object]] = []
    confusions: list[dict[str, object]] = []
    reference_targets: dict[str, np.ndarray] = {}
    for seed in SEEDS:
        validation_path = checkpoint_dir / f"seed_{seed}_validation_evaluation.npz"
        validation = (
            _load_npz(validation_path, seed, "validation") if validation_path.is_file() else None
        )
        for split in SPLITS:
            path = checkpoint_dir / f"seed_{seed}_{split}_evaluation.npz"
            if not path.is_file():
                continue
            data = _load_npz(path, seed, split)
            first = reference_targets.setdefault(split, data["targets"])
            if not np.array_equal(first, data["targets"]):
                raise ValueError(f"BTG labels of seed {seed} differ from the first seed in {split}")
            y: npt.NDArray[np.int64] = data["targets"].astype(np.int64)
            proba: npt.NDArray[np.float64] = data["probabilities"].astype(np.float64)
            pred: npt.NDArray[np.int64] = data["predictions"].astype(np.int64)
            present = [c for c in labels if np.any(y == c)]
            absent = [c for c in labels if c not in present]
            majority = np.full_like(y, MAJORITY_CLASS)
            p_raw, r_raw, f_raw, support_raw = precision_recall_fscore_support(
                y, pred, labels=labels, zero_division=0
            )
            class_precision = _as_float_array(p_raw)
            class_recall = _as_float_array(r_raw)
            class_f1 = _as_float_array(f_raw)
            class_support = _as_float_array(support_raw)
            f1_total = float(np.sum(class_f1))
            row: dict[str, object] = {
                "seed": seed,
                "split": split,
                "best_epoch": int(data["best_epoch"]),
                "n": int(y.size),
                "macro_f1_all7": float(
                    f1_score(y, pred, labels=labels, average="macro", zero_division=0)
                ),
                "macro_f1_present": float(
                    f1_score(y, pred, labels=present, average="macro", zero_division=0)
                ),
                "majority_macro_f1_all7": float(
                    f1_score(y, majority, labels=labels, average="macro", zero_division=0)
                ),
                "majority_macro_f1_present": float(
                    f1_score(y, majority, labels=present, average="macro", zero_division=0)
                ),
                "accuracy": float(np.mean(pred == y)),
                "majority_accuracy": float(np.mean(majority == y)),
                # Mean recall over classes present in y (as scikit-learn defines it),
                # computed directly so absent predicted classes raise no warning.
                "balanced_accuracy": float(np.mean(class_recall[present])),
                "correct_non_majority": int(np.sum((pred == y) & (y != MAJORITY_CLASS))),
                "non_majority_total": int(np.sum(y != MAJORITY_CLASS)),
                "predictions_of_absent_classes": int(np.isin(pred, absent).sum()) if absent else 0,
                "classes_never_predicted": ",".join(
                    BTG_CLASSES[c] for c in labels if not np.any(pred == c)
                ),
                # Share of the macro-F1 carried by the two largest per-class F1 values.
                "top2_class_share_of_macro_f1": float(np.sum(np.sort(class_f1)[-2:])) / f1_total
                if f1_total > 0
                else float("nan"),
            }
            errors: npt.NDArray[np.bool_] = np.not_equal(pred, y)
            if np.any(errors):
                error_confidence = np.max(proba[errors], axis=1)
                row["errors_with_max_prob_ge_0_9"] = float(
                    np.mean(np.greater_equal(error_confidence, 0.9))
                )
            else:
                row["errors_with_max_prob_ge_0_9"] = float("nan")
            if validation is not None and split != "validation":
                source_prior = validation["probabilities"].astype(np.float64).mean(axis=0)
                adjusted, target_prior = _em_label_shift(proba, source_prior)
                adjusted_pred = adjusted.argmax(axis=1)
                row["em_adjusted_macro_f1_all7"] = float(
                    f1_score(y, adjusted_pred, labels=labels, average="macro", zero_division=0)
                )
                row["em_adjusted_accuracy"] = float(np.mean(adjusted_pred == y))
                row["em_estimated_prior"] = ";".join(
                    f"{BTG_CLASSES[c]}={target_prior[c]:.4f}" for c in labels
                )
            per_seed.append(row)

            for c in labels:
                positives = y == c
                entry: dict[str, object] = {
                    "seed": seed,
                    "split": split,
                    "class": BTG_CLASSES[c],
                    "support": int(class_support[c]),
                    "predicted": int(np.sum(pred == c)),
                    "precision": float(class_precision[c]),
                    "recall": float(class_recall[c]),
                    "f1": float(class_f1[c]),
                    "prevalence": float(np.mean(positives)),
                }
                if 0 < positives.sum() < y.size:
                    entry["ovr_roc_auc"] = float(roc_auc_score(positives, proba[:, c]))
                    entry["ovr_ap"] = float(average_precision_score(positives, proba[:, c]))
                per_class.append(entry)

            matrix = confusion_matrix(y, pred, labels=labels)
            for i in labels:
                for j in labels:
                    confusions.append(
                        {
                            "seed": seed,
                            "split": split,
                            "true": BTG_CLASSES[i],
                            "predicted": BTG_CLASSES[j],
                            "count": int(matrix[i, j]),
                        }
                    )

    per_seed_frame = pd.DataFrame(per_seed)
    per_class_frame = pd.DataFrame(per_class)
    confusion_frame = pd.DataFrame(confusions)
    mean_confusion = (
        confusion_frame.groupby(["split", "true", "predicted"], as_index=False)["count"]
        .mean()
        .pivot_table(index=["split", "true"], columns="predicted", values="count")
        .reindex(columns=list(BTG_CLASSES))
        .reset_index()
    )
    class_summary = per_class_frame.groupby(["split", "class"], as_index=False, sort=False).agg(
        support=("support", "first"),
        predicted_mean=("predicted", "mean"),
        f1_mean=("f1", "mean"),
        recall_mean=("recall", "mean"),
        ovr_roc_auc_mean=("ovr_roc_auc", "mean"),
        ovr_ap_mean=("ovr_ap", "mean"),
        prevalence=("prevalence", "first"),
    )
    return {
        "per_seed": per_seed_frame,
        "per_class": per_class_frame,
        "class_summary": class_summary,
        "mean_confusion": mean_confusion,
    }


def plot_btg_confusion(mean_confusion: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), dpi=200)
    for ax, split in zip(axes, SPLITS, strict=True):
        part = (
            mean_confusion[mean_confusion["split"] == split]
            .set_index("true")
            .reindex(list(BTG_CLASSES))
        )
        values = part[list(BTG_CLASSES)].to_numpy(np.float64)
        row_sums = values.sum(axis=1, keepdims=True)
        normalized = np.divide(values, row_sums, out=np.zeros_like(values), where=row_sums > 0)
        ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
        short = [c[:4] for c in BTG_CLASSES]
        ax.set_xticks(range(len(short)), short, rotation=45, fontsize=7)
        ax.set_yticks(range(len(short)), short, fontsize=7)
        for i in range(len(short)):
            for j in range(len(short)):
                if values[i, j] >= 0.5:
                    ink = "white" if normalized[i, j] > 0.6 else TEXT_PRIMARY
                    ax.text(
                        j, i, f"{values[i, j]:.0f}", ha="center", va="center", fontsize=6, color=ink
                    )
        title = {"validation": "Validation", "test_near": "Near test", "test_far": "Far test"}[
            split
        ]
        ax.set_title(title, fontsize=9, color=TEXT_PRIMARY)
        ax.set_xlabel("Predicted", fontsize=8, color=TEXT_SECONDARY)
    axes[0].set_ylabel("True", fontsize=8, color=TEXT_SECONDARY)
    fig.suptitle(
        "BTG mean confusion matrices over five seeds (cell text: mean count; shade: row share)",
        fontsize=8,
        color=TEXT_SECONDARY,
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--out-dir", type=Path, default=None, help="Default: <project-root>/results/review_analysis"
    )
    parser.add_argument(
        "--modeling-index",
        type=Path,
        default=None,
        help="CSV with modeling_row_id,timestep (enables per-timestep and block bootstrap).",
    )
    parser.add_argument(
        "--novel-dir",
        type=Path,
        default=None,
        help="Directory with novel_wallet_<split>_ids.txt (default: <root>/__review__ if present).",
    )
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--rng-seed", type=int, default=20261207)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Continue when expected inputs are missing (recorded in run_info.json).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing into an existing, non-empty --out-dir.",
    )
    parser.add_argument(
        "--exploratory",
        action="store_true",
        help=(
            "Run without the modeling index or novel masks (row bootstrap; not the paper protocol)."
        ),
    )
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    matplotlib.use("Agg")

    root: Path = args.project_root.resolve()
    out: Path = (args.out_dir or root / "results/review_analysis").resolve()
    pred_root = root / "results/predictions"
    novel_dir = args.novel_dir or (root / "__review__" if (root / "__review__").is_dir() else None)
    modeling_index: Path | None = args.modeling_index.resolve() if args.modeling_index else None

    full_protocol = modeling_index is not None and novel_dir is not None
    if not full_protocol and not args.exploratory:
        raise ValueError(
            "The paper protocol needs --modeling-index and the novel-wallet masks "
            "(--novel-dir or <root>/__review__). "
            "Pass --exploratory for a row-bootstrap run that is not comparable "
            "with the published intervals."
        )
    if out.is_dir() and any(out.iterdir()) and not args.overwrite:
        raise FileExistsError(f"{out} is not empty; choose a new --out-dir or pass --overwrite")
    inputs = expected_inputs(root, novel_dir, modeling_index)
    missing = [path for path in inputs if not path.is_file()]
    if missing:
        listing = "\n  ".join(path.as_posix() for path in missing[:20])
        message = f"{len(missing)} of {len(inputs)} expected inputs are missing:\n  {listing}"
        if not args.allow_partial:
            raise FileNotFoundError(
                message + "\nPass --allow-partial to run on the available files."
            )
        warnings.warn(message, stacklevel=1)
    for sub in ("elliptic", "diam", "btg"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    report: list[str] = [
        "# Review analyses from archived predictions",
        "",
        "No model was trained or evaluated to produce these numbers.",
        "",
    ]

    # Elliptic++ ----------------------------------------------------------
    frames = load_elliptic(pred_root)
    if frames:
        novel = load_novel_masks(novel_dir)
        per_seed = elliptic_per_seed(frames, novel)
        per_seed.to_csv(out / "elliptic/per_seed_metrics.csv", index=False)
        summary = summarize(
            per_seed,
            ["model", "split", "scope"],
            ["prevalence", "ap", "roc_auc", "ap_normalized", "f1_frozen_threshold"],
        )
        summary.to_csv(out / "elliptic/seed_summary.csv", index=False)

        timesteps = load_timesteps(modeling_index)
        boot = elliptic_bootstrap(frames, timesteps, args.bootstrap, args.rng_seed)
        boot.to_csv(out / "elliptic/bootstrap_ci.csv", index=False)

        far = summary[(summary["split"] == "test_far") & (summary["scope"] == "temporal_all")]
        report += [
            "## Elliptic++ far test (temporal_all)",
            "",
            markdown_table(
                far[["model", "ap_mean", "ap_sd", "ap_median", "ap_min", "ap_max", "roc_auc_mean"]]
            ),
            "",
            "## Elliptic++ bootstrap 95% CI (seed-mean AP; paired difference = fusion minus model)",
            "",
            markdown_table(boot.round(4)),
            "",
        ]
        if timesteps is not None:
            per_step = elliptic_per_timestep(frames, timesteps)
            per_step.to_csv(out / "elliptic/per_timestep.csv", index=False)
            plot_per_timestep(per_step, out / "elliptic/ap_per_timestep.png")
            report += [
                "Per-timestep AP written to elliptic/per_timestep.csv "
                "(figure: ap_per_timestep.png).",
                "",
            ]
        else:
            report += [
                "Per-timestep analysis skipped: pass --modeling-index to enable it "
                "and the timestep-block bootstrap.",
                "",
            ]

    # DIAM ----------------------------------------------------------------
    diam = diam_horizons(pred_root)
    if not diam.empty:
        diam.to_csv(out / "diam/per_seed_horizons.csv", index=False)
        diam_summary = summarize(
            diam,
            ["dataset", "split"],
            ["prevalence", "ap", "roc_auc", "ap_lift", "ap_normalized", "f1_frozen_threshold"],
        )
        diam_summary.to_csv(out / "diam/horizon_summary.csv", index=False)
        plot_diam(diam_summary, out / "diam/ap_auc_prevalence.png")
        report += [
            "## DIAM datasets: AP vs ROC-AUC vs prevalence",
            "",
            markdown_table(
                diam_summary[
                    [
                        "dataset",
                        "split",
                        "prevalence_mean",
                        "ap_mean",
                        "roc_auc_mean",
                        "roc_auc_sd",
                        "ap_normalized_mean",
                    ]
                ]
            ),
            "",
        ]

    # BTG -----------------------------------------------------------------
    checkpoint_dir = root / BTG_CHECKPOINT_DIR
    if checkpoint_dir.is_dir():
        btg = btg_analysis(checkpoint_dir)
        for name, frame in btg.items():
            frame.to_csv(out / f"btg/{name}.csv", index=False)
        plot_btg_confusion(btg["mean_confusion"], out / "btg/mean_confusion.png")
        columns = [
            "seed",
            "split",
            "best_epoch",
            "macro_f1_all7",
            "majority_macro_f1_all7",
            "macro_f1_present",
            "accuracy",
            "majority_accuracy",
            "top2_class_share_of_macro_f1",
            "predictions_of_absent_classes",
            "classes_never_predicted",
            "em_adjusted_macro_f1_all7",
        ]
        available = [c for c in columns if c in btg["per_seed"].columns]
        report += [
            "## BTG per seed",
            "",
            markdown_table(btg["per_seed"][available]),
            "",
            "## BTG per class (mean over seeds)",
            "",
            markdown_table(btg["class_summary"]),
            "",
        ]

    (out / "review_summary.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    present = [path for path in inputs if path.is_file()]
    here = Path(__file__).resolve().parent
    outputs = [path for path in out.rglob("*") if path.is_file() and path.name != "run_info.json"]
    write_json(
        out / "run_info.json",
        {
            "project_root": str(root),
            "bootstrap": args.bootstrap,
            "rng_seed": args.rng_seed,
            "modeling_index": str(modeling_index),
            "novel_dir": str(novel_dir),
            "complete": not missing,
            "protocol": "full" if full_protocol else "exploratory",
            "elliptic_resampling": "timestep_blocks" if modeling_index is not None else "rows",
            "missing_inputs": [path.as_posix() for path in missing],
            "environment": environment_versions(),
            "code": hash_files(
                [here / "analyze_archived_predictions.py", here / "_review_common.py"], here
            ),
            "inputs": {
                (
                    path.relative_to(root) if path.is_relative_to(root) else path
                ).as_posix(): sha256_file(path)
                for path in present
            },
            "outputs": hash_files(outputs, out),
        },
    )
    print(f"Wrote review analyses to {out}")


if __name__ == "__main__":
    main()
