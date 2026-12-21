"""Degree-only and one-hop-aggregate baselines for the DIAM datasets and BTG.

Answers the reviewer question the manuscript cannot answer today: does exact
two-layer GraphSAGE beat a classifier that sees only the same censored degree
inputs (node block), or those inputs plus their one-hop aggregates (hop1 block)?

No GraphSAGE model is trained or evaluated. Splits, cutoffs and censoring are
rebuilt from the frozen contracts in ``src.training.diam`` and checked against
the audited split counts before any model is fitted.

Run from the project root (same environment as diam.py):

    python -m scripts.review.degree_baselines diam --dataset all
    python -m scripts.review.degree_baselines btg

Outputs go to ``results/review_baselines/<dataset>/``:
    features.npz            cached features (delete to recompute)
    per_seed_metrics.csv    every model x feature set x seed x split
    summary.csv             mean, SD, median, min, max over seeds
    comparison.md           baselines next to the archived GraphSAGE metrics
Archived GraphSAGE results are only read.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterator, Mapping
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from scripts.review._review_common import (
    SEEDS,
    SPLITS,
    markdown_table,
    summarize,
    write_json,
)
from scripts.review.censored_degree_features import (
    HOP1_FEATURES,
    NODE_FEATURES,
    HopAccumulator,
    build_censored_graph,
    target_features,
)
from src.training.classical_common import (
    build_model,
    evaluate_scores,
    load_yaml,
    required_mapping,
    select_threshold,
)
from src.training.diam import (
    BTG_CLASS_TO_INDEX,
    BTG_MANIFEST_PATH,
    BTG_MAX_ALIAS,
    BTG_OFFSETS_PATH,
    BTG_PRIMARY_CLASSES,
    BTG_PRIMARY_SPLIT_COUNTS,
    BTG_SORTED_NEIGHBOR_PATH,
    BTG_SORTED_OUT_PREFIX_PATH,
    BTG_SORTED_REVEAL_PATH,
    DATASETS,
    QUANTILES,
    DatasetName,
    DatasetSpec,
)
from src.utils.paths import PROJECT_ROOT
from src.utils.reproducibility import file_sha256, set_global_seed

ALL_SPLITS: tuple[str, ...] = ("train", *SPLITS)
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "node_degree": NODE_FEATURES,
    "node_plus_hop1": NODE_FEATURES + HOP1_FEATURES,
}
MODEL_NAMES: tuple[str, ...] = ("logistic_regression", "random_forest", "hist_gradient_boosting")
REFERENCE_CONFIG = Path("configs/experiments/classical_baselines.yaml")
OUTPUT_ROOT = Path("results/review_baselines")
DIAM_GRAPHSAGE_METRICS: dict[DatasetName, Path] = {
    DatasetName.ETHEREUM_S: Path("results/metrics/diam_ethereum_s_causal_graphsage.csv"),
    DatasetName.ETHEREUM_P: Path("results/metrics/diam_ethereum_p_causal_graphsage.csv"),
    DatasetName.BITCOIN_M: Path("results/metrics/diam_bitcoin_m_causal_graphsage.csv"),
}
BTG_GRAPHSAGE_METRICS = Path("results/metrics/btg_exact_causal_graphsage.csv")
BTG_NEIGHBOR_CHUNK = 5_000_000
BTG_PROGRESS_EVERY = 250


class ReviewBaselineError(RuntimeError):
    """Raised when a frozen contract does not match the rebuilt data."""


# ---------------------------------------------------------------------------
# Shared model loop
# ---------------------------------------------------------------------------


def _model_configs() -> Mapping[str, object]:
    reference = load_yaml(PROJECT_ROOT / REFERENCE_CONFIG)
    return required_mapping(reference, "models")


def _iter_fits(
    frames: Mapping[str, pd.DataFrame],
    target_column: str,
) -> Iterator[tuple[str, str, int, Pipeline, float]]:
    """Yield (feature_set, model_name, seed, fitted_model, fit_seconds)."""
    models = _model_configs()
    train = frames["train"]
    for feature_set, columns in FEATURE_SETS.items():
        for model_name in MODEL_NAMES:
            config = models.get(model_name)
            if not isinstance(config, Mapping):
                raise ReviewBaselineError(f"Missing reference configuration for {model_name}.")
            for seed in SEEDS:
                set_global_seed(seed)
                model = build_model(model_name, config, seed=seed, predictors=list(columns))
                start = time.perf_counter()
                model.fit(train[list(columns)], train[target_column].to_numpy())
                yield feature_set, model_name, seed, model, time.perf_counter() - start


# ---------------------------------------------------------------------------
# DIAM
# ---------------------------------------------------------------------------


def _load_diam_graph(spec: DatasetSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load edges, times and labels after verifying the audited digest."""
    path = PROJECT_ROOT / spec.path
    digest = file_sha256(path)
    if digest != spec.sha256:
        raise ReviewBaselineError(f"{spec.display_name} SHA-256 changed: {digest}")
    if spec.storage_format == "numpy_npz":
        with np.load(path, allow_pickle=False) as raw:
            edge_index = np.asarray(raw["edge_index"], dtype=np.int64)
            edge_attr = np.asarray(raw["edge_attr"])
            labels = np.asarray(raw["y"])
    else:
        # Same audited loader policy as diam.py (PyG Data object, digest-checked above).
        raw_data = torch.load(path, map_location="cpu", weights_only=False)
        edge_index = raw_data.edge_index.numpy().astype(np.int64)
        edge_attr = raw_data.edge_attr.numpy()
        labels = raw_data.y.numpy()
    edge_time = np.ascontiguousarray(edge_attr[:, spec.timestamp_column])
    return edge_index[0], edge_index[1], edge_time, labels.astype(np.int64)


def _diam_splits(
    spec: DatasetSpec, src: np.ndarray, dst: np.ndarray, edge_time: np.ndarray, labels: np.ndarray
) -> pd.DataFrame:
    """Rebuild last-incident observation times and quantile splits, then verify them."""
    last_time = np.full(spec.nodes, -np.inf, dtype=edge_time.dtype)
    np.maximum.at(last_time, src, edge_time)
    np.maximum.at(last_time, dst, edge_time)
    labeled = np.flatnonzero((labels == 0) | (labels == 1))
    times = last_time[labeled]
    # Same operator and dtype as diam.py: torch.quantile with linear interpolation.
    times_tensor = torch.from_numpy(np.ascontiguousarray(times))
    quantile_values = torch.quantile(
        times_tensor, torch.tensor(QUANTILES, dtype=times_tensor.dtype)
    )
    cutoffs = np.asarray(quantile_values.tolist(), dtype=edge_time.dtype)
    if not (cutoffs[0] < cutoffs[1] < cutoffs[2]):
        raise ReviewBaselineError(f"{spec.display_name} cutoffs are not increasing: {cutoffs}")
    if spec.expected_cutoffs is not None and not np.allclose(
        cutoffs, spec.expected_cutoffs, atol=1e-6, rtol=0
    ):
        raise ReviewBaselineError(
            f"{spec.display_name} cutoffs differ from the frozen contract: {cutoffs}"
        )
    train_end, validation_end, near_end = cutoffs
    split = np.where(
        times <= train_end,
        "train",
        np.where(
            times <= validation_end,
            "validation",
            np.where(times <= near_end, "test_near", "test_far"),
        ),
    )
    frame = pd.DataFrame(
        {
            "node_id": labeled,
            "observation_time": times,
            "target": labels[labeled].astype(np.int8),
            "split": split,
        }
    )
    actual = frame["split"].value_counts().to_dict()
    if actual != spec.split_counts:
        raise ReviewBaselineError(
            f"{spec.display_name} split counts differ: {actual} vs {spec.split_counts}"
        )
    return frame


def _diam_features(spec: DatasetSpec, out_dir: Path) -> pd.DataFrame:
    cache = out_dir / "features.npz"
    columns = list(NODE_FEATURES + HOP1_FEATURES)
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as data:
            frame = pd.DataFrame(data["features"], columns=columns)
            frame["node_id"] = data["node_id"]
            frame["observation_time"] = data["observation_time"]
            frame["target"] = data["target"]
            frame["split"] = data["split"].astype(str)
        print(f"[{spec.display_name}] loaded cached features from {cache}", flush=True)
        return frame

    start = time.perf_counter()
    src, dst, edge_time, labels = _load_diam_graph(spec)
    observations = _diam_splits(spec, src, dst, edge_time, labels)
    graph = build_censored_graph(src, dst, edge_time, spec.nodes)
    features = target_features(
        graph, observations["node_id"].to_numpy(), observations["observation_time"].to_numpy()
    )
    frame = pd.concat(
        [pd.DataFrame(features, columns=columns), observations.reset_index(drop=True)], axis=1
    )
    np.savez_compressed(
        cache,
        features=features,
        node_id=observations["node_id"].to_numpy(),
        observation_time=observations["observation_time"].to_numpy(),
        target=observations["target"].to_numpy(),
        split=observations["split"].to_numpy().astype("U10"),
    )
    print(
        f"[{spec.display_name}] features for {len(frame):,} observations "
        f"in {time.perf_counter() - start:.1f}s",
        flush=True,
    )
    return frame


def _graphsage_diam_reference(dataset: DatasetName) -> pd.DataFrame:
    path = PROJECT_ROOT / DIAM_GRAPHSAGE_METRICS[dataset]
    if not path.is_file():
        return pd.DataFrame()
    data = pd.read_csv(path)
    data = data[data["evaluation_scope"] == "temporal_all"]
    data = data.drop_duplicates(["seed", "split"], keep="last")
    return summarize(
        data.assign(model="GraphSAGE (archived)", feature_set="exact 2-layer"),
        ["model", "feature_set", "split"],
        ["pr_auc", "roc_auc", "f1"],
    )


def run_diam(dataset: DatasetName) -> None:
    spec = DATASETS[dataset]
    out_dir = PROJECT_ROOT / OUTPUT_ROOT / dataset.value
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = _diam_features(spec, out_dir)
    frames = {split: frame[frame["split"] == split].reset_index(drop=True) for split in ALL_SPLITS}

    rows: list[dict[str, object]] = []
    for feature_set, model_name, seed, model, fit_seconds in _iter_fits(frames, "target"):
        columns = list(FEATURE_SETS[feature_set])
        far_ap = float("nan")
        scores = {split: model.predict_proba(frames[split][columns])[:, 1] for split in SPLITS}
        threshold = select_threshold(
            frames["validation"]["target"].to_numpy(), scores["validation"]
        )
        for split in SPLITS:
            y = frames[split]["target"].to_numpy()
            metric = evaluate_scores(
                model_name=model_name,
                seed=seed,
                split=split,
                evaluation_scope="temporal_all",
                y_true=y,
                scores=scores[split],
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
            if split == "test_far":
                far_ap = float(metric.pr_auc)
        print(
            f"[{spec.display_name}] {feature_set} {model_name} seed={seed} far AP={far_ap:.4f}",
            flush=True,
        )

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(out_dir / "per_seed_metrics.csv", index=False)
    summary = summarize(
        per_seed,
        ["model", "feature_set", "split"],
        ["prevalence", "pr_auc", "roc_auc", "f1", "ap_normalized"],
    )
    summary.to_csv(out_dir / "summary.csv", index=False)

    reference = _graphsage_diam_reference(dataset)
    columns = [
        "model",
        "feature_set",
        "split",
        "pr_auc_mean",
        "pr_auc_sd",
        "roc_auc_mean",
        "f1_mean",
    ]
    table = pd.concat(
        [summary[columns], reference[columns] if not reference.empty else None], ignore_index=True
    )
    table["split"] = pd.Categorical(table["split"], SPLITS, ordered=True)
    table = table.sort_values(["split", "pr_auc_mean"], ascending=[True, False])
    (out_dir / "comparison.md").write_text(
        f"# {spec.display_name}: degree baselines vs archived GraphSAGE\n\n"
        + markdown_table(table)
        + "\n",
        encoding="utf-8",
    )
    write_json(
        out_dir / "run_info.json",
        {
            "dataset": dataset.value,
            "feature_sets": FEATURE_SETS,
            "models": MODEL_NAMES,
            "seeds": SEEDS,
        },
    )
    print((out_dir / "comparison.md").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# BTG (read-only memmaps of the existing derived index)
# ---------------------------------------------------------------------------


def _load_btg_observations() -> pd.DataFrame:
    """Primary seven-class observations from the manifest, checked against the frozen counts."""
    with (PROJECT_ROOT / BTG_MANIFEST_PATH).open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    records = manifest["labeled_observations"]["records"]
    frame = pd.DataFrame([r for r in records if bool(r["primary_7_class"])])[
        ["alias", "observation_time", "label", "split"]
    ]
    counts = frame["split"].value_counts().to_dict()
    if counts != BTG_PRIMARY_SPLIT_COUNTS:
        raise ReviewBaselineError(f"BTG split counts differ: {counts}")
    frame["target"] = frame["label"].map(BTG_CLASS_TO_INDEX).astype(np.int64)
    frame["alias"] = frame["alias"].astype(np.int64)
    frame["observation_time"] = frame["observation_time"].astype(np.int64)
    return frame.sort_values(["observation_time", "alias"], kind="stable").reset_index(drop=True)


class BtgReader:
    """Minimal read-only view over the derived BTG incidence index."""

    def __init__(self) -> None:
        root = PROJECT_ROOT
        required = (
            BTG_OFFSETS_PATH,
            BTG_SORTED_REVEAL_PATH,
            BTG_SORTED_OUT_PREFIX_PATH,
            BTG_SORTED_NEIGHBOR_PATH,
            BTG_MANIFEST_PATH,
        )
        for relative in required:
            if not (root / relative).is_file():
                raise ReviewBaselineError(
                    f"BTG derived index file is missing: {relative} (this script never rebuilds it)"
                )
        self.offsets = np.memmap(root / BTG_OFFSETS_PATH, dtype="<u8", mode="r")
        self.reveal = np.memmap(root / BTG_SORTED_REVEAL_PATH, dtype="<u4", mode="r")
        self.out_prefix = np.memmap(root / BTG_SORTED_OUT_PREFIX_PATH, dtype="<u4", mode="r")
        self.neighbor = np.memmap(root / BTG_SORTED_NEIGHBOR_PATH, dtype="<u4", mode="r")
        if self.offsets.size != BTG_MAX_ALIAS + 2:
            raise ReviewBaselineError("BTG offsets size changed.")

    def prefix(self, aliases: np.ndarray, cutoff: int) -> tuple[np.ndarray, np.ndarray]:
        """Segment starts and the number of incidences with reveal <= cutoff (vectorized)."""
        aliases = aliases.astype(np.int64)
        order = np.argsort(aliases, kind="stable")
        sorted_aliases = aliases[order]
        starts = np.asarray(self.offsets[sorted_aliases], dtype=np.int64)
        stops = np.asarray(self.offsets[sorted_aliases + 1], dtype=np.int64)
        low, high = starts.copy(), stops.copy()
        active = np.flatnonzero(low < high)
        while active.size:
            middle = low[active] + np.floor_divide(high[active] - low[active], 2)
            right = np.asarray(self.reveal[middle], dtype=np.int64) <= cutoff
            low[active[right]] = middle[right] + 1
            high[active[~right]] = middle[~right]
            active = active[low[active] < high[active]]
        result_starts = np.empty_like(starts)
        result_counts = np.empty_like(starts)
        result_starts[order] = starts
        result_counts[order] = low - starts
        return result_starts, result_counts

    def degrees(self, aliases: np.ndarray, cutoff: int) -> tuple[np.ndarray, np.ndarray]:
        starts, counts = self.prefix(aliases, cutoff)
        out_degree = np.zeros(aliases.size, dtype=np.float64)
        eligible = counts > 0
        if np.any(eligible):
            out_degree[eligible] = np.asarray(
                self.out_prefix[starts[eligible] + counts[eligible] - 1], dtype=np.float64
            )
        return out_degree, counts.astype(np.float64) - out_degree

    def target_row(self, alias: int, cutoff: int) -> np.ndarray:
        center = np.array([alias], dtype=np.int64)
        out_degree, in_degree = self.degrees(center, cutoff)
        starts, counts = self.prefix(center, cutoff)
        accumulator = HopAccumulator()
        start, count = int(starts[0]), int(counts[0])
        for offset in range(0, count, BTG_NEIGHBOR_CHUNK):
            length = min(BTG_NEIGHBOR_CHUNK, count - offset)
            block = np.asarray(
                self.neighbor[start + offset : start + offset + length], dtype=np.int64
            )
            unique, multiplicity = np.unique(block, return_counts=True)
            n_out, n_in = self.degrees(unique, cutoff)
            accumulator.add(unique, multiplicity, n_out, n_in)
        node = np.array(
            [
                np.log1p(out_degree[0]),
                np.log1p(in_degree[0]),
                np.log1p(out_degree[0] + in_degree[0]),
            ]
        )
        return np.concatenate((node, accumulator.features()))


def _btg_features(out_dir: Path) -> pd.DataFrame:
    """Compute (resumably) the nine features for every BTG observation."""
    reader = BtgReader()
    observations = _load_btg_observations()
    columns = list(NODE_FEATURES + HOP1_FEATURES)
    partial = out_dir / "features_partial.csv"
    final = out_dir / "features.csv"
    if final.is_file():
        return pd.read_csv(final)
    done_keys: set[tuple[int, int]] = set()
    if partial.is_file():
        done = pd.read_csv(partial)
        done_aliases: list[int] = done["alias"].to_numpy(dtype=np.int64).tolist()
        done_times: list[int] = done["observation_time"].to_numpy(dtype=np.int64).tolist()
        done_keys = set(zip(done_aliases, done_times, strict=True))
    all_aliases: list[int] = observations["alias"].to_numpy(dtype=np.int64).tolist()
    all_times: list[int] = observations["observation_time"].to_numpy(dtype=np.int64).tolist()
    pending = [key for key in zip(all_aliases, all_times, strict=True) if key not in done_keys]
    print(f"[BTG] {len(done_keys):,} cached, {len(pending):,} pending", flush=True)
    buffer: list[dict[str, float]] = []
    start = time.perf_counter()
    for position, (alias, cutoff) in enumerate(pending, start=1):
        values = reader.target_row(alias, cutoff)
        buffer.append(
            {
                "alias": alias,
                "observation_time": cutoff,
                **dict(zip(columns, values.tolist(), strict=True)),
            }
        )
        if position % BTG_PROGRESS_EVERY == 0 or position == len(pending):
            pd.DataFrame(buffer).to_csv(
                partial, mode="a", header=not partial.is_file(), index=False
            )
            buffer.clear()
            rate = position / max(time.perf_counter() - start, 1e-9)
            print(f"[BTG] {position:,}/{len(pending):,} observations ({rate:.1f}/s)", flush=True)
    features = pd.read_csv(partial).drop_duplicates(["alias", "observation_time"], keep="last")
    frame = observations.merge(
        features, on=["alias", "observation_time"], how="left", validate="one_to_one"
    )
    if frame[columns].isna().any().any():
        raise ReviewBaselineError("Some BTG observations lack features.")
    frame.to_csv(final, index=False)
    return frame


def run_btg() -> None:
    out_dir = PROJECT_ROOT / OUTPUT_ROOT / "bitcoin-temporal-graph"
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = _btg_features(out_dir)
    frames = {split: frame[frame["split"] == split].reset_index(drop=True) for split in ALL_SPLITS}
    labels = list(range(len(BTG_PRIMARY_CLASSES)))
    majority = BTG_CLASS_TO_INDEX["INDIVIDUAL"]

    rows: list[dict[str, object]] = []
    confusions: list[dict[str, object]] = []
    for feature_set, model_name, seed, model, fit_seconds in _iter_fits(frames, "target"):
        columns = list(FEATURE_SETS[feature_set])
        far_macro_f1 = float("nan")
        for split in SPLITS:
            y = frames[split]["target"].to_numpy(dtype=np.int64)
            proba = model.predict_proba(frames[split][columns])
            classes = list(model.classes_)
            full = np.zeros((y.size, len(labels)))
            full[:, classes] = proba
            pred = full.argmax(axis=1)
            present = [c for c in labels if np.any(y == c)]
            macro_f1_all7 = float(
                f1_score(y, pred, labels=labels, average="macro", zero_division=0)
            )
            if split == "test_far":
                far_macro_f1 = macro_f1_all7
            entry: dict[str, object] = {
                "model": model_name,
                "feature_set": feature_set,
                "seed": seed,
                "split": split,
                "macro_f1_all7": macro_f1_all7,
                "macro_f1_present": f1_score(
                    y, pred, labels=present, average="macro", zero_division=0
                ),
                "majority_macro_f1_all7": f1_score(
                    y, np.full_like(y, majority), labels=labels, average="macro", zero_division=0
                ),
                "accuracy": float(np.mean(pred == y)),
                "balanced_accuracy": balanced_accuracy_score(y, pred),
                "fit_seconds": fit_seconds,
            }
            for c in labels:
                name = BTG_PRIMARY_CLASSES[c]
                entry[f"f1_{name}"] = f1_score(y == c, pred == c, zero_division=0)
                if 0 < np.sum(y == c) < y.size:
                    entry[f"ovr_auc_{name}"] = roc_auc_score(y == c, full[:, c])
                    entry[f"ovr_ap_{name}"] = average_precision_score(y == c, full[:, c])
            rows.append(entry)
            matrix = confusion_matrix(y, pred, labels=labels)
            for i in labels:
                for j in labels:
                    confusions.append(
                        {
                            "model": model_name,
                            "feature_set": feature_set,
                            "seed": seed,
                            "split": split,
                            "true": BTG_PRIMARY_CLASSES[i],
                            "predicted": BTG_PRIMARY_CLASSES[j],
                            "count": int(matrix[i, j]),
                        }
                    )
        print(
            f"[BTG] {feature_set} {model_name} seed={seed} far macro-F1={far_macro_f1:.4f}",
            flush=True,
        )

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(out_dir / "per_seed_metrics.csv", index=False)
    pd.DataFrame(confusions).to_csv(out_dir / "confusion_counts.csv", index=False)
    value_columns = [
        c
        for c in per_seed.columns
        if c.startswith(("macro_", "majority_", "accuracy", "balanced_", "f1_", "ovr_"))
    ]
    summary = summarize(per_seed, ["model", "feature_set", "split"], value_columns)
    summary.to_csv(out_dir / "summary.csv", index=False)

    reference_path = PROJECT_ROOT / BTG_GRAPHSAGE_METRICS
    tables = [
        summary[
            [
                "model",
                "feature_set",
                "split",
                "macro_f1_all7_mean",
                "macro_f1_all7_sd",
                "accuracy_mean",
                "majority_macro_f1_all7_mean",
            ]
        ]
    ]
    if reference_path.is_file():
        archived = pd.read_csv(reference_path).drop_duplicates(["seed", "split"], keep="last")
        archived = archived.rename(columns={"macro_f1": "macro_f1_all7"}).assign(
            model="GraphSAGE (archived)", feature_set="exact 2-layer"
        )
        ref = summarize(archived, ["model", "feature_set", "split"], ["macro_f1_all7", "accuracy"])
        tables.append(
            ref[
                [
                    "model",
                    "feature_set",
                    "split",
                    "macro_f1_all7_mean",
                    "macro_f1_all7_sd",
                    "accuracy_mean",
                ]
            ]
        )
    table = pd.concat(tables, ignore_index=True)
    table["split"] = pd.Categorical(table["split"], SPLITS, ordered=True)
    table = table.sort_values(["split", "macro_f1_all7_mean"], ascending=[True, False])
    (out_dir / "comparison.md").write_text(
        "# BTG: degree baselines vs archived GraphSAGE\n\n" + markdown_table(table) + "\n",
        encoding="utf-8",
    )
    print((out_dir / "comparison.md").read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    diam = sub.add_parser("diam", help="Ethereum-S, Ethereum-P and Bitcoin-M")
    diam.add_argument(
        "--dataset", choices=["all", "ethereum-s", "ethereum-p", "bitcoin-m"], default="all"
    )
    sub.add_parser("btg", help="Bitcoin Temporal Graph seven-class task")
    args = parser.parse_args()
    if args.command == "diam":
        names = (
            [DatasetName.ETHEREUM_S, DatasetName.ETHEREUM_P, DatasetName.BITCOIN_M]
            if args.dataset == "all"
            else [DatasetName(args.dataset)]
        )
        for name in names:
            run_diam(name)
    else:
        run_btg()


if __name__ == "__main__":
    main()
