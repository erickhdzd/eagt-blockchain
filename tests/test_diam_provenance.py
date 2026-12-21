"""Regression tests for BTG evaluation provenance and persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.training import diam
from src.utils.reproducibility import file_sha256


def test_checkpoint_identity(tmp_path: Path) -> None:
    path = tmp_path / "evaluation.npz"
    probabilities = np.eye(7, dtype=np.float32)[:2]
    diam._btg_save_evaluation_checkpoint(
        path,
        seed=42,
        split="validation",
        completed=2,
        best_epoch=1,
        best_macro_f1=0.5,
        targets=[0, 1],
        predictions=[0, 1],
        probabilities=[probabilities],
        model_sha256="model",
        observations_sha256="order",
    )
    original = path.read_bytes()
    for model, order in (("model", "order"), ("other", "order"), ("model", "other")):

        def load(
            model_hash: str, order_hash: str
        ) -> tuple[int, list[int], list[int], list[np.ndarray]]:
            return diam._btg_load_evaluation_checkpoint(
                path,
                seed=42,
                split="validation",
                observation_count=2,
                best_epoch=1,
                best_macro_f1=0.5,
                model_sha256=model_hash,
                observations_sha256=order_hash,
                expected_targets=np.asarray([0, 1]),
            )

        if model == "model" and order == "order":
            assert load(model, order)[0] == 2
        else:
            with pytest.raises(diam.DiamError):
                load(model, order)
        assert path.read_bytes() == original


def test_probability_contract() -> None:
    targets = np.asarray([0])
    good = np.eye(7, dtype=np.float32)[:1]
    diam._validate_evaluation_arrays(targets, targets, good)
    for bad in (good.reshape(-1), good * 0.5, good * np.nan, -good):
        with pytest.raises(diam.DiamError):
            diam._validate_evaluation_arrays(targets, targets, bad)


def test_model_fingerprint() -> None:
    model = torch.nn.Linear(3, 2)
    before = diam._model_fingerprint(model)
    with torch.no_grad():
        model.weight.add_(1)
    assert diam._model_fingerprint(model) != before


def test_idempotent_rows() -> None:
    metrics: list[dict[str, object]] = []
    classes: list[dict[str, object]] = []
    predictions: list[dict[str, object]] = []
    observations = (diam.BtgObservation(1, 2, "BET", "validation"),)
    for seed in (42, 123, 42):
        diam._btg_append_evaluation_rows(
            seed=seed,
            split="validation",
            observations=observations,
            targets=np.asarray([0]),
            predictions=np.asarray([0]),
            probabilities=np.eye(7, dtype=np.float32)[:1],
            best_epoch=1,
            best_macro_f1=0.5,
            metric_rows=metrics,
            class_rows=classes,
            prediction_rows=predictions,
        )
    assert len(metrics) == len(predictions) == 2
    assert len(classes) == 14
    assert {row["seed"] for row in metrics} == {42, 123}


def test_derived_index_integrity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(vars(diam), "PROJECT_ROOT", tmp_path)
    path = tmp_path / "index.u32"
    path.write_bytes(b"1234")
    entries = [(Path("index.u32"), file_sha256(path))]
    diam._verify_derived_indices(entries)
    path.write_bytes(b"4321")
    with pytest.raises(diam.DiamError):
        diam._verify_derived_indices(entries)
    assert path.read_bytes() == b"4321"
    path.unlink()
    with pytest.raises(diam.DiamError):
        diam._verify_derived_indices(entries)
    assert not path.exists()


def test_cache_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    from dataclasses import replace

    monkeypatch.setitem(vars(diam), "PROJECT_ROOT", tmp_path)
    spec = replace(diam.DATASETS[diam.DatasetName.ETHEREUM_S], split_counts={"train": 2})
    data = diam.DiamData(
        spec,
        torch.empty((2, 0), dtype=torch.int64),
        torch.empty(0),
        torch.tensor([0, 1]),
        torch.tensor([0.1, 0.2]),
        (0.3, 0.6, 0.9),
    )
    masks = {"train": torch.tensor([True, True])}
    root = diam._cache_root(spec)
    path = root / "train/batch_000.pt"
    batch = diam.CausalBatch(
        torch.zeros((2, 3)),
        torch.empty((2, 0), dtype=torch.int64),
        torch.tensor([0, 1]),
        torch.tensor([0, 1]),
        2,
        0,
        False,
    )
    descriptor = diam._save_batch(batch, path)
    assert torch.equal(diam._load_batch(descriptor).targets, batch.targets)
    prepared = diam.PreparedSplit(
        np.asarray([0, 1], dtype=np.int64),
        np.asarray([0, 1], dtype=np.int8),
        data.last_time.to(torch.float64).numpy(),
    )
    manifest = {
        "contract": diam._cache_contract(data, False),
        "files": {"train/batch_000.pt": file_sha256(path)},
        "splits": {"train": diam._cache_split_fingerprint(prepared)},
    }
    (root / "provenance.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert diam._existing_cached_batches(data, masks) is not None
    with pytest.raises(diam.DiamError):
        diam._existing_cached_batches(replace(data, cutoffs=(0.4, 0.6, 0.9)), masks)
    with pytest.raises(diam.DiamError):
        diam._existing_cached_batches(replace(data, last_time=data.last_time + 1), masks)
    with pytest.raises(diam.DiamError):
        diam._prepare_cached_batches(data, masks)
    original = path.read_bytes()
    path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(diam.DiamError):
        diam._existing_cached_batches(data, masks)


def test_atomic_checkpoint_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "evaluation.npz"
    path.write_bytes(b"previous artifact")

    def fail(*_args: object, **_kwargs: object) -> None:
        raise OSError("simulated write failure")

    monkeypatch.setitem(vars(np), "savez", fail)
    with pytest.raises(OSError, match="simulated write failure"):
        diam._btg_save_evaluation_checkpoint(
            path,
            seed=42,
            split="validation",
            completed=1,
            best_epoch=1,
            best_macro_f1=0.5,
            targets=[0],
            predictions=[0],
            probabilities=[np.eye(7, dtype=np.float32)[:1]],
            model_sha256="model",
            observations_sha256="order",
        )
    assert path.read_bytes() == b"previous artifact"
