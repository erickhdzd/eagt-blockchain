"""Cheap, standalone mathematical probe; never reads or edits BTG project files."""

import numpy as np


def streamed_mean(
    features: np.ndarray, source: np.ndarray, target: np.ndarray, roots: np.ndarray, chunk: int
) -> np.ndarray:
    accum = np.zeros((len(roots), features.shape[1]), dtype=np.float64)
    degree = np.zeros(len(roots), dtype=np.int64)
    for start in range(0, len(source), chunk):
        stop = min(start + chunk, len(source))
        np.add.at(accum, target[start:stop], features[source[start:stop]].astype(np.float64))
        np.add.at(degree, target[start:stop], 1)
    return np.asarray(accum / np.maximum(degree, 1)[:, None], dtype=np.float32)


def materialized_mean(
    features: np.ndarray, source: np.ndarray, target: np.ndarray, roots: np.ndarray
) -> np.ndarray:
    accum = np.zeros((len(roots), features.shape[1]), dtype=np.float64)
    degree = np.zeros(len(roots), dtype=np.int64)
    np.add.at(accum, target, features[source].astype(np.float64))
    np.add.at(degree, target, 1)
    return np.asarray(accum / np.maximum(degree, 1)[:, None], dtype=np.float32)


def two_layer(
    features: np.ndarray,
    src1: np.ndarray,
    dst1: np.ndarray,
    roots1: np.ndarray,
    src2: np.ndarray,
    dst2: np.ndarray,
    roots2: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    r1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    r2: np.ndarray,
    chunk: int | None,
) -> np.ndarray:
    aggregate = (
        streamed_mean(features, src1, dst1, roots1, chunk)
        if chunk
        else materialized_mean(features, src1, dst1, roots1)
    )
    hidden = np.maximum(aggregate @ w1 + features[roots1] @ r1 + b1, 0)
    aggregate2 = (
        streamed_mean(hidden, src2, dst2, roots2, chunk)
        if chunk
        else materialized_mean(hidden, src2, dst2, roots2)
    )
    return np.asarray(np.maximum(aggregate2 @ w2 + hidden[roots2] @ r2 + b2, 0))


def main() -> None:
    rng = np.random.default_rng(42)
    for case in range(200):
        n = int(rng.integers(1, 101))
        m = int(rng.integers(1, 51))
        e1 = int(rng.integers(0, 1001))
        e2 = int(rng.integers(0, 501))
        features = rng.normal(size=(n, 3)).astype(np.float32)
        roots1 = rng.choice(n, size=m, replace=True)
        src1 = rng.integers(0, n, size=e1)
        dst1 = rng.integers(0, m, size=e1)
        roots2 = rng.integers(0, m, size=1)
        src2 = rng.integers(0, m, size=e2)
        dst2 = np.zeros(e2, dtype=np.int64)
        w1 = rng.normal(size=(3, 64)).astype(np.float32)
        r1 = rng.normal(size=(3, 64)).astype(np.float32)
        b1 = rng.normal(size=64).astype(np.float32)
        w2 = rng.normal(size=(64, 32)).astype(np.float32)
        r2 = rng.normal(size=(64, 32)).astype(np.float32)
        b2 = rng.normal(size=32).astype(np.float32)
        args = (features, src1, dst1, roots1, src2, dst2, roots2, w1, b1, r1, w2, b2, r2)
        baseline = two_layer(*args, chunk=None)
        for chunk in (1, 3, 17, 128):
            result = two_layer(*args, chunk=chunk)
            if not np.allclose(baseline, result, rtol=1e-6, atol=1e-5):
                raise AssertionError(f"Mismatch case={case} chunk={chunk}")
    print("Synthetic two-layer mean-aggregation equivalence: PASS (200 cases x 4 chunk sizes)")
    print("Zero-degree roots, repeated incidences, and empty edge lists included")
    print("Training: NONE; GPU: NONE; project files modified: NONE")


if __name__ == "__main__":
    main()
