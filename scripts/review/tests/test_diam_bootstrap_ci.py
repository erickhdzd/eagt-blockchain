"""Synthetic metric and input checks; no model training."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.review.diam_bootstrap_ci import metrics, read_scores, split_metrics, structure


class BootstrapTests(unittest.TestCase):
    def test_weighted_metrics(self) -> None:
        rng = np.random.default_rng(42)
        for _ in range(100):
            y = np.r_[0, 1, rng.integers(0, 2, 28)]
            score = rng.integers(0, 5, 30).astype(float)
            w = np.r_[1, 1, rng.integers(0, 5, 28)].astype(float)
            p = np.average(y, weights=w)
            expected = [average_precision_score(y, score, sample_weight=w)]
            for q in (0.10, 0.01):
                expected.append(
                    average_precision_score(
                        y, score, sample_weight=w * np.where(y == 1, q / p, (1 - q) / (1 - p))
                    )
                )
            expected.append(roc_auc_score(y, score, sample_weight=w))
            np.testing.assert_allclose(
                metrics(structure(y, score), w[None, :])[0],
                np.asarray(expected, dtype=np.float64),
                atol=1e-12,
                rtol=1e-12,
            )

    def test_replicates_and_degenerate_draws(self) -> None:
        y = np.array([0, 1])
        s = np.array([0.2, 0.8])
        point, draws, rejected = split_metrics(y, [s, s], 53, np.random.default_rng(42))
        self.assertEqual(draws.shape, (53, 4))
        self.assertGreater(rejected, 0)
        np.testing.assert_allclose(point, 1)
        np.testing.assert_allclose(draws, 1)
        with self.assertRaises(ValueError):
            split_metrics(np.array([0, 0]), [s], 53, np.random.default_rng(42))
        with self.assertRaises(ValueError):
            split_metrics(y, [s], 0, np.random.default_rng(42))

    def test_invalid_input(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scores.csv"
            for ids, labels, scores in [
                ([1, 1], [0, 1], [0.1, 0.9]),
                ([1, 2], [0, 2], [0.1, 0.9]),
                ([1, 2], [0, 1], [0.1, np.inf]),
            ]:
                pd.DataFrame({"node_id": ids, "target": labels, "score": scores}).to_csv(
                    path, index=False
                )
                with self.assertRaises(ValueError):
                    read_scores(path, "node_id")
            pd.DataFrame({"node_id": [2, 1], "target": [1, 0], "score": [0.9, 0.1]}).to_csv(
                path, index=False
            )
            self.assertEqual(read_scores(path, "node_id").node_id.tolist(), [1, 2])


if __name__ == "__main__":
    unittest.main()
