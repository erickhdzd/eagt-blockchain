"""Canonical project path utilities."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIGS_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
EVIDENCE_DIR = PROJECT_ROOT / "evidence"
RESULTS_DIR = PROJECT_ROOT / "results"
SPLITS_DIR = PROJECT_ROOT / "splits"

RESULTS_LOGS_DIR = RESULTS_DIR / "logs"
RESULTS_METRICS_DIR = RESULTS_DIR / "metrics"
RESULTS_PREDICTIONS_DIR = RESULTS_DIR / "predictions"
RESULTS_RETRIEVAL_DIR = RESULTS_DIR / "retrieval"
RESULTS_FIGURES_DIR = RESULTS_DIR / "figures"
RESULTS_TABLES_DIR = RESULTS_DIR / "tables"
RESULTS_REPRODUCIBILITY_DIR = RESULTS_DIR / "reproducibility"


def ensure_project_directories() -> None:
    """Create canonical generated-output directories when explicitly requested."""
    directories = (
        RESULTS_LOGS_DIR,
        RESULTS_METRICS_DIR,
        RESULTS_PREDICTIONS_DIR,
        RESULTS_RETRIEVAL_DIR,
        RESULTS_FIGURES_DIR,
        RESULTS_TABLES_DIR,
        RESULTS_REPRODUCIBILITY_DIR,
        SPLITS_DIR,
    )
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
