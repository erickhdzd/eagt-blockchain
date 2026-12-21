#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python --version
python apply_pyg_patch.py
python -m ruff format --check src tests scripts apply_pyg_patch.py
python -m ruff check .
python -m mypy src tests scripts apply_pyg_patch.py
python -m compileall -q src tests scripts apply_pyg_patch.py
python -W error -c 'import torch_geometric; import src.models.graphsage; import src.models.hgt; import src.training.diam'
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -W error -m pytest -o addopts='' -q tests scripts/review/tests
python -W error -m tests.btg_pyg_equivalence_probe --cases 100
python -W error tests/btg_streaming_equivalence_probe.py
python -W error -m tests.verify_btg_streaming
python -m pip check
if grep -REn '#[[:space:]]*(noqa|noinspection|type: ignore)|warnings\.(filterwarnings|simplefilter)' src tests scripts apply_pyg_patch.py; then
    exit 1
fi
printf 'FINAL: PASS\n'
