"""Regression tests for shared strict-causal runner helpers."""

from __future__ import annotations

import inspect

from src.training import strict_causal_common


def test_shared_helpers_do_not_call_themselves() -> None:
    """Shared helper refactors must not reintroduce infinite recursion."""
    input_source = inspect.getsource(strict_causal_common.prepare_strict_causal_inputs)
    output_source = inspect.getsource(strict_causal_common.prepare_strict_causal_output_paths)

    assert input_source.count("prepare_strict_causal_inputs(") == 1
    assert output_source.count("prepare_strict_causal_output_paths(") == 1
