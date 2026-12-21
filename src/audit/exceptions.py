"""Project-specific leakage validation exceptions."""

from __future__ import annotations


class LeakageError(RuntimeError):
    """Base class for experimental leakage violations."""


class FutureGraphLeakageError(LeakageError):
    """Raised when graph structure from the future becomes visible."""


class FutureFeatureLeakageError(LeakageError):
    """Raised when a feature incorporates information from the future."""


class FutureEvidenceLeakageError(LeakageError):
    """Raised when retrieved evidence was unavailable at prediction time."""


class IdentityLeakageError(LeakageError):
    """Raised when strict evidence directly reveals the target identity."""
