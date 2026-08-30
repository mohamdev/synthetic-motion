"""Exception hierarchy.

Every failure mode the user can plausibly fix has its own type and carries a
remediation hint, so callers can print something actionable instead of a
third-party stack trace.  Nothing here catches bare ``Exception``: genuine bugs
must keep propagating with their original traceback.
"""

from __future__ import annotations


class SynthMotionError(Exception):
    """Base class for all errors raised by this package."""


class ConfigurationError(SynthMotionError):
    """A request or config value is invalid (empty prompt, negative duration, ...)."""


class ValidationError(SynthMotionError):
    """A motion array failed a shape, dtype or finiteness check."""


class PreflightError(SynthMotionError):
    """An environment precondition is missing.

    Args:
        message: What is wrong, in one sentence.
        remediation: Copy-pasteable instructions to fix it.
    """

    def __init__(self, message: str, remediation: str | None = None) -> None:
        self.remediation = remediation
        super().__init__(message if remediation is None else f"{message}\n\n{remediation}")


class KimodoNotInstalledError(PreflightError):
    """The pinned Kimodo package is not importable."""


class CheckpointUnavailableError(PreflightError):
    """The Kimodo checkpoint could not be resolved from cache or Hugging Face."""


class TextEncoderAccessError(PreflightError):
    """Hugging Face auth is missing, or the gated Llama base model is not granted."""


class VisualizationUnavailableError(PreflightError):
    """Rerun is not installed."""
