"""MotionGenerationRequest validation."""

from __future__ import annotations

import pytest

from synthmotion.errors import ConfigurationError
from synthmotion.motion.types import MAX_DURATION_SECONDS, MotionGenerationRequest


def test_defaults_are_usable() -> None:
    request = MotionGenerationRequest(prompt="A person walks forward.")
    assert request.duration_seconds == 4.0
    assert request.num_samples == 1
    assert request.seed is None


@pytest.mark.parametrize("prompt", ["", "   ", "\n\t"])
def test_empty_prompt_rejected(prompt: str) -> None:
    with pytest.raises(ConfigurationError, match="non-empty"):
        MotionGenerationRequest(prompt=prompt)


@pytest.mark.parametrize("duration", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_duration_rejected(duration: float) -> None:
    with pytest.raises(ConfigurationError, match="duration_seconds"):
        MotionGenerationRequest(prompt="walk", duration_seconds=duration)


def test_duration_over_model_limit_rejected() -> None:
    with pytest.raises(ConfigurationError, match="exceeds"):
        MotionGenerationRequest(prompt="walk", duration_seconds=MAX_DURATION_SECONDS + 0.1)


def test_num_samples_must_be_positive() -> None:
    with pytest.raises(ConfigurationError, match="num_samples"):
        MotionGenerationRequest(prompt="walk", num_samples=0)


def test_seed_must_fit_uint32() -> None:
    with pytest.raises(ConfigurationError, match="uint32"):
        MotionGenerationRequest(prompt="walk", seed=-1)


@pytest.mark.parametrize(
    ("duration", "fps", "expected"),
    [(4.0, 30.0, 120), (3.0, 30.0, 90), (0.01, 30.0, 1), (2.5, 24.0, 60)],
)
def test_num_frames_rounds_and_floors_at_one(duration: float, fps: float, expected: int) -> None:
    assert MotionGenerationRequest(prompt="walk", duration_seconds=duration).num_frames(fps) == expected


def test_request_is_immutable() -> None:
    request = MotionGenerationRequest(prompt="walk")
    with pytest.raises(AttributeError):
        request.prompt = "run"  # type: ignore[misc]
