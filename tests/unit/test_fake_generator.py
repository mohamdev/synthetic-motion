"""The MotionGenerator contract, exercised through a test double.

This is the interface every downstream stage programs against, so it is worth
pinning down independently of any backend.
"""

from __future__ import annotations

import dataclasses

import pytest

from synthmotion.motion.generator import MotionGenerator
from synthmotion.motion.skeleton import SkeletonDefinition
from synthmotion.motion.types import GenerationMetadata, MotionGenerationRequest, MotionSequence

from ..conftest import FPS, build_motion


class FakeMotionGenerator(MotionGenerator):
    """Returns a deterministic motion; counts loads and closes."""

    def __init__(self, skeleton: SkeletonDefinition, metadata: GenerationMetadata) -> None:
        self._skeleton = skeleton
        self._metadata = metadata
        self.load_count = 0
        self.close_count = 0
        self.calls: list[str] = []

    @property
    def fps(self) -> float:
        return FPS

    def _ensure_loaded(self) -> None:
        if self.load_count == 0:
            self.load_count = 1

    def generate(self, request: MotionGenerationRequest) -> MotionSequence:
        self._ensure_loaded()
        self.calls.append(request.prompt)
        num_frames = request.num_frames(self.fps)
        metadata = dataclasses.replace(
            self._metadata, prompt=request.prompt, num_frames=num_frames, seed=request.seed
        )
        return build_motion(self._skeleton, metadata, num_frames=num_frames)

    def close(self) -> None:
        self.close_count += 1


@pytest.fixture
def generator(skeleton: SkeletonDefinition, metadata: GenerationMetadata) -> FakeMotionGenerator:
    return FakeMotionGenerator(skeleton, metadata)


def test_generate_returns_a_valid_sequence(generator: FakeMotionGenerator) -> None:
    motion = generator.generate(MotionGenerationRequest(prompt="walk", duration_seconds=2.0))
    assert isinstance(motion, MotionSequence)
    assert motion.num_frames == 60
    assert motion.metadata.prompt == "walk"


def test_model_is_loaded_once_across_many_prompts(generator: FakeMotionGenerator) -> None:
    for prompt in ("walk", "squat", "jump"):
        generator.generate(MotionGenerationRequest(prompt=prompt))
    assert generator.load_count == 1
    assert generator.calls == ["walk", "squat", "jump"]


def test_generate_many_honours_num_samples(generator: FakeMotionGenerator) -> None:
    request = MotionGenerationRequest(prompt="walk", num_samples=3)
    assert len(generator.generate_many(request)) == 3


def test_context_manager_closes(generator: FakeMotionGenerator) -> None:
    with generator as entered:
        assert entered is generator
    assert generator.close_count == 1


def test_seed_is_carried_into_metadata(generator: FakeMotionGenerator) -> None:
    motion = generator.generate(MotionGenerationRequest(prompt="walk", seed=7))
    assert motion.metadata.seed == 7
