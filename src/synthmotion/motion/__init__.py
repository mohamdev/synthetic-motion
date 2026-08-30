"""Canonical motion types, skeleton description and the generator interface."""

from .generator import MotionGenerator
from .skeleton import (
    GROUP_HEAD,
    GROUP_HIPS,
    GROUP_LEFT_FOOT,
    GROUP_LEFT_HAND,
    GROUP_RIGHT_FOOT,
    GROUP_RIGHT_HAND,
    GROUP_ROOT,
    GROUP_SPINE,
    SkeletonDefinition,
)
from .types import (
    MAX_DURATION_SECONDS,
    MOTION_DTYPE,
    GenerationMetadata,
    MotionGenerationRequest,
    MotionSequence,
    PromptSegment,
)

__all__ = [
    "GROUP_HEAD",
    "GROUP_HIPS",
    "GROUP_LEFT_FOOT",
    "GROUP_LEFT_HAND",
    "GROUP_RIGHT_FOOT",
    "GROUP_RIGHT_HAND",
    "GROUP_ROOT",
    "GROUP_SPINE",
    "MAX_DURATION_SECONDS",
    "MOTION_DTYPE",
    "GenerationMetadata",
    "MotionGenerationRequest",
    "MotionGenerator",
    "MotionSequence",
    "PromptSegment",
    "SkeletonDefinition",
]
