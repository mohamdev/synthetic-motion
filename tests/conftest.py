"""Fixtures shared by the unit tests. Nothing here imports torch or kimodo."""

from __future__ import annotations

import numpy as np
import pytest

from synthmotion.motion.skeleton import (
    GROUP_LEFT_FOOT,
    GROUP_RIGHT_FOOT,
    GROUP_ROOT,
    SkeletonDefinition,
)
from synthmotion.motion.types import GenerationMetadata, MotionSequence

FPS = 30.0
NUM_FRAMES = 12


@pytest.fixture
def skeleton() -> SkeletonDefinition:
    """A tiny 5-joint stand-in: root -> spine -> {left foot, right foot}, plus head."""
    return SkeletonDefinition(
        name="tiny5",
        joint_names=("Hips", "Spine", "Head", "LeftFoot", "RightFoot"),
        parents=(-1, 0, 1, 0, 0),
        groups={
            GROUP_ROOT: (0,),
            GROUP_LEFT_FOOT: (3,),
            GROUP_RIGHT_FOOT: (4,),
        },
        contact_channels=("LeftFoot", "RightFoot"),
    )


@pytest.fixture
def metadata(skeleton: SkeletonDefinition) -> GenerationMetadata:
    return GenerationMetadata(
        prompt="A person walks forward at a normal pace.",
        generator="fake",
        model_name="Fake-v0",
        fps=FPS,
        num_frames=NUM_FRAMES,
        skeleton_name=skeleton.name,
        seed=42,
        diffusion_steps=8,
        cfg_type="separated",
        cfg_weights=(2.0, 2.0),
        post_processing=True,
    )


def build_motion(
    skeleton: SkeletonDefinition,
    metadata: GenerationMetadata,
    num_frames: int = NUM_FRAMES,
) -> MotionSequence:
    """A deterministic, structurally valid motion on ``skeleton``."""
    rng = np.random.default_rng(0)
    joints = rng.normal(scale=0.1, size=(num_frames, skeleton.num_joints, 3)).astype(np.float32)
    identity = np.tile(np.eye(3, dtype=np.float32), (num_frames, skeleton.num_joints, 1, 1))
    return MotionSequence(
        joints_3d=joints,
        local_rotations=identity,
        global_rotations=identity.copy(),
        root_positions=joints[:, skeleton.root_index, :].copy(),
        foot_contacts=np.ones((num_frames, len(skeleton.contact_channels)), dtype=np.float32),
        smooth_root_positions=joints[:, skeleton.root_index, :].copy(),
        root_heading=np.tile(np.array([1.0, 0.0], dtype=np.float32), (num_frames, 1)),
        skeleton=skeleton,
        metadata=metadata,
    )


@pytest.fixture
def motion(skeleton: SkeletonDefinition, metadata: GenerationMetadata) -> MotionSequence:
    return build_motion(skeleton, metadata)
