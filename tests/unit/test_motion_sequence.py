"""MotionSequence shape, dtype and consistency validation."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from synthmotion.errors import ValidationError
from synthmotion.motion.skeleton import SkeletonDefinition
from synthmotion.motion.types import GenerationMetadata, MotionSequence

from ..conftest import FPS, NUM_FRAMES, build_motion


def test_shapes_and_derived_values(motion: MotionSequence) -> None:
    assert motion.num_frames == NUM_FRAMES
    assert motion.num_joints == 5
    assert motion.fps == FPS
    assert motion.duration_seconds == pytest.approx(NUM_FRAMES / FPS)
    assert motion.joints_3d.shape == (NUM_FRAMES, 5, 3)
    assert motion.local_rotations.shape == (NUM_FRAMES, 5, 3, 3)
    assert motion.global_rotations.shape == (NUM_FRAMES, 5, 3, 3)
    assert motion.root_positions.shape == (NUM_FRAMES, 3)
    assert motion.foot_contacts is not None and motion.foot_contacts.shape == (NUM_FRAMES, 2)
    assert motion.root_heading is not None and motion.root_heading.shape == (NUM_FRAMES, 2)


def test_everything_is_float32(motion: MotionSequence) -> None:
    for name in ("joints_3d", "local_rotations", "global_rotations", "root_positions"):
        assert getattr(motion, name).dtype == np.float32, name


def test_timestamps(motion: MotionSequence) -> None:
    np.testing.assert_allclose(motion.timestamps, np.arange(NUM_FRAMES) / FPS, rtol=1e-6)


def test_joints_for_group(motion: MotionSequence) -> None:
    assert motion.joints_for("left_foot").shape == (NUM_FRAMES, 1, 3)
    assert motion.joints_for("nope").shape == (NUM_FRAMES, 0, 3)


def _replace_array(motion: MotionSequence, **changes: object) -> MotionSequence:
    return dataclasses.replace(motion, **changes)


def test_wrong_rank_rejected(motion: MotionSequence) -> None:
    with pytest.raises(ValidationError, match="dimensions"):
        _replace_array(motion, joints_3d=np.zeros((NUM_FRAMES, 5), dtype=np.float32))


def test_wrong_trailing_dim_rejected(motion: MotionSequence) -> None:
    with pytest.raises(ValidationError, match="axis 2"):
        _replace_array(motion, joints_3d=np.zeros((NUM_FRAMES, 5, 4), dtype=np.float32))


def test_rotation_shape_must_match_joints(motion: MotionSequence) -> None:
    with pytest.raises(ValidationError, match="local_rotations"):
        _replace_array(motion, local_rotations=np.zeros((NUM_FRAMES, 4, 3, 3), dtype=np.float32))


def test_frame_count_must_agree_across_arrays(motion: MotionSequence) -> None:
    with pytest.raises(ValidationError, match="root_positions"):
        _replace_array(motion, root_positions=np.zeros((NUM_FRAMES + 1, 3), dtype=np.float32))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_values_rejected(motion: MotionSequence, bad: float) -> None:
    joints = motion.joints_3d.copy()
    joints[0, 0, 0] = bad
    with pytest.raises(ValidationError, match="non-finite"):
        _replace_array(motion, joints_3d=joints)


def test_joint_count_must_match_skeleton(skeleton: SkeletonDefinition, metadata: GenerationMetadata) -> None:
    motion = build_motion(skeleton, metadata)
    bigger = np.zeros((NUM_FRAMES, 6, 3), dtype=np.float32)
    with pytest.raises(ValidationError, match="skeleton 'tiny5' defines 5 joints"):
        _replace_array(motion, joints_3d=bigger)


def test_contact_channel_count_must_match_skeleton(motion: MotionSequence) -> None:
    with pytest.raises(ValidationError, match="contact channels"):
        _replace_array(motion, foot_contacts=np.zeros((NUM_FRAMES, 3), dtype=np.float32))


def test_metadata_frame_count_must_match(motion: MotionSequence) -> None:
    bad = dataclasses.replace(motion.metadata, num_frames=NUM_FRAMES + 5)
    with pytest.raises(ValidationError, match="disagrees with the"):
        _replace_array(motion, metadata=bad)


def test_metadata_skeleton_name_must_match(motion: MotionSequence) -> None:
    bad = dataclasses.replace(motion.metadata, skeleton_name="something_else")
    with pytest.raises(ValidationError, match="disagrees with"):
        _replace_array(motion, metadata=bad)


def test_invalid_up_axis_rejected(motion: MotionSequence) -> None:
    with pytest.raises(ValidationError, match="up_axis"):
        _replace_array(motion, up_axis="w")


def test_optional_arrays_may_be_absent(skeleton: SkeletonDefinition, metadata: GenerationMetadata) -> None:
    motion = build_motion(skeleton, metadata)
    lean = dataclasses.replace(motion, foot_contacts=None, smooth_root_positions=None, root_heading=None)
    assert lean.foot_contacts is None
    assert lean.num_frames == NUM_FRAMES
