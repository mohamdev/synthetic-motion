"""SkeletonDefinition validation, queries and serialization."""

from __future__ import annotations

import numpy as np
import pytest

from synthmotion.errors import ValidationError
from synthmotion.motion.skeleton import GROUP_LEFT_FOOT, SkeletonDefinition


def test_basic_queries(skeleton: SkeletonDefinition) -> None:
    assert skeleton.num_joints == 5
    assert skeleton.root_index == 0
    assert skeleton.index("Head") == 2
    assert skeleton.group(GROUP_LEFT_FOOT) == (3,)
    assert skeleton.group("no_such_group") == ()


def test_unknown_joint_raises_keyerror_with_context(skeleton: SkeletonDefinition) -> None:
    with pytest.raises(KeyError, match="tiny5"):
        skeleton.index("Tail")


def test_bones_exclude_root(skeleton: SkeletonDefinition) -> None:
    assert skeleton.bones() == ((0, 1), (1, 2), (0, 3), (0, 4))


def test_bone_segments_shape(skeleton: SkeletonDefinition) -> None:
    joints = np.zeros((skeleton.num_joints, 3), dtype=np.float32)
    joints[2] = [0.0, 1.0, 0.0]
    segments = skeleton.bone_segments(joints)
    assert segments.shape == (4, 2, 3)
    # Bone (1, 2) ends at the head.
    np.testing.assert_allclose(segments[1, 1], [0.0, 1.0, 0.0])


def test_bone_segments_rejects_wrong_joint_count(skeleton: SkeletonDefinition) -> None:
    with pytest.raises(ValidationError, match="Expected joints of shape"):
        skeleton.bone_segments(np.zeros((3, 3), dtype=np.float32))


def test_name_parent_length_mismatch_rejected() -> None:
    with pytest.raises(ValidationError, match="parent entries"):
        SkeletonDefinition(name="bad", joint_names=("a", "b"), parents=(-1,))


def test_duplicate_joint_names_rejected() -> None:
    with pytest.raises(ValidationError, match="duplicate"):
        SkeletonDefinition(name="bad", joint_names=("a", "a"), parents=(-1, 0))


@pytest.mark.parametrize("parents", [(0, 0), (-1, -1)])
def test_root_count_must_be_exactly_one(parents: tuple[int, ...]) -> None:
    with pytest.raises(ValidationError, match="exactly one root"):
        SkeletonDefinition(name="bad", joint_names=("a", "b"), parents=parents)


def test_out_of_range_parent_rejected() -> None:
    with pytest.raises(ValidationError, match="out-of-range parent"):
        SkeletonDefinition(name="bad", joint_names=("a", "b"), parents=(-1, 7))


def test_self_parent_rejected() -> None:
    with pytest.raises(ValidationError, match="its own parent"):
        SkeletonDefinition(name="bad", joint_names=("a", "b"), parents=(-1, 1))


def test_group_index_out_of_range_rejected() -> None:
    with pytest.raises(ValidationError, match="references joint"):
        SkeletonDefinition(name="bad", joint_names=("a",), parents=(-1,), groups={"g": (3,)})


def test_roundtrip_through_dict(skeleton: SkeletonDefinition) -> None:
    restored = SkeletonDefinition.from_dict(skeleton.to_dict())
    assert restored == skeleton
