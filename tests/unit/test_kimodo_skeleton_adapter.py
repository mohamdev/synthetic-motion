"""The Kimodo -> SkeletonDefinition adapter, driven by a stand-in skeleton.

Runs without Kimodo installed: the adapter only touches attributes that
Kimodo's ``SkeletonBase`` exposes, so a small duck-typed object pins the
contract. The real skeleton is checked in the integration test.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from synthmotion.generators.kimodo_skeleton import (
    GROUP_FEET,
    GROUP_HANDS,
    contact_channels_from_kimodo,
    skeleton_definition_from_kimodo,
)
from synthmotion.motion.skeleton import GROUP_HEAD, GROUP_LEFT_FOOT, GROUP_ROOT


class _Parents(list):
    def tolist(self) -> list[int]:
        return list(self)


@dataclass
class FakeKimodoSkeleton:
    """Mirrors the attribute surface of ``kimodo.skeleton.SkeletonBase``."""

    name: str = "fakeskel"
    bone_order_names: list[str] = field(
        default_factory=lambda: ["Hips", "Spine", "Head", "LeftFoot", "LeftToeBase", "RightFoot", "RightHand"]
    )
    left_foot_joint_names: list[str] = field(default_factory=lambda: ["LeftFoot", "LeftToeBase"])
    right_foot_joint_names: list[str] = field(default_factory=lambda: ["RightFoot"])
    left_hand_joint_names: list[str] = field(default_factory=list)
    right_hand_joint_names: list[str] = field(default_factory=lambda: ["RightHand"])
    hip_joint_idx: list[int] = field(default_factory=lambda: [3, 5])
    root_idx: int = 0

    def __post_init__(self) -> None:
        self.joint_parents = _Parents([-1, 0, 1, 0, 3, 0, 1])
        self.bone_index = {name: i for i, name in enumerate(self.bone_order_names)}


@pytest.fixture
def kimodo_skeleton() -> FakeKimodoSkeleton:
    return FakeKimodoSkeleton()


def test_names_and_hierarchy_are_taken_verbatim(kimodo_skeleton: FakeKimodoSkeleton) -> None:
    definition = skeleton_definition_from_kimodo(kimodo_skeleton)
    assert definition.name == "fakeskel"
    assert definition.joint_names == tuple(kimodo_skeleton.bone_order_names)
    assert definition.parents == (-1, 0, 1, 0, 3, 0, 1)
    assert definition.root_index == 0


def test_semantic_groups_are_derived_not_hardcoded(kimodo_skeleton: FakeKimodoSkeleton) -> None:
    definition = skeleton_definition_from_kimodo(kimodo_skeleton)
    assert definition.group(GROUP_ROOT) == (0,)
    assert definition.group(GROUP_LEFT_FOOT) == (3, 4)
    assert definition.group(GROUP_FEET) == (3, 4, 5)
    assert definition.group(GROUP_HANDS) == (6,)
    assert definition.group(GROUP_HEAD) == (2,)


def test_empty_groups_are_dropped(kimodo_skeleton: FakeKimodoSkeleton) -> None:
    # left_hand_joint_names is empty on this skeleton.
    assert "left_hand" not in skeleton_definition_from_kimodo(kimodo_skeleton).groups


def test_optional_head_group_absent_when_no_such_joint() -> None:
    skeleton = FakeKimodoSkeleton()
    skeleton.bone_order_names[2] = "Cranium"
    skeleton.bone_index = {n: i for i, n in enumerate(skeleton.bone_order_names)}
    assert GROUP_HEAD not in skeleton_definition_from_kimodo(skeleton).groups


def test_contact_channel_order_is_left_then_right(kimodo_skeleton: FakeKimodoSkeleton) -> None:
    # Kimodo emits contacts as left_foot_joint_names + right_foot_joint_names.
    assert contact_channels_from_kimodo(kimodo_skeleton) == ("LeftFoot", "LeftToeBase", "RightFoot")


def test_contact_channels_resolve_back_to_joint_indices(kimodo_skeleton: FakeKimodoSkeleton) -> None:
    definition = skeleton_definition_from_kimodo(kimodo_skeleton)
    assert [definition.index(c) for c in definition.contact_channels] == [3, 4, 5]
