"""Translate a Kimodo skeleton object into our :class:`SkeletonDefinition`.

Everything here is *derived* from what upstream Kimodo exposes at runtime
(``bone_order_names``, ``joint_parents``, the ``*_joint_names`` group
attributes).  No joint index or joint name is hardcoded, so a Kimodo release
that reorders or extends the skeleton is picked up automatically instead of
silently producing a wrong mapping.
"""

from __future__ import annotations

from typing import Any

from ..motion.skeleton import (
    GROUP_HEAD,
    GROUP_HIPS,
    GROUP_LEFT_FOOT,
    GROUP_LEFT_HAND,
    GROUP_RIGHT_FOOT,
    GROUP_RIGHT_HAND,
    GROUP_ROOT,
    SkeletonDefinition,
)

# Convenience unions, in addition to the canonical per-side groups.
GROUP_FEET = "feet"
GROUP_HANDS = "hands"

# Best-effort single-joint lookups. Kimodo has no group attribute for these, so
# we resolve them by name and simply omit the group when the name is absent.
_OPTIONAL_SINGLE_JOINTS = {GROUP_HEAD: ("Head", "head")}


def _indices(skeleton: Any, names: list[str] | None) -> tuple[int, ...]:
    """Resolve joint names to indices, skipping names this skeleton does not have."""
    if not names:
        return ()
    index_of = skeleton.bone_index
    return tuple(index_of[name] for name in names if name in index_of)


def skeleton_definition_from_kimodo(skeleton: Any) -> SkeletonDefinition:
    """Build a :class:`SkeletonDefinition` from a Kimodo ``SkeletonBase`` instance.

    Args:
        skeleton: The skeleton to convert. For a SOMA Kimodo model this should
            be ``model.output_skeleton`` (the 77-joint variant the model
            actually emits), not ``model.skeleton`` (the 30-joint variant it
            works in internally).

    Returns:
        An equivalent renderer-agnostic definition, including the foot-contact
        channel order the model emits.
    """
    joint_names = tuple(str(name) for name in skeleton.bone_order_names)
    parents = tuple(int(p) for p in skeleton.joint_parents.tolist())

    left_foot = _indices(skeleton, list(skeleton.left_foot_joint_names or []))
    right_foot = _indices(skeleton, list(skeleton.right_foot_joint_names or []))
    left_hand = _indices(skeleton, list(skeleton.left_hand_joint_names or []))
    right_hand = _indices(skeleton, list(skeleton.right_hand_joint_names or []))

    groups: dict[str, tuple[int, ...]] = {
        GROUP_ROOT: (int(skeleton.root_idx),),
        GROUP_LEFT_FOOT: left_foot,
        GROUP_RIGHT_FOOT: right_foot,
        GROUP_FEET: left_foot + right_foot,
        GROUP_LEFT_HAND: left_hand,
        GROUP_RIGHT_HAND: right_hand,
        GROUP_HANDS: left_hand + right_hand,
        GROUP_HIPS: tuple(int(i) for i in (skeleton.hip_joint_idx or ())),
    }
    for group, candidates in _OPTIONAL_SINGLE_JOINTS.items():
        found = _indices(skeleton, [c for c in candidates if c in skeleton.bone_index][:1])
        if found:
            groups[group] = found

    return SkeletonDefinition(
        name=str(skeleton.name),
        joint_names=joint_names,
        parents=parents,
        groups={k: v for k, v in groups.items() if v},
        contact_channels=contact_channels_from_kimodo(skeleton),
    )


def contact_channels_from_kimodo(skeleton: Any) -> tuple[str, ...]:
    """Names of the foot-contact channels, in the order Kimodo emits them.

    Kimodo orders contacts as ``left_foot_joint_names + right_foot_joint_names``:
    4 channels for the 30-joint skeleton (heel, toe per side) and 6 for the
    77-joint one (heel, toe, toe-end per side).  Naming the channels after the
    joints they belong to keeps that mapping explicit and machine-checkable.
    """
    return tuple(
        str(name)
        for name in list(skeleton.left_foot_joint_names or []) + list(skeleton.right_foot_joint_names or [])
    )
