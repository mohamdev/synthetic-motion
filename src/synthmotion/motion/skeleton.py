"""Renderer-agnostic skeleton description.

Nothing downstream of the generator may hardcode joint indices.  Validation,
retargeting, keypoint conversion and rendering all resolve joints through a
:class:`SkeletonDefinition` obtained from the motion they are processing, so
switching skeletons (SOMA 77 today, an avatar rig tomorrow) touches one adapter
rather than every consumer.

The definition is built by the generator adapter from whatever the upstream
model exposes; see :mod:`synthmotion.generators.kimodo_skeleton`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..errors import ValidationError

# Canonical semantic group keys. Adapters should populate the ones that apply to
# their skeleton and omit the rest; consumers must tolerate a missing group.
GROUP_ROOT = "root"
GROUP_LEFT_FOOT = "left_foot"
GROUP_RIGHT_FOOT = "right_foot"
GROUP_LEFT_HAND = "left_hand"
GROUP_RIGHT_HAND = "right_hand"
GROUP_HEAD = "head"
GROUP_HIPS = "hips"
GROUP_SPINE = "spine"


@dataclass(frozen=True)
class SkeletonDefinition:
    """Joint names, hierarchy and semantic groups for one skeleton.

    Attributes:
        name: Stable identifier, e.g. ``"somaskel77"``. Persisted in metadata.
        joint_names: One name per joint, in index order. Length ``J``.
        parents: Parent index per joint; ``-1`` for the root. Length ``J``.
        groups: Semantic name -> joint indices. Keys are the ``GROUP_*``
            constants where applicable, but adapters may add their own.
        contact_channels: Human-readable name per foot-contact channel, in the
            order the generator emits them. Length ``C``.
    """

    name: str
    joint_names: tuple[str, ...]
    parents: tuple[int, ...]
    groups: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    contact_channels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.name:
            raise ValidationError("Skeleton name must not be empty.")
        if not self.joint_names:
            raise ValidationError("Skeleton must have at least one joint.")
        if len(self.joint_names) != len(self.parents):
            raise ValidationError(
                f"Skeleton {self.name!r}: {len(self.joint_names)} joint names but "
                f"{len(self.parents)} parent entries."
            )
        if len(set(self.joint_names)) != len(self.joint_names):
            raise ValidationError(f"Skeleton {self.name!r} has duplicate joint names.")

        num_joints = len(self.joint_names)
        roots = [i for i, p in enumerate(self.parents) if p < 0]
        if len(roots) != 1:
            raise ValidationError(
                f"Skeleton {self.name!r} must have exactly one root (parent -1); found {len(roots)}."
            )
        for index, parent in enumerate(self.parents):
            if parent >= num_joints:
                raise ValidationError(
                    f"Skeleton {self.name!r}: joint {index} has out-of-range parent {parent}."
                )
            if parent == index:
                raise ValidationError(f"Skeleton {self.name!r}: joint {index} is its own parent.")

        for group, indices in self.groups.items():
            for index in indices:
                if not 0 <= index < num_joints:
                    raise ValidationError(
                        f"Skeleton {self.name!r}: group {group!r} references joint {index}, "
                        f"but the skeleton has {num_joints} joints."
                    )

    # -- basic queries ------------------------------------------------------

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    @property
    def root_index(self) -> int:
        return self.parents.index(-1)

    def index(self, joint_name: str) -> int:
        """Index of ``joint_name``.

        Raises:
            KeyError: If the joint is not part of this skeleton.
        """
        try:
            return self.joint_names.index(joint_name)
        except ValueError:
            raise KeyError(
                f"Joint {joint_name!r} is not in skeleton {self.name!r}. "
                f"Known joints: {', '.join(self.joint_names[:8])}..."
            ) from None

    def group(self, group_name: str) -> tuple[int, ...]:
        """Joint indices for a semantic group, or an empty tuple if undefined."""
        return tuple(self.groups.get(group_name, ()))

    def chain_to_root(self, joint: int) -> tuple[int, ...]:
        """Joint indices from ``joint`` up to and including the root.

        The backbone of every pose-invariant measurement: a limb's chain is
        fixed by the hierarchy, so callers can find a knee as "the joint between
        the ankle and the hip" instead of hardcoding an index. For SOMA,
        ``chain_to_root(ankle)`` yields ``(ankle, knee, hip, pelvis)``.

        Raises:
            ValidationError: If ``joint`` is out of range.
        """
        if not 0 <= joint < self.num_joints:
            raise ValidationError(
                f"Joint index {joint} out of range for skeleton {self.name!r} ({self.num_joints} joints)."
            )
        chain = [joint]
        while self.parents[chain[-1]] >= 0:
            chain.append(self.parents[chain[-1]])
        return tuple(chain)

    def descendants(self, joint: int) -> tuple[int, ...]:
        """``joint`` and every joint beneath it in the hierarchy."""
        found = {joint}
        # Parents always precede children in Kimodo's ordering, but do not rely
        # on it: iterate to a fixed point instead.
        changed = True
        while changed:
            changed = False
            for index, parent in enumerate(self.parents):
                if parent in found and index not in found:
                    found.add(index)
                    changed = True
        return tuple(sorted(found))

    def body_joints(self) -> tuple[int, ...]:
        """Joints with the finger chains collapsed to the wrist.

        SOMA's 77 joints are 50 fingers. For visualisation and review those are
        noise; this keeps the wrist and drops everything below it. Derived from
        the hand groups, so a skeleton without them is returned unchanged.
        """
        drop: set[int] = set()
        for group in (GROUP_LEFT_HAND, GROUP_RIGHT_HAND):
            indices = self.group(group)
            if len(indices) > 1:
                wrist = indices[0]
                drop.update(set(self.descendants(wrist)) - {wrist})
        return tuple(i for i in range(self.num_joints) if i not in drop)

    def bones(self) -> tuple[tuple[int, int], ...]:
        """``(parent, child)`` index pairs, excluding the root. Useful for line rendering."""
        return tuple((parent, child) for child, parent in enumerate(self.parents) if parent >= 0)

    def bone_segments(self, joints_3d: np.ndarray) -> np.ndarray:
        """Bone endpoints for one frame, shaped ``[B, 2, 3]``.

        Args:
            joints_3d: ``[J, 3]`` joint positions for a single frame.
        """
        if joints_3d.ndim != 2 or joints_3d.shape[0] != self.num_joints:
            raise ValidationError(
                f"Expected joints of shape [{self.num_joints}, 3] for skeleton "
                f"{self.name!r}; got {joints_3d.shape}."
            )
        bones = np.asarray(self.bones(), dtype=np.int64)
        return np.stack([joints_3d[bones[:, 0]], joints_3d[bones[:, 1]]], axis=1)

    # -- serialization ------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "joint_names": list(self.joint_names),
            "parents": list(self.parents),
            "groups": {k: list(v) for k, v in self.groups.items()},
            "contact_channels": list(self.contact_channels),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SkeletonDefinition:
        groups = data.get("groups") or {}
        if not isinstance(groups, Mapping):
            raise ValidationError("Skeleton 'groups' must be a mapping.")
        return cls(
            name=str(data["name"]),
            joint_names=tuple(str(n) for n in data["joint_names"]),
            parents=tuple(int(p) for p in data["parents"]),
            groups={str(k): tuple(int(i) for i in v) for k, v in groups.items()},
            contact_channels=tuple(str(c) for c in data.get("contact_channels", ())),
        )
