"""SOMA BVH export, delegated to Kimodo's official writer.

We do not reimplement BVH.  Rest-pose conventions, channel order and the
standard-T-pose option are Kimodo's business; going through their writer is what
keeps our files interchangeable with the reference tooling.
"""

from __future__ import annotations

from pathlib import Path

from ..errors import ConfigurationError
from ..motion.types import MotionSequence

#: Kimodo only ships a BVH writer for the SOMA skeletons.
_SUPPORTED_SKELETON_PREFIX = "somaskel"


def save_bvh(motion: MotionSequence, path: str | Path, *, standard_tpose: bool = False) -> Path:
    """Write ``motion`` as a SOMA BVH file.

    Args:
        motion: Sequence on a SOMA skeleton.
        path: Destination; ``.bvh`` is appended if missing.
        standard_tpose: Export against Kimodo's standard T-pose rest pose
            instead of the BONES-SEED-consistent one.

    Returns:
        The path written.

    Raises:
        ConfigurationError: If the motion is not on a SOMA skeleton, or the
            joint count does not match a Kimodo skeleton.
    """
    if not motion.skeleton.name.startswith(_SUPPORTED_SKELETON_PREFIX):
        raise ConfigurationError(
            f"BVH export is only supported for SOMA skeletons; this motion uses {motion.skeleton.name!r}."
        )

    path = Path(path)
    if path.suffix != ".bvh":
        path = path.with_suffix(".bvh")
    path.parent.mkdir(parents=True, exist_ok=True)

    import torch
    from kimodo.exports.bvh import save_motion_bvh
    from kimodo.skeleton.registry import build_skeleton

    skeleton = build_skeleton(motion.num_joints)
    save_motion_bvh(
        str(path),
        torch.from_numpy(motion.local_rotations),
        torch.from_numpy(motion.root_positions),
        skeleton=skeleton,
        fps=motion.fps,
        standard_tpose=standard_tpose,
    )
    return path
