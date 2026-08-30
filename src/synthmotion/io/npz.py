"""NPZ read/write for :class:`~synthmotion.motion.types.MotionSequence`.

NPZ is a debug and exchange artifact, not the final dataset format -- that is
still undecided, and deliberately not designed here.  Keep the three concepts
separate: ``MotionSequence`` is the runtime representation, NPZ/BVH are
interchange, and the dataset writer comes later.

Files written here use Kimodo's own array names, so a file produced by this
package loads directly in ``kimodo_demo`` and ``kimodo_convert`` for
cross-checking against the reference tooling.  Our provenance rides alongside in
two JSON string entries, which Kimodo ignores.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import ConfigurationError, ValidationError
from ..motion.skeleton import SkeletonDefinition
from ..motion.types import GenerationMetadata, MotionSequence

#: Bump when the on-disk layout changes incompatibly.
FORMAT_VERSION = 1

METADATA_KEY = "synthmotion_metadata"
SKELETON_KEY = "synthmotion_skeleton"
VERSION_KEY = "synthmotion_format_version"

#: MotionSequence field -> Kimodo NPZ array name.
_FIELD_TO_KEY = {
    "joints_3d": "posed_joints",
    "local_rotations": "local_rot_mats",
    "global_rotations": "global_rot_mats",
    "root_positions": "root_positions",
    "foot_contacts": "foot_contacts",
    "smooth_root_positions": "smooth_root_pos",
    "root_heading": "global_root_heading",
}
_KEY_TO_FIELD = {v: k for k, v in _FIELD_TO_KEY.items()}
_REQUIRED_KEYS = ("posed_joints", "local_rot_mats", "global_rot_mats", "root_positions")


def save_npz(motion: MotionSequence, path: str | Path, *, compress: bool = True) -> Path:
    """Write ``motion`` to ``path``.

    Args:
        motion: The sequence to serialize.
        path: Destination file. ``.npz`` is appended if missing. Parent
            directories are created.
        compress: Use ``np.savez_compressed``. Rotation matrices compress well;
            turn it off only if write throughput matters more than size.

    Returns:
        The path actually written.

    Raises:
        ConfigurationError: If ``path`` points at an existing directory.
    """
    path = Path(path)
    if path.is_dir():
        raise ConfigurationError(f"Output path {path} is a directory; give a file path.")
    if path.suffix != ".npz":
        path = path.with_suffix(".npz")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ConfigurationError(f"Cannot create output directory {path.parent}: {exc}") from exc

    arrays: dict[str, Any] = {}
    for field, key in _FIELD_TO_KEY.items():
        value = getattr(motion, field)
        if value is not None:
            arrays[key] = value

    arrays[METADATA_KEY] = np.array(
        json.dumps({**motion.metadata.to_dict(), "up_axis": motion.up_axis}, sort_keys=True)
    )
    arrays[SKELETON_KEY] = np.array(json.dumps(motion.skeleton.to_dict(), sort_keys=True))
    arrays[VERSION_KEY] = np.array(FORMAT_VERSION)

    writer = np.savez_compressed if compress else np.savez
    writer(path, **arrays)
    return path


def load_npz(path: str | Path) -> MotionSequence:
    """Read a sequence written by :func:`save_npz`.

    Raises:
        ValidationError: If the file is not a synthmotion NPZ, or was written by
            a newer, incompatible format version.
    """
    path = Path(path)
    if not path.is_file():
        raise ConfigurationError(f"No such motion file: {path}")

    with np.load(path, allow_pickle=False) as data:
        keys = set(data.files)
        if METADATA_KEY not in keys or SKELETON_KEY not in keys:
            raise ValidationError(
                f"{path} is missing {METADATA_KEY!r}/{SKELETON_KEY!r}. It looks like a plain "
                "Kimodo NPZ rather than a synthmotion one; it has no provenance to restore."
            )
        version = int(data[VERSION_KEY]) if VERSION_KEY in keys else 0
        if version > FORMAT_VERSION:
            raise ValidationError(
                f"{path} uses synthmotion NPZ format v{version}, but this build understands "
                f"up to v{FORMAT_VERSION}."
            )
        missing = [k for k in _REQUIRED_KEYS if k not in keys]
        if missing:
            raise ValidationError(f"{path} is missing required array(s): {missing}.")

        metadata_dict = json.loads(str(data[METADATA_KEY]))
        skeleton = SkeletonDefinition.from_dict(json.loads(str(data[SKELETON_KEY])))
        up_axis = metadata_dict.pop("up_axis", "y")
        metadata = GenerationMetadata.from_dict(metadata_dict)
        fields = {_KEY_TO_FIELD[key]: np.asarray(data[key]) for key in _KEY_TO_FIELD if key in keys}

    return MotionSequence(skeleton=skeleton, metadata=metadata, up_axis=up_axis, **fields)
