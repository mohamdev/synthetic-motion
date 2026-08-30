"""NPZ serialization round-trips and error handling."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from synthmotion.errors import ConfigurationError, ValidationError
from synthmotion.io.npz import FORMAT_VERSION, METADATA_KEY, VERSION_KEY, load_npz, save_npz
from synthmotion.motion.types import MotionSequence


def test_roundtrip_preserves_arrays_and_provenance(motion: MotionSequence, tmp_path: Path) -> None:
    path = save_npz(motion, tmp_path / "clip.npz")
    restored = load_npz(path)

    np.testing.assert_array_equal(restored.joints_3d, motion.joints_3d)
    np.testing.assert_array_equal(restored.local_rotations, motion.local_rotations)
    np.testing.assert_array_equal(restored.global_rotations, motion.global_rotations)
    np.testing.assert_array_equal(restored.root_positions, motion.root_positions)
    np.testing.assert_array_equal(restored.foot_contacts, motion.foot_contacts)
    np.testing.assert_array_equal(restored.root_heading, motion.root_heading)
    assert restored.skeleton == motion.skeleton
    assert restored.metadata == motion.metadata
    assert restored.up_axis == motion.up_axis


def test_roundtrip_without_optional_arrays(motion: MotionSequence, tmp_path: Path) -> None:
    lean = dataclasses.replace(motion, foot_contacts=None, smooth_root_positions=None, root_heading=None)
    restored = load_npz(save_npz(lean, tmp_path / "lean.npz"))
    assert restored.foot_contacts is None
    assert restored.smooth_root_positions is None
    assert restored.root_heading is None


def test_extension_is_added(motion: MotionSequence, tmp_path: Path) -> None:
    assert save_npz(motion, tmp_path / "clip").name == "clip.npz"


def test_parent_directories_are_created(motion: MotionSequence, tmp_path: Path) -> None:
    path = save_npz(motion, tmp_path / "a" / "b" / "clip.npz")
    assert path.is_file()


def test_saving_onto_a_directory_is_rejected(motion: MotionSequence, tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="is a directory"):
        save_npz(motion, tmp_path)


def test_uses_kimodo_array_names(motion: MotionSequence, tmp_path: Path) -> None:
    # Our NPZ must stay loadable by Kimodo's own tooling and interactive demo.
    with np.load(save_npz(motion, tmp_path / "clip.npz")) as data:
        assert {"posed_joints", "local_rot_mats", "global_rot_mats", "root_positions"} <= set(data.files)


def test_missing_file_reports_the_path(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="No such motion file"):
        load_npz(tmp_path / "absent.npz")


def test_plain_kimodo_npz_is_rejected(motion: MotionSequence, tmp_path: Path) -> None:
    path = tmp_path / "plain.npz"
    np.savez(path, posed_joints=motion.joints_3d)
    with pytest.raises(ValidationError, match="plain Kimodo NPZ"):
        load_npz(path)


def test_future_format_version_is_rejected(motion: MotionSequence, tmp_path: Path) -> None:
    path = save_npz(motion, tmp_path / "clip.npz")
    with np.load(path) as data:
        arrays = dict(data)
    arrays[VERSION_KEY] = np.array(FORMAT_VERSION + 1)
    np.savez(path, **arrays)
    with pytest.raises(ValidationError, match="format v"):
        load_npz(path)


def test_missing_required_array_is_reported(motion: MotionSequence, tmp_path: Path) -> None:
    path = save_npz(motion, tmp_path / "clip.npz")
    with np.load(path) as data:
        arrays = {k: v for k, v in data.items() if k != "global_rot_mats"}
    np.savez(path, **arrays)
    with pytest.raises(ValidationError, match="global_rot_mats"):
        load_npz(path)


def test_metadata_is_stored_as_readable_json(motion: MotionSequence, tmp_path: Path) -> None:
    with np.load(save_npz(motion, tmp_path / "clip.npz")) as data:
        payload = json.loads(str(data[METADATA_KEY]))
    assert payload["prompt"] == motion.metadata.prompt
    assert payload["up_axis"] == motion.up_axis
