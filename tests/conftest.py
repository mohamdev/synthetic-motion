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


# ---------------------------------------------------------------------------
# A minimal humanoid, for testing the signal and validation layers.
#
# Real Kimodo clips need a GPU and 16 GB of weights. These fixtures build
# motions with *known* properties (this root drops by exactly 40 cm, these feet
# leave the ground for exactly 10 frames) so a signal can be checked against
# ground truth rather than against another measurement.
# ---------------------------------------------------------------------------

HUMANOID_JOINTS = (
    ("Hips", -1),
    ("Spine", 0),
    ("Chest", 1),
    ("Head", 2),
    ("LeftShoulder", 2),
    ("LeftWrist", 4),
    ("RightShoulder", 2),
    ("RightWrist", 6),
    ("LeftHip", 0),
    ("LeftKnee", 8),
    ("LeftAnkle", 9),
    ("LeftToe", 10),
    ("RightHip", 0),
    ("RightKnee", 12),
    ("RightAnkle", 13),
    ("RightToe", 14),
)
J = {name: index for index, (name, _) in enumerate(HUMANOID_JOINTS)}


@pytest.fixture
def humanoid() -> SkeletonDefinition:
    """A 16-joint skeleton with the semantic groups the signals rely on."""
    return SkeletonDefinition(
        name="testhumanoid16",
        joint_names=tuple(name for name, _ in HUMANOID_JOINTS),
        parents=tuple(parent for _, parent in HUMANOID_JOINTS),
        groups={
            GROUP_ROOT: (J["Hips"],),
            "head": (J["Head"],),
            "hips": (J["RightHip"], J["LeftHip"]),  # Kimodo orders [right, left]
            GROUP_LEFT_FOOT: (J["LeftAnkle"], J["LeftToe"]),
            GROUP_RIGHT_FOOT: (J["RightAnkle"], J["RightToe"]),
            "left_hand": (J["LeftWrist"],),
            "right_hand": (J["RightWrist"],),
        },
        contact_channels=("LeftAnkle", "LeftToe", "RightAnkle", "RightToe"),
    )


THIGH = 0.45
SHIN = 0.45
HIP_OFFSET = 0.02  # small, so the leg chain is ~0.92 m and the hip axis is non-degenerate


def humanoid_motion(
    skeleton: SkeletonDefinition,
    *,
    num_frames: int = 60,
    fps: float = 30.0,
    root_height=None,
    foot_lift=None,
    forward=None,
    hand_height=None,
    prompt: str = "test motion",
    spec=None,
) -> MotionSequence:
    """Build a motion with directly controlled root height, lift and travel.

    Legs are solved with 2-link inverse kinematics so bone lengths stay rigid and
    the knee genuinely flexes as the pelvis drops -- a stretchy fixture would let
    a pose-invariance bug pass unnoticed.

    Args:
        root_height: Per-frame pelvis height in metres. Default: standing at 0.9.
        foot_lift: Per-frame height of BOTH feet above the floor. Non-zero means
            airborne.
        forward: Per-frame forward (+Z) displacement of the whole figure.
        hand_height: Per-frame wrist height. Default: hanging at 0.6.
    """
    import numpy as np

    def series(values, default):
        if values is None:
            return np.full(num_frames, default, dtype=np.float32)
        array = np.asarray(values, dtype=np.float32)
        if array.ndim == 0:
            return np.full(num_frames, float(array), dtype=np.float32)
        assert len(array) == num_frames, "series must match num_frames"
        return array

    root_y = series(root_height, 0.9)
    lift = series(foot_lift, 0.0)
    z = series(forward, 0.0)
    hands = series(hand_height, 0.6)

    joints = np.zeros((num_frames, skeleton.num_joints, 3), dtype=np.float32)
    for frame in range(num_frames):
        pelvis = float(root_y[frame])
        ankle_y = float(lift[frame])
        depth_z = float(z[frame])

        # Knee placement: two rigid links from hip down to the ankle. When the
        # pelvis is lower than THIGH+SHIN the knee swings forward, as in a squat.
        reach = min(max(pelvis - ankle_y, 1e-3), THIGH + SHIN - 1e-4)
        cos_hip = (THIGH**2 + reach**2 - SHIN**2) / (2 * THIGH * reach)
        hip_angle = float(np.arccos(np.clip(cos_hip, -1.0, 1.0)))
        knee_z = THIGH * float(np.sin(hip_angle))
        knee_y = pelvis - THIGH * float(np.cos(hip_angle))

        def put(name, x, height, depth=0.0, _f=frame, _z=depth_z):
            joints[_f, J[name]] = (x, height, _z + depth)

        put("Hips", 0.0, pelvis)
        put("Spine", 0.0, pelvis + 0.15)
        put("Chest", 0.0, pelvis + 0.30)
        put("Head", 0.0, pelvis + 0.55)
        for side, sign in (("Left", 1.0), ("Right", -1.0)):
            put(f"{side}Shoulder", 0.18 * sign, pelvis + 0.30)
            put(f"{side}Wrist", 0.22 * sign, float(hands[frame]))
            put(f"{side}Hip", HIP_OFFSET * sign, pelvis)
            put(f"{side}Knee", HIP_OFFSET * sign, knee_y, knee_z)
            put(f"{side}Ankle", HIP_OFFSET * sign, ankle_y)
            put(f"{side}Toe", HIP_OFFSET * sign, ankle_y, 0.08)

    identity = np.tile(np.eye(3, dtype=np.float32), (num_frames, skeleton.num_joints, 1, 1))
    contacts = np.tile((lift < 0.02).astype(np.float32)[:, None], (1, len(skeleton.contact_channels)))
    extra = {"semantics": spec.to_dict()} if spec is not None else {}
    metadata = GenerationMetadata(
        prompt=prompt,
        generator="test",
        model_name="test",
        fps=fps,
        num_frames=num_frames,
        skeleton_name=skeleton.name,
        extra=extra,
    )
    return MotionSequence(
        joints_3d=joints,
        local_rotations=identity,
        global_rotations=identity.copy(),
        root_positions=joints[:, skeleton.root_index, :].copy(),
        foot_contacts=contacts,
        root_heading=np.tile(np.array([1.0, 0.0], dtype=np.float32), (num_frames, 1)),
        skeleton=skeleton,
        metadata=metadata,
    )
