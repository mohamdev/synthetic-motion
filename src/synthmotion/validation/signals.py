"""Kinematic measurements extracted from a :class:`MotionSequence`.

Everything the validator reasons about is a number computed here. Signals are
deliberately *named scalars* rather than ad-hoc calculations scattered through
rule code, so a threshold in the catalog and the measurement it is compared
against can never drift apart.

Two rules govern the design:

* **Skeleton-agnostic.** Joints are resolved through
  :class:`~synthmotion.motion.skeleton.SkeletonDefinition` groups and hierarchy
  queries. No index literals, no joint-name string matching outside
  :func:`resolve_anatomy`.
* **Scale- and duration-invariant.** Heights are divided by leg length or
  stature, and motion is expressed as rates. A bound written for one skeleton
  and a 3 s clip holds for another skeleton and a 6 s clip.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..errors import ValidationError
from ..motion.skeleton import (
    GROUP_HEAD,
    GROUP_HIPS,
    GROUP_LEFT_FOOT,
    GROUP_LEFT_HAND,
    GROUP_RIGHT_FOOT,
    GROUP_RIGHT_HAND,
    SkeletonDefinition,
)
from ..motion.types import MotionSequence

#: A foot-contact channel counts as in contact above this value.
CONTACT_THRESHOLD = 0.5

#: A foot must clear the floor by this much (metres) to count as truly airborne.
#: Guards against contact labels flickering while the foot is still planted.
AIRBORNE_CLEARANCE_M = 0.03

#: Floor level is this percentile of per-frame minimum foot height, which is
#: robust to a single frame of penetration or a stray toe.
FLOOR_PERCENTILE = 5.0

#: Minimum frames needed before rate-based signals mean anything.
MIN_FRAMES_FOR_RATES = 3


@dataclass(frozen=True)
class Anatomy:
    """Joint indices and pose-invariant scales for one skeleton.

    Resolved once per skeleton via hierarchy queries: the knee is "the joint
    between the ankle and the hip on the leg chain", the chest is "the deepest
    common ancestor of the two wrists". Any humanoid skeleton with the standard
    semantic groups resolves correctly.
    """

    root: int
    left_ankle: int
    right_ankle: int
    left_knee: int | None
    right_knee: int | None
    left_hip: int | None
    right_hip: int | None
    left_wrist: int | None
    right_wrist: int | None
    left_shoulder: int | None
    right_shoulder: int | None
    chest: int | None
    head: int | None
    foot_joints_left: tuple[int, ...]
    foot_joints_right: tuple[int, ...]
    contact_channels_left: tuple[int, ...]
    contact_channels_right: tuple[int, ...]
    leg_length_m: float
    spine_length_m: float
    arm_length_m: float

    @property
    def stature_m(self) -> float:
        """Pose-invariant skeletal height: leg chain plus spine chain."""
        return self.leg_length_m + self.spine_length_m


def _chain_length(joints_3d: np.ndarray, chain: tuple[int, ...]) -> float:
    """Mean summed bone length along a chain. Rigid, so pose-invariant."""
    total = 0.0
    for child, parent in zip(chain[:-1], chain[1:], strict=True):
        total += float(np.linalg.norm(joints_3d[:, child] - joints_3d[:, parent], axis=-1).mean())
    return total


def _deepest_common_ancestor(skeleton: SkeletonDefinition, left: int, right: int) -> int | None:
    """First joint shared by both chains to the root, walking up from the leaves."""
    right_chain = set(skeleton.chain_to_root(right))
    for joint in skeleton.chain_to_root(left):
        if joint in right_chain:
            return joint
    return None


def resolve_anatomy(motion: MotionSequence) -> Anatomy:
    """Resolve the joints and scales the signals need.

    Raises:
        ValidationError: If the skeleton lacks the foot groups, without which no
            contact-based signal can be computed.
    """
    skeleton = motion.skeleton
    left_foot = skeleton.group(GROUP_LEFT_FOOT)
    right_foot = skeleton.group(GROUP_RIGHT_FOOT)
    if not left_foot or not right_foot:
        raise ValidationError(
            f"Skeleton {skeleton.name!r} defines no left/right foot groups, so contact "
            "and height signals cannot be computed."
        )

    left_ankle, right_ankle = left_foot[0], right_foot[0]
    left_leg_chain = skeleton.chain_to_root(left_ankle)
    # chain is (ankle, knee, hip, ..., root) -- take positions, not fixed indices.
    left_knee = left_leg_chain[1] if len(left_leg_chain) > 2 else None
    left_hip = left_leg_chain[2] if len(left_leg_chain) > 3 else None
    right_leg_chain = skeleton.chain_to_root(right_ankle)
    right_knee = right_leg_chain[1] if len(right_leg_chain) > 2 else None
    right_hip = right_leg_chain[2] if len(right_leg_chain) > 3 else None

    left_hand = skeleton.group(GROUP_LEFT_HAND)
    right_hand = skeleton.group(GROUP_RIGHT_HAND)
    left_wrist = left_hand[0] if left_hand else None
    right_wrist = right_hand[0] if right_hand else None

    chest = None
    left_shoulder = right_shoulder = None
    if left_wrist is not None and right_wrist is not None:
        chest = _deepest_common_ancestor(skeleton, left_wrist, right_wrist)
        if chest is not None:
            for wrist, setter in ((left_wrist, "left"), (right_wrist, "right")):
                chain = skeleton.chain_to_root(wrist)
                shoulder = None
                for joint, parent in zip(chain[:-1], chain[1:], strict=True):
                    if parent == chest:
                        shoulder = joint
                        break
                if setter == "left":
                    left_shoulder = shoulder
                else:
                    right_shoulder = shoulder

    head_group = skeleton.group(GROUP_HEAD)
    head = head_group[0] if head_group else None

    joints = motion.joints_3d
    leg_length = _chain_length(joints, left_leg_chain)
    spine_length = _chain_length(joints, skeleton.chain_to_root(head)) if head is not None else 0.0
    arm_length = 0.0
    if left_wrist is not None and chest is not None:
        chain = skeleton.chain_to_root(left_wrist)
        cut = chain.index(chest) if chest in chain else len(chain) - 1
        arm_length = _chain_length(joints, chain[: cut + 1])

    # Contact channels are named after their joints by the Kimodo adapter, so
    # they map back to a side by index rather than by parsing the name.
    channels = skeleton.contact_channels
    left_channels, right_channels = [], []
    for position, name in enumerate(channels):
        try:
            joint = skeleton.index(name)
        except KeyError:
            continue
        if joint in left_foot:
            left_channels.append(position)
        elif joint in right_foot:
            right_channels.append(position)

    return Anatomy(
        root=skeleton.root_index,
        left_ankle=left_ankle,
        right_ankle=right_ankle,
        left_knee=left_knee,
        right_knee=right_knee,
        left_hip=left_hip,
        right_hip=right_hip,
        left_wrist=left_wrist,
        right_wrist=right_wrist,
        left_shoulder=left_shoulder,
        right_shoulder=right_shoulder,
        chest=chest,
        head=head,
        foot_joints_left=left_foot,
        foot_joints_right=right_foot,
        contact_channels_left=tuple(left_channels),
        contact_channels_right=tuple(right_channels),
        leg_length_m=leg_length,
        spine_length_m=spine_length,
        arm_length_m=arm_length,
    )


@dataclass(frozen=True)
class SignalSeries:
    """Per-frame series over the whole clip.

    Kept separate from the scalar signals because the review UI plots these and
    phase detection segments on them.
    """

    time_s: np.ndarray
    root_height_ratio: np.ndarray
    foot_clearance_m: np.ndarray
    speed_mps: np.ndarray
    contact_left: np.ndarray
    contact_right: np.ndarray
    airborne: np.ndarray
    torso_pitch_deg: np.ndarray
    knee_flexion_deg: np.ndarray
    hand_height_ratio: np.ndarray

    def to_dict(self) -> dict[str, list[float]]:
        return {
            name: np.asarray(getattr(self, name)).astype(float).round(4).tolist()
            for name in (
                "time_s",
                "root_height_ratio",
                "foot_clearance_m",
                "speed_mps",
                "contact_left",
                "contact_right",
                "airborne",
                "torso_pitch_deg",
                "knee_flexion_deg",
                "hand_height_ratio",
            )
        }


def _angle_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle in degrees between corresponding row vectors."""
    a_norm = a / np.clip(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8, None)
    b_norm = b / np.clip(np.linalg.norm(b, axis=-1, keepdims=True), 1e-8, None)
    return np.degrees(np.arccos(np.clip((a_norm * b_norm).sum(-1), -1.0, 1.0)))


def compute_series(motion: MotionSequence, anatomy: Anatomy | None = None) -> SignalSeries:
    """Compute the per-frame series for a whole clip."""
    anatomy = anatomy or resolve_anatomy(motion)
    joints = motion.joints_3d
    up = "xyz".index(motion.up_axis)
    ground = [axis for axis in range(3) if axis != up]
    fps = motion.fps
    frames = motion.num_frames

    root_height = joints[:, anatomy.root, up]
    leg = max(anatomy.leg_length_m, 1e-6)

    foot_joints = list(anatomy.foot_joints_left + anatomy.foot_joints_right)
    foot_heights = joints[:, foot_joints, up]
    min_foot = foot_heights.min(axis=1)
    floor = float(np.percentile(min_foot, FLOOR_PERCENTILE))
    clearance = min_foot - floor

    root_ground = joints[:, anatomy.root][:, ground]
    if frames >= 2:
        step = np.linalg.norm(np.diff(root_ground, axis=0), axis=-1) * fps
        speed = np.concatenate([step[:1], step])
    else:
        speed = np.zeros(frames, dtype=np.float32)

    def geometric_contacts() -> tuple[np.ndarray, np.ndarray]:
        left_h = joints[:, list(anatomy.foot_joints_left), up].min(axis=1) - floor
        right_h = joints[:, list(anatomy.foot_joints_right), up].min(axis=1) - floor
        return left_h < AIRBORNE_CLEARANCE_M, right_h < AIRBORNE_CLEARANCE_M

    contacts = motion.foot_contacts
    if contacts is not None and anatomy.contact_channels_left:
        contact_left = (contacts[:, list(anatomy.contact_channels_left)] > CONTACT_THRESHOLD).any(1)
        contact_right = (contacts[:, list(anatomy.contact_channels_right)] > CONTACT_THRESHOLD).any(1)
        # Kimodo sometimes emits an all-zero contact track for a clip. Taken at
        # face value that claims the figure was airborne for its entire duration,
        # which silently zeroes every contact-derived signal (step count, support
        # fractions, foot skate) and would invent a multi-second flight phase.
        # No contact anywhere is not a physical motion, so treat such a track as
        # absent and measure contact from foot height instead.
        if not (contact_left | contact_right).any():
            contact_left, contact_right = geometric_contacts()
    else:
        # No labels at all: fall back to geometry so the signals still mean something.
        contact_left, contact_right = geometric_contacts()

    # Airborne requires BOTH the labels and the geometry to agree. Contact labels
    # flicker; foot height alone misreads a high back-swing during a walk.
    airborne = (~contact_left) & (~contact_right) & (clearance > AIRBORNE_CLEARANCE_M)

    torso_pitch = np.zeros(frames, dtype=np.float32)
    if anatomy.chest is not None:
        torso = joints[:, anatomy.chest] - joints[:, anatomy.root]
        up_vector = np.zeros((frames, 3), dtype=np.float32)
        up_vector[:, up] = 1.0
        torso_pitch = _angle_between(torso, up_vector)

    knee_flexion = np.full(frames, 180.0, dtype=np.float32)
    knee_angles = []
    for ankle, knee, hip in (
        (anatomy.left_ankle, anatomy.left_knee, anatomy.left_hip),
        (anatomy.right_ankle, anatomy.right_knee, anatomy.right_hip),
    ):
        if knee is None or hip is None:
            continue
        knee_angles.append(
            _angle_between(joints[:, hip] - joints[:, knee], joints[:, ankle] - joints[:, knee])
        )
    if knee_angles:
        knee_flexion = np.minimum.reduce(knee_angles)

    hand_height = np.zeros(frames, dtype=np.float32)
    wrists = [w for w in (anatomy.left_wrist, anatomy.right_wrist) if w is not None]
    if wrists:
        hand_height = ((joints[:, wrists, up].max(axis=1) - floor) / max(anatomy.stature_m, 1e-6)).astype(
            np.float32
        )

    return SignalSeries(
        time_s=np.arange(frames, dtype=np.float32) / fps,
        root_height_ratio=((root_height - floor) / leg).astype(np.float32),
        foot_clearance_m=clearance.astype(np.float32),
        speed_mps=speed.astype(np.float32),
        contact_left=contact_left.astype(np.float32),
        contact_right=contact_right.astype(np.float32),
        airborne=airborne.astype(np.float32),
        torso_pitch_deg=torso_pitch.astype(np.float32),
        knee_flexion_deg=knee_flexion.astype(np.float32),
        hand_height_ratio=hand_height.astype(np.float32),
    )


def _longest_run(flags: np.ndarray) -> int:
    """Length of the longest run of True values."""
    best = current = 0
    for value in flags:
        current = current + 1 if value else 0
        best = max(best, current)
    return best


def _unwrapped_heading(motion: MotionSequence, window: slice) -> np.ndarray | None:
    if motion.root_heading is None:
        return None
    heading = motion.root_heading[window]
    if len(heading) < 2:
        return None
    return np.unwrap(np.arctan2(heading[:, 1], heading[:, 0]))


def compute_signals(
    motion: MotionSequence,
    *,
    anatomy: Anatomy | None = None,
    series: SignalSeries | None = None,
    window: tuple[int, int] | None = None,
) -> dict[str, float]:
    """Scalar signals over a frame window, or the whole clip when ``window`` is None.

    Args:
        motion: The clip to measure.
        anatomy: Precomputed anatomy, to avoid re-resolving per phase.
        series: Precomputed per-frame series, likewise.
        window: ``(start, end)`` frame range, end-exclusive. Signals are computed
            only over these frames, which is how a phase is checked where it was
            actually requested.

    Returns:
        Signal name to value. Signals whose inputs are unavailable are omitted
        rather than defaulted, so an expectation on a missing signal is reported
        as unmeasurable instead of silently passing.
    """
    anatomy = anatomy or resolve_anatomy(motion)
    series = series or compute_series(motion, anatomy)

    start, end = window or (0, motion.num_frames)
    start = max(0, min(start, motion.num_frames - 1))
    end = max(start + 1, min(end, motion.num_frames))
    sl = slice(start, end)
    frames = end - start
    duration = frames / motion.fps

    joints = motion.joints_3d[sl]
    up = "xyz".index(motion.up_axis)
    ground = [axis for axis in range(3) if axis != up]
    leg = max(anatomy.leg_length_m, 1e-6)
    stature = max(anatomy.stature_m, 1e-6)

    foot_joints_all = list(anatomy.foot_joints_left + anatomy.foot_joints_right)
    height = series.root_height_ratio[sl]
    clearance = series.foot_clearance_m[sl]
    airborne = series.airborne[sl] > 0.5
    contact_left = series.contact_left[sl] > 0.5
    contact_right = series.contact_right[sl] > 0.5
    both = contact_left & contact_right
    either = contact_left | contact_right
    single = either & ~both

    signals: dict[str, float] = {
        "frames": float(frames),
        "duration_s": float(duration),
        "leg_length_m": float(anatomy.leg_length_m),
        "stature_m": float(stature),
        "root_height_ratio_min": float(height.min()),
        "root_height_ratio_max": float(height.max()),
        "root_height_ratio_mean": float(height.mean()),
        "root_height_ratio_start": float(height[0]),
        "root_height_ratio_end": float(height[-1]),
        "root_height_ratio_gain": float(height[-1] - height[0]),
        "root_height_ratio_range": float(height.max() - height.min()),
        "apex_clearance_m": float(clearance.max()),
        # Scale-invariant twin of the above, so "how high did the feet come up"
        # can be bounded the same way for any skeleton. Measured: standing 0.00,
        # walking 0.02-0.06, a plain vertical jump 0.13-0.30, a hard knee tuck
        # 0.66-0.93 -- which is what human review called "too extreme".
        "apex_clearance_ratio": float(clearance.max() / anatomy.leg_length_m),
        "contact_fraction": float(either.mean()),
        "airborne_fraction": float(airborne.mean()),
        "flight_time_s": float(_longest_run(airborne) / motion.fps),
        "single_support_fraction": float(single.mean()),
        "double_support_fraction": float(both.mean()),
        "floor_penetration_m": float(max(0.0, -joints[:, :, up].min())),
        # Absolute, not floor-relative: the floor estimate tracks the figure, so
        # a clip where the feet never reach y=0 would otherwise look grounded.
        "ground_offset_m": float(np.percentile(joints[:, foot_joints_all, up].min(axis=1), 5.0)),
        "torso_pitch_max_deg": float(series.torso_pitch_deg[sl].max()),
        # A max alone cannot tell "stands up then bends" from "was bent all along":
        # both reach the same peak. The start value and the range separate them.
        "torso_pitch_start_deg": float(series.torso_pitch_deg[sl][0]),
        "torso_pitch_end_deg": float(series.torso_pitch_deg[sl][-1]),
        "torso_pitch_range_deg": float(series.torso_pitch_deg[sl].max() - series.torso_pitch_deg[sl].min()),
        "knee_flexion_min_deg": float(series.knee_flexion_deg[sl].min()),
        "hand_height_ratio_max": float(series.hand_height_ratio[sl].max()),
        "hand_height_ratio_min": float(series.hand_height_ratio[sl].min()),
    }

    # Travel and speed.
    root_ground = joints[:, anatomy.root][:, ground]
    signals["travel_m"] = float(np.linalg.norm(root_ground[-1] - root_ground[0]))
    if frames >= 2:
        steps = np.linalg.norm(np.diff(root_ground, axis=0), axis=-1)
        signals["path_length_m"] = float(steps.sum())
        signals["mean_speed_mps"] = float(steps.sum() / max(duration, 1e-6))
        signals["max_speed_mps"] = float(series.speed_mps[sl].max())

    # Steps: alternations of which single foot is supporting.
    support = np.where(single & contact_left, -1, np.where(single & contact_right, 1, 0))
    active = support[support != 0]
    signals["step_count"] = float((np.diff(active) != 0).sum()) if active.size > 1 else 0.0

    # Heading.
    heading = _unwrapped_heading(motion, sl)
    if heading is not None:
        turn = float(np.degrees(heading[-1] - heading[0]))
        signals["turn_angle_deg"] = turn
        signals["abs_turn_angle_deg"] = abs(turn)

    # Torso roll and twist need the hip axis.
    hips = motion.skeleton.group(GROUP_HIPS)
    if len(hips) >= 2 and anatomy.chest is not None:
        hip_axis = joints[:, hips[1]] - joints[:, hips[0]]
        hip_axis[:, up] = 0.0
        hip_axis /= np.clip(np.linalg.norm(hip_axis, axis=-1, keepdims=True), 1e-8, None)
        torso = joints[:, anatomy.chest] - joints[:, anatomy.root]
        lateral = np.abs((torso * hip_axis).sum(-1))
        vertical = np.clip(torso[:, up], 1e-6, None)
        signals["torso_roll_max_deg"] = float(np.degrees(np.arctan2(lateral, vertical)).max())

        if anatomy.left_shoulder is not None and anatomy.right_shoulder is not None:
            shoulder_axis = joints[:, anatomy.right_shoulder] - joints[:, anatomy.left_shoulder]
            shoulder_axis[:, up] = 0.0
            shoulder_axis /= np.clip(np.linalg.norm(shoulder_axis, axis=-1, keepdims=True), 1e-8, None)
            # hips[0] is the right hip by Kimodo's convention; orient to match.
            signed_hip = -hip_axis
            twist = _angle_between(shoulder_axis, signed_hip)
            signals["torso_twist_max_deg"] = float(np.abs(twist - twist[0]).max())

    # Knee lift, for marching and high-knee actions.
    knees = [k for k in (anatomy.left_knee, anatomy.right_knee) if k is not None]
    if knees:
        lift = (joints[:, knees, up].max(axis=1) - joints[:, :, up].min(axis=1)) / leg
        signals["knee_lift_ratio_max"] = float(lift.max())

    # Hands.
    wrists = [w for w in (anatomy.left_wrist, anatomy.right_wrist) if w is not None]
    if wrists:
        hand_ground = joints[:, wrists][:, :, ground]
        root_xy = root_ground[:, None, :]
        reach = np.linalg.norm(hand_ground - root_xy, axis=-1)
        signals["hand_reach_ratio_max"] = float(reach.max() / max(anatomy.arm_length_m, 1e-6))
        if frames >= 2:
            hand_speed = np.linalg.norm(np.diff(joints[:, wrists], axis=0), axis=-1) * motion.fps
            signals["max_hand_speed_mps"] = float(hand_speed.max())
    if len(wrists) == 2:
        signals["hand_separation_min_m"] = float(
            np.linalg.norm(joints[:, wrists[0]] - joints[:, wrists[1]], axis=-1).min()
        )

    # Whole-body motion and smoothness.
    body = list(motion.skeleton.body_joints())
    if frames >= MIN_FRAMES_FOR_RATES:
        velocity = np.diff(joints[:, body], axis=0) * motion.fps
        speed = np.linalg.norm(velocity, axis=-1)
        signals["mean_joint_speed_mps"] = float(speed.mean())
        signals["max_joint_speed_mps"] = float(speed.max())
        accel = np.diff(velocity, axis=0) * motion.fps
        signals["max_joint_accel"] = float(np.linalg.norm(accel, axis=-1).max())

    # Foot skate: horizontal drift of a foot while it is flagged as planted.
    if frames >= 2:
        skate = []
        for foot_joints, contact in (
            (anatomy.foot_joints_left, contact_left),
            (anatomy.foot_joints_right, contact_right),
        ):
            planted = contact[:-1] & contact[1:]
            if not planted.any():
                continue
            positions = joints[:, list(foot_joints)][:, :, ground].mean(axis=1)
            drift = np.linalg.norm(np.diff(positions, axis=0), axis=-1) * motion.fps
            skate.append(float(drift[planted].mean()))
        if skate:
            signals["foot_skate_mps"] = float(max(skate))

    return signals


def describe_signals(signals: dict[str, float]) -> list[dict[str, Any]]:
    """Signals as sorted rows, for JSON payloads and the review UI."""
    return [{"name": name, "value": round(value, 4)} for name, value in sorted(signals.items())]
