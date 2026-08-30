"""Rerun viewer for a :class:`~synthmotion.motion.types.MotionSequence`.

A research debugging tool: correctness first, simplicity second, polish last.
It logs joints, bones, the root trajectory, a floor reference and the
generation metadata onto a scrubbable timeline.

The viewer consumes only the canonical types -- it has no idea Kimodo exists,
which is exactly the decoupling the rest of the pipeline relies on.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import VisualizationUnavailableError
from ..motion.skeleton import (
    GROUP_HEAD,
    GROUP_LEFT_FOOT,
    GROUP_LEFT_HAND,
    GROUP_RIGHT_FOOT,
    GROUP_RIGHT_HAND,
    GROUP_ROOT,
)
from ..motion.types import MotionSequence

log = logging.getLogger(__name__)

APPLICATION_ID = "synthmotion"
TIMELINE = "frame"

# Left/right colouring makes mirrored-limb bugs obvious at a glance, which is
# the single most common thing to get wrong in a retargeting or export path.
_COLOR_DEFAULT = (200, 200, 200)
_COLOR_LEFT = (80, 170, 255)
_COLOR_RIGHT = (255, 140, 80)
_COLOR_ROOT = (255, 235, 90)
_COLOR_HEAD = (170, 255, 170)
_COLOR_BONE = (140, 140, 150)
_COLOR_TRAJECTORY = (255, 210, 60)
_COLOR_CONTACT = (60, 230, 120)

_FLOOR_HALF_EXTENT_MARGIN = 1.0
_FLOOR_STEP = 0.5


def _require_rerun() -> Any:
    try:
        import rerun as rr
    except ImportError as exc:
        raise VisualizationUnavailableError(
            f"rerun-sdk is not installed ({exc}).", "pip install 'rerun-sdk>=0.20'"
        ) from exc
    return rr


def _joint_colors(motion: MotionSequence) -> np.ndarray:
    """Per-joint RGB, keyed off the skeleton's semantic groups."""
    colors = np.tile(np.array(_COLOR_DEFAULT, dtype=np.uint8), (motion.num_joints, 1))
    for group, color in (
        (GROUP_LEFT_FOOT, _COLOR_LEFT),
        (GROUP_LEFT_HAND, _COLOR_LEFT),
        (GROUP_RIGHT_FOOT, _COLOR_RIGHT),
        (GROUP_RIGHT_HAND, _COLOR_RIGHT),
        (GROUP_HEAD, _COLOR_HEAD),
        (GROUP_ROOT, _COLOR_ROOT),
    ):
        indices = motion.skeleton.group(group)
        if indices:
            colors[list(indices)] = color
    return colors


def _floor_grid(motion: MotionSequence) -> list[np.ndarray]:
    """Ground-plane grid lines spanning the motion's horizontal extent.

    Without a static world reference it is impossible to tell translation from
    the camera drifting, which makes 'does this walk actually move forward?'
    unanswerable.
    """
    up = "xyz".index(motion.up_axis)
    ground = [axis for axis in range(3) if axis != up]

    positions = motion.joints_3d.reshape(-1, 3)
    lo = positions[:, ground].min(axis=0) - _FLOOR_HALF_EXTENT_MARGIN
    hi = positions[:, ground].max(axis=0) + _FLOOR_HALF_EXTENT_MARGIN
    lo = np.floor(lo / _FLOOR_STEP) * _FLOOR_STEP
    hi = np.ceil(hi / _FLOOR_STEP) * _FLOOR_STEP
    floor_height = float(positions[:, up].min())

    strips: list[np.ndarray] = []
    for moving, fixed in ((0, 1), (1, 0)):
        for value in np.arange(lo[fixed], hi[fixed] + _FLOOR_STEP / 2, _FLOOR_STEP):
            start = np.zeros(3, dtype=np.float32)
            end = np.zeros(3, dtype=np.float32)
            start[up] = end[up] = floor_height
            start[ground[fixed]] = end[ground[fixed]] = value
            start[ground[moving]] = lo[moving]
            end[ground[moving]] = hi[moving]
            strips.append(np.stack([start, end]))
    return strips


def _metadata_markdown(motion: MotionSequence) -> str:
    meta = motion.metadata
    rows = [
        ("prompt", meta.prompt),
        ("model", meta.model_name),
        ("checkpoint", f"{meta.model_repo_id} @ {(meta.model_revision or '?')[:12]}"),
        ("kimodo rev", (meta.kimodo_git_rev or "?")[:12]),
        ("seed", meta.seed),
        ("frames", f"{motion.num_frames} @ {motion.fps:g} fps ({motion.duration_seconds:.2f} s)"),
        ("skeleton", f"{motion.skeleton.name} ({motion.num_joints} joints)"),
        ("diffusion steps", meta.diffusion_steps),
        ("cfg", f"{meta.cfg_type} {meta.cfg_weights or ''}".strip()),
        ("post-processing", meta.post_processing),
        ("text encoder", f"{meta.text_encoder} on {meta.text_encoder_device}"),
        ("created", meta.created_at),
    ]
    lines = ["# Motion", "", "| field | value |", "| --- | --- |"]
    lines += [f"| {key} | {value} |" for key, value in rows]
    if meta.extra.get("stub_text_encoder"):
        lines += [
            "",
            "> **STUB TEXT ENCODER.** This clip is structurally valid but "
            "semantically meaningless -- it does not follow the prompt.",
        ]
    return "\n".join(lines)


def log_motion(motion: MotionSequence, *, entity_prefix: str = "motion") -> None:
    """Log one motion to the active Rerun recording.

    Args:
        motion: The sequence to visualise.
        entity_prefix: Root entity path, so several clips can share a recording.
    """
    rr = _require_rerun()

    up_axis = motion.up_axis.upper()
    rr.log("/", rr.ViewCoordinates(getattr(rr.ViewCoordinates, f"RIGHT_HAND_{up_axis}_UP")), static=True)
    rr.log(
        f"{entity_prefix}/metadata",
        rr.TextDocument(_metadata_markdown(motion), media_type="text/markdown"),
        static=True,
    )
    rr.log(
        f"{entity_prefix}/world/floor",
        rr.LineStrips3D(_floor_grid(motion), colors=[(70, 70, 78)], radii=[0.004]),
        static=True,
    )

    colors = _joint_colors(motion)
    labels = list(motion.skeleton.joint_names)
    root_index = motion.skeleton.root_index
    contact_indices = _contact_joint_indices(motion)

    for frame in range(motion.num_frames):
        rr.set_time(TIMELINE, sequence=frame)
        joints = motion.joints_3d[frame]

        rr.log(
            f"{entity_prefix}/skeleton/joints",
            rr.Points3D(joints, colors=colors, radii=0.018, labels=labels, show_labels=False),
        )
        rr.log(
            f"{entity_prefix}/skeleton/bones",
            rr.LineStrips3D(motion.skeleton.bone_segments(joints), colors=[_COLOR_BONE], radii=0.008),
        )
        # Trajectory grows with the timeline so the path travelled so far is visible.
        rr.log(
            f"{entity_prefix}/world/root_trajectory",
            rr.LineStrips3D(
                [motion.joints_3d[: frame + 1, root_index]], colors=[_COLOR_TRAJECTORY], radii=0.006
            ),
        )

        if motion.foot_contacts is not None and contact_indices:
            active = np.asarray(motion.foot_contacts[frame]) > 0.5
            in_contact = [idx for idx, on in zip(contact_indices, active, strict=True) if on]
            rr.log(
                f"{entity_prefix}/skeleton/contacts",
                rr.Points3D(joints[in_contact], colors=[_COLOR_CONTACT], radii=0.035),
            )
            for channel, value in zip(
                motion.skeleton.contact_channels, motion.foot_contacts[frame], strict=True
            ):
                rr.log(f"{entity_prefix}/plots/contacts/{channel}", rr.Scalars(float(value)))

        root_height = float(joints[root_index, "xyz".index(motion.up_axis)])
        rr.log(f"{entity_prefix}/plots/root_height", rr.Scalars(root_height))


def _contact_joint_indices(motion: MotionSequence) -> list[int]:
    """Joint index per contact channel; empty if the channels cannot be resolved.

    Contact channels are named after their joints by the Kimodo adapter, so this
    is a lookup rather than a hardcoded mapping. A skeleton that names them
    differently simply loses the 3D contact markers, not the whole viewer.
    """
    indices = []
    for channel in motion.skeleton.contact_channels:
        try:
            indices.append(motion.skeleton.index(channel))
        except KeyError:
            log.debug("Contact channel %r is not a joint name; skipping 3D contact markers.", channel)
            return []
    return indices


def show(
    motion: MotionSequence,
    *,
    save_path: str | Path | None = None,
    spawn: bool = True,
    connect_url: str | None = None,
    application_id: str = APPLICATION_ID,
) -> None:
    """Visualise a motion in the Rerun viewer.

    Args:
        motion: The sequence to show.
        save_path: Also write a ``.rrd`` recording here.
        spawn: Launch a local viewer process.
        connect_url: Connect to an already-running viewer instead of spawning.
        application_id: Rerun application id.
    """
    rr = _require_rerun()
    rr.init(application_id, spawn=spawn and connect_url is None)
    if connect_url:
        rr.connect_grpc(connect_url)
    if save_path is not None:
        path = Path(save_path)
        if path.suffix != ".rrd":
            path = path.with_suffix(".rrd")
        path.parent.mkdir(parents=True, exist_ok=True)
        rr.save(str(path))
        log.info("Saving Rerun recording to %s", path)

    log_motion(motion)
