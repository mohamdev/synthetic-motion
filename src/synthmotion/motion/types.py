"""Canonical runtime motion representation.

This is the contract between motion generation and everything downstream
(validation, retargeting, rendering, dataset packaging).  It is deliberately
NumPy-only: no ``torch.Tensor`` crosses this boundary, so consumers never need a
CUDA build and arrays can be memory-mapped, sliced and serialized cheaply.

Array shape conventions used throughout the project::

    T  number of frames
    J  number of joints
    C  number of foot-contact channels

    joints_3d              [T, J, 3]      world-space joint positions, metres
    local_rotations        [T, J, 3, 3]   parent-relative rotation matrices
    global_rotations       [T, J, 3, 3]   world-space rotation matrices
    root_positions         [T, 3]         actual root joint trajectory
    smooth_root_positions  [T, 3]         model's smoothed root trajectory
    foot_contacts          [T, C]         per-channel contact, in [0, 1]
    root_heading           [T, 2]         heading direction as (cos, sin)

Up-axis and handedness follow the generating model and are recorded in
:attr:`MotionSequence.up_axis`; for Kimodo/SOMA this is Y-up.
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from ..errors import ConfigurationError, ValidationError
from .skeleton import SkeletonDefinition

#: Storage dtype for every float array in a MotionSequence. float32 halves the
#: on-disk size versus float64 and matches what renderers and training code want.
MOTION_DTYPE = np.float32

# Maximum sequence length Kimodo supports (10 s at 30 fps); also a sane global
# guard against accidentally requesting a 10-minute clip.
MAX_DURATION_SECONDS = 10.0


@dataclass(frozen=True)
class PromptSegment:
    """One timed segment of a multi-part motion.

    Kimodo generates a sequence of prompts as consecutive segments blended at
    the seams. Keeping segments explicit (rather than pasting one long sentence)
    means we know which frames were *asked* to contain which action, so the
    validator can check each part where it was requested instead of hunting for
    it across the whole clip.
    """

    prompt: str
    duration_seconds: float

    def __post_init__(self) -> None:
        if not self.prompt or not self.prompt.strip():
            raise ConfigurationError("Segment prompt must be a non-empty string.")
        if not np.isfinite(self.duration_seconds) or self.duration_seconds <= 0:
            raise ConfigurationError(
                f"Segment duration_seconds must be positive and finite; got "
                f"{self.duration_seconds!r} for {self.prompt!r}."
            )

    def num_frames(self, fps: float) -> int:
        return max(1, int(round(self.duration_seconds * fps)))


@dataclass(frozen=True)
class MotionGenerationRequest:
    """One text-to-motion request, of one or more timed segments.

    Attributes:
        prompt: Natural-language description of the motion. Must be non-empty.
            With ``segments`` set this is the human-readable summary of the whole
            clip; the segments carry what is actually sent to the model.
        duration_seconds: Clip length for a single-segment request. Ignored when
            ``segments`` is set, where the total is the sum of the segments.
        seed: RNG seed. ``None`` means non-deterministic.
        num_samples: Number of independent samples to draw for this prompt.
        segments: Ordered segments. Empty means a single segment built from
            ``prompt`` and ``duration_seconds``.
        semantics: Structured labels carried through to the metadata. Populated
            from a :class:`~synthmotion.semantics.spec.SemanticMotionSpec`.
    """

    prompt: str
    duration_seconds: float = 4.0
    seed: int | None = None
    num_samples: int = 1
    segments: tuple[PromptSegment, ...] = ()
    semantics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.prompt or not self.prompt.strip():
            raise ConfigurationError("prompt must be a non-empty string.")
        if not self.segments:
            if not np.isfinite(self.duration_seconds) or self.duration_seconds <= 0:
                raise ConfigurationError(
                    f"duration_seconds must be a positive finite number; got {self.duration_seconds!r}."
                )
        if self.total_duration_seconds > MAX_DURATION_SECONDS:
            raise ConfigurationError(
                f"Total duration {self.total_duration_seconds:.2f} s exceeds the "
                f"{MAX_DURATION_SECONDS} s limit of the Kimodo models. Generate several "
                "clips and stitch them instead."
            )
        if self.num_samples < 1:
            raise ConfigurationError(f"num_samples must be >= 1; got {self.num_samples}.")
        if self.seed is not None and not 0 <= self.seed < 2**32:
            raise ConfigurationError(f"seed must fit in uint32; got {self.seed}.")

    @property
    def resolved_segments(self) -> tuple[PromptSegment, ...]:
        """The segments to generate; always at least one."""
        if self.segments:
            return self.segments
        return (PromptSegment(prompt=self.prompt, duration_seconds=self.duration_seconds),)

    @property
    def total_duration_seconds(self) -> float:
        if self.segments:
            return float(sum(s.duration_seconds for s in self.segments))
        return float(self.duration_seconds)

    def num_frames(self, fps: float) -> int:
        """Total frame count this request maps to at ``fps``."""
        return sum(segment.num_frames(fps) for segment in self.resolved_segments)

    def segment_frame_bounds(self, fps: float) -> tuple[tuple[int, int], ...]:
        """``(start, end)`` frame index per segment, end-exclusive.

        These bounds are what lets the validator ask "was there a jump *in the
        jump segment*" rather than "was there a jump anywhere".
        """
        bounds = []
        cursor = 0
        for segment in self.resolved_segments:
            frames = segment.num_frames(fps)
            bounds.append((cursor, cursor + frames))
            cursor += frames
        return tuple(bounds)


@dataclass(frozen=True)
class GenerationMetadata:
    """Provenance for one generated clip.

    Everything needed to re-run the generation lives here.  ``extra`` is the
    designated extension point: later stages (semantic labels, renderer version,
    avatar id, scene and camera parameters) add keys there rather than growing
    this dataclass, so old NPZ files stay readable.
    """

    prompt: str
    generator: str
    model_name: str
    fps: float
    num_frames: int
    skeleton_name: str
    seed: int | None = None
    model_repo_id: str | None = None
    model_revision: str | None = None
    kimodo_git_rev: str | None = None
    diffusion_steps: int | None = None
    cfg_type: str | None = None
    cfg_weights: tuple[float, ...] | None = None
    post_processing: bool | None = None
    text_encoder: str | None = None
    text_encoder_device: str | None = None
    created_at: str = field(default_factory=lambda: _dt.datetime.now(_dt.timezone.utc).isoformat())
    extra: Mapping[str, Any] = field(default_factory=dict)

    @property
    def duration_seconds(self) -> float:
        return self.num_frames / self.fps

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "generator": self.generator,
            "model_name": self.model_name,
            "fps": self.fps,
            "num_frames": self.num_frames,
            "skeleton_name": self.skeleton_name,
            "seed": self.seed,
            "model_repo_id": self.model_repo_id,
            "model_revision": self.model_revision,
            "kimodo_git_rev": self.kimodo_git_rev,
            "diffusion_steps": self.diffusion_steps,
            "cfg_type": self.cfg_type,
            "cfg_weights": list(self.cfg_weights) if self.cfg_weights is not None else None,
            "post_processing": self.post_processing,
            "text_encoder": self.text_encoder,
            "text_encoder_device": self.text_encoder_device,
            "created_at": self.created_at,
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GenerationMetadata:
        weights = data.get("cfg_weights")
        return cls(
            prompt=str(data["prompt"]),
            generator=str(data["generator"]),
            model_name=str(data["model_name"]),
            fps=float(data["fps"]),
            num_frames=int(data["num_frames"]),
            skeleton_name=str(data["skeleton_name"]),
            seed=None if data.get("seed") is None else int(data["seed"]),
            model_repo_id=data.get("model_repo_id"),
            model_revision=data.get("model_revision"),
            kimodo_git_rev=data.get("kimodo_git_rev"),
            diffusion_steps=(None if data.get("diffusion_steps") is None else int(data["diffusion_steps"])),
            cfg_type=data.get("cfg_type"),
            cfg_weights=None if weights is None else tuple(float(w) for w in weights),
            post_processing=data.get("post_processing"),
            text_encoder=data.get("text_encoder"),
            text_encoder_device=data.get("text_encoder_device"),
            created_at=str(data.get("created_at", "")),
            extra=dict(data.get("extra") or {}),
        )

    def with_extra(self, **values: Any) -> GenerationMetadata:
        """Return a copy with additional ``extra`` keys merged in."""
        return replace(self, extra={**self.extra, **values})


def _as_array(name: str, value: Any, shape: tuple[int | None, ...]) -> np.ndarray:
    """Coerce to a contiguous float32 array and check rank, shape and finiteness."""
    array = np.ascontiguousarray(np.asarray(value, dtype=MOTION_DTYPE))
    if array.ndim != len(shape):
        raise ValidationError(f"{name}: expected {len(shape)} dimensions {shape}, got shape {array.shape}.")
    for axis, (actual, expected) in enumerate(zip(array.shape, shape, strict=True)):
        if expected is not None and actual != expected:
            raise ValidationError(
                f"{name}: expected axis {axis} to be {expected}, got {actual} (shape {array.shape})."
            )
    if not np.isfinite(array).all():
        bad = int((~np.isfinite(array)).sum())
        raise ValidationError(f"{name}: contains {bad} non-finite value(s) (NaN or Inf).")
    return array


@dataclass(frozen=True)
class MotionSequence:
    """A single generated motion clip in canonical form.

    All arrays are float32 and share the same leading frame axis ``T``.  Shapes
    are validated on construction; see the module docstring for the conventions.

    Attributes:
        joints_3d: ``[T, J, 3]`` world-space joint positions in metres.
        local_rotations: ``[T, J, 3, 3]`` parent-relative rotation matrices.
        global_rotations: ``[T, J, 3, 3]`` world-space rotation matrices.
        root_positions: ``[T, 3]`` root joint trajectory.
        skeleton: Joint names, hierarchy and semantic groups.
        metadata: Full generation provenance.
        foot_contacts: ``[T, C]`` contact signal, or ``None`` if not produced.
        smooth_root_positions: ``[T, 3]`` smoothed root, or ``None``.
        root_heading: ``[T, 2]`` heading direction, or ``None``.
        up_axis: World up axis of ``joints_3d``. Kimodo/SOMA is ``"y"``.
    """

    joints_3d: np.ndarray
    local_rotations: np.ndarray
    global_rotations: np.ndarray
    root_positions: np.ndarray
    skeleton: SkeletonDefinition
    metadata: GenerationMetadata
    foot_contacts: np.ndarray | None = None
    smooth_root_positions: np.ndarray | None = None
    root_heading: np.ndarray | None = None
    up_axis: str = "y"

    def __post_init__(self) -> None:
        joints = _as_array("joints_3d", self.joints_3d, (None, None, 3))
        num_frames, num_joints = joints.shape[0], joints.shape[1]

        if num_frames < 1:
            raise ValidationError("joints_3d must contain at least one frame.")
        if num_joints != self.skeleton.num_joints:
            raise ValidationError(
                f"joints_3d has J={num_joints} but skeleton {self.skeleton.name!r} "
                f"defines {self.skeleton.num_joints} joints."
            )
        if self.up_axis not in ("x", "y", "z"):
            raise ValidationError(f"up_axis must be one of x/y/z; got {self.up_axis!r}.")

        object.__setattr__(self, "joints_3d", joints)
        object.__setattr__(
            self,
            "local_rotations",
            _as_array("local_rotations", self.local_rotations, (num_frames, num_joints, 3, 3)),
        )
        object.__setattr__(
            self,
            "global_rotations",
            _as_array("global_rotations", self.global_rotations, (num_frames, num_joints, 3, 3)),
        )
        object.__setattr__(
            self, "root_positions", _as_array("root_positions", self.root_positions, (num_frames, 3))
        )

        if self.foot_contacts is not None:
            contacts = _as_array("foot_contacts", self.foot_contacts, (num_frames, None))
            expected = self.skeleton.contact_channels
            if expected and contacts.shape[1] != len(expected):
                raise ValidationError(
                    f"foot_contacts has C={contacts.shape[1]} but skeleton "
                    f"{self.skeleton.name!r} declares {len(expected)} contact channels "
                    f"({', '.join(expected)})."
                )
            object.__setattr__(self, "foot_contacts", contacts)

        if self.smooth_root_positions is not None:
            object.__setattr__(
                self,
                "smooth_root_positions",
                _as_array("smooth_root_positions", self.smooth_root_positions, (num_frames, 3)),
            )
        if self.root_heading is not None:
            object.__setattr__(
                self, "root_heading", _as_array("root_heading", self.root_heading, (num_frames, 2))
            )

        if self.metadata.num_frames != num_frames:
            raise ValidationError(
                f"metadata.num_frames={self.metadata.num_frames} disagrees with the "
                f"{num_frames} frames actually present."
            )
        if self.metadata.skeleton_name != self.skeleton.name:
            raise ValidationError(
                f"metadata.skeleton_name={self.metadata.skeleton_name!r} disagrees with "
                f"skeleton.name={self.skeleton.name!r}."
            )
        if self.metadata.fps <= 0:
            raise ValidationError(f"metadata.fps must be positive; got {self.metadata.fps}.")

    # -- derived quantities -------------------------------------------------

    @property
    def num_frames(self) -> int:
        return int(self.joints_3d.shape[0])

    @property
    def num_joints(self) -> int:
        return int(self.joints_3d.shape[1])

    @property
    def fps(self) -> float:
        return self.metadata.fps

    @property
    def duration_seconds(self) -> float:
        return self.num_frames / self.fps

    @property
    def timestamps(self) -> np.ndarray:
        """``[T]`` seconds from clip start."""
        return np.arange(self.num_frames, dtype=MOTION_DTYPE) / self.fps

    def joints_for(self, group_name: str) -> np.ndarray:
        """``[T, K, 3]`` positions for a semantic group (empty ``K`` if undefined)."""
        indices = self.skeleton.group(group_name)
        return self.joints_3d[:, list(indices), :]
