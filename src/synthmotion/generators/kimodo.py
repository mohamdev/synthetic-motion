"""Kimodo backend for :class:`~synthmotion.motion.generator.MotionGenerator`.

This module is the only place in the project allowed to know about Kimodo's
Python API, its output dict keys, its env-var-driven text-encoder selection or
its torch tensors.  Everything it returns is canonical NumPy
:class:`~synthmotion.motion.types.MotionSequence`.

The model is loaded once and kept alive, so a loop over prompts pays the
multi-GB load exactly once.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterable
from dataclasses import replace
from typing import Any

import numpy as np

from ..config import KimodoConfig
from ..errors import CheckpointUnavailableError, KimodoNotInstalledError
from ..motion.generator import MotionGenerator
from ..motion.skeleton import SkeletonDefinition
from ..motion.types import GenerationMetadata, MotionGenerationRequest, MotionSequence
from ..pins import KIMODO_GIT_REV
from ..preflight import require_generation_ready
from .kimodo_skeleton import skeleton_definition_from_kimodo
from .text_encoder import StubTextEncoder

log = logging.getLogger(__name__)

GENERATOR_NAME = "kimodo"

#: Kimodo's generation output keys -> our MotionSequence field names.
_OUTPUT_KEYS = {
    "posed_joints": "joints_3d",
    "local_rot_mats": "local_rotations",
    "global_rot_mats": "global_rotations",
    "root_positions": "root_positions",
    "foot_contacts": "foot_contacts",
    "smooth_root_pos": "smooth_root_positions",
    "global_root_heading": "root_heading",
}
_REQUIRED_OUTPUT_KEYS = ("posed_joints", "local_rot_mats", "global_rot_mats", "root_positions")

# Hugging Face lays snapshots out as <cache>/models--org--name/snapshots/<sha>/...
_SNAPSHOT_SHA = re.compile(r"/snapshots/([0-9a-f]{40})(?:/|$)")


def _noop_progress(iterable: Iterable[Any]) -> Iterable[Any]:
    return iterable


def _progress_bar() -> Any:
    """tqdm when INFO logging is on, silence otherwise.

    Note: at the pinned Kimodo revision ``Kimodo._multiprompt`` accepts
    ``progress_bar`` but does not forward it to ``_generate``, so the denoising
    bar shows up regardless. Passing it is still correct and starts taking
    effect once upstream forwards it.
    """
    if not log.isEnabledFor(logging.INFO):
        return _noop_progress
    from tqdm.auto import tqdm

    return tqdm


class KimodoMotionGenerator(MotionGenerator):
    """Text-to-motion generation backed by an NVIDIA Kimodo diffusion model.

    The model loads lazily on the first :meth:`generate` call, or eagerly via
    :meth:`load`.  Reuse one instance across prompts::

        with KimodoMotionGenerator(KimodoConfig()) as generator:
            for prompt in prompts:
                motion = generator.generate(MotionGenerationRequest(prompt=prompt))

    Args:
        config: Model, device and sampling settings.
        skip_preflight: Skip environment checks at load time. Only useful when
            the caller has already run them.
    """

    def __init__(self, config: KimodoConfig | None = None, *, skip_preflight: bool = False) -> None:
        self.config = config or KimodoConfig()
        self._skip_preflight = skip_preflight
        self._model: Any | None = None
        self._skeleton: SkeletonDefinition | None = None
        self._resolved_model_name: str | None = None
        self._checkpoint_revision: str | None = None
        self._device: str | None = None

    # -- lifecycle ----------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def fps(self) -> float:
        """Frame rate of the loaded model. Loads the model if needed."""
        return float(self._require_model().fps)

    @property
    def skeleton(self) -> SkeletonDefinition:
        """Output skeleton of the loaded model. Loads the model if needed."""
        self._require_model()
        assert self._skeleton is not None
        return self._skeleton

    def load(self) -> None:
        """Load the Kimodo model and its text encoder. Idempotent."""
        if self._model is not None:
            return

        if not self._skip_preflight:
            require_generation_ready(allow_stub_text_encoder=self.config.allow_stub_text_encoder)

        applied = self.config.apply_environment()
        log.info("Kimodo environment: %s", applied)

        try:
            from kimodo import load_model
        except ImportError as exc:
            raise KimodoNotInstalledError(
                f"Kimodo is not importable ({exc}).", "./scripts/bootstrap_kimodo.sh"
            ) from exc

        device = self.config.resolve_device()
        text_encoder = None
        if self.config.allow_stub_text_encoder:
            log.warning(
                "Using the STUB text encoder. Generated motion will be structurally valid "
                "but semantically meaningless."
            )
            text_encoder = StubTextEncoder(device=device)

        log.info("Loading Kimodo model %s on %s ...", self.config.model_name, device)
        try:
            model, resolved_name = load_model(
                self.config.model_name,
                device=device,
                default_family="Kimodo",
                return_resolved_name=True,
                text_encoder=text_encoder,
                text_encoder_fp32=self.config.text_encoder_fp32,
            )
        except OSError as exc:
            # Hugging Face surfaces gated/missing repos and offline failures as OSError
            # subclasses; everything else is a real bug and must keep its traceback.
            raise CheckpointUnavailableError(
                f"Could not load Kimodo model {self.config.model_name!r}: {exc}",
                "Run `synthmotion-preflight` for a per-component diagnosis.",
            ) from exc

        self._model = model
        self._device = device
        self._resolved_model_name = resolved_name
        self._skeleton = skeleton_definition_from_kimodo(model.output_skeleton)
        self._checkpoint_revision = _resolve_checkpoint_revision(resolved_name)
        log.info(
            "Loaded %s (skeleton %s, %d joints, %.0f fps)",
            resolved_name,
            self._skeleton.name,
            self._skeleton.num_joints,
            model.fps,
        )

    def close(self) -> None:
        """Drop the model and free GPU memory. Safe to call repeatedly."""
        if self._model is None:
            return
        self._model = None
        self._skeleton = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:  # pragma: no cover - torch is present on any load path
            pass

    def _require_model(self) -> Any:
        self.load()
        assert self._model is not None
        return self._model

    # -- generation ---------------------------------------------------------

    def generate(self, request: MotionGenerationRequest) -> MotionSequence:
        """Generate one motion. With ``num_samples > 1`` returns the first sample."""
        return self.generate_many(request)[0]

    def generate_many(self, request: MotionGenerationRequest) -> list[MotionSequence]:
        """Generate ``request.num_samples`` motions in a single batched call."""
        model = self._require_model()
        fps = float(model.fps)
        segments = request.resolved_segments
        segment_frames = [segment.num_frames(fps) for segment in segments]
        num_frames = sum(segment_frames)

        if request.seed is not None:
            from kimodo.tools import seed_everything

            seed_everything(request.seed)

        cfg_kwargs: dict[str, Any] = {"cfg_type": self.config.cfg_type}
        weights = self.config.cfg_weights
        if weights is not None:
            cfg_kwargs["cfg_weight"] = list(weights) if len(weights) > 1 else weights[0]

        log.info(
            "Generating %d sample(s), %d segment(s), %d frames @ %.0f fps, %d steps: %r",
            request.num_samples,
            len(segments),
            num_frames,
            fps,
            self.config.diffusion_steps,
            request.prompt,
        )
        output = model(
            [segment.prompt for segment in segments],
            segment_frames,
            num_denoising_steps=self.config.diffusion_steps,
            num_samples=request.num_samples,
            multi_prompt=True,
            constraint_lst=[],
            post_processing=self.config.post_processing,
            return_numpy=True,
            progress_bar=_progress_bar(),
            **cfg_kwargs,
        )

        arrays = _as_batched_numpy(output)
        metadata = self._build_metadata(request, fps, num_frames)
        return [
            _sequence_from_arrays(arrays, index, self.skeleton, metadata)
            for index in range(request.num_samples)
        ]

    def _build_metadata(
        self, request: MotionGenerationRequest, fps: float, num_frames: int
    ) -> GenerationMetadata:
        extra: dict[str, Any] = {
            "requested_duration_seconds": request.total_duration_seconds,
            "num_samples": request.num_samples,
            "segments": [
                {
                    "prompt": segment.prompt,
                    "duration_seconds": segment.duration_seconds,
                    "start_frame": start,
                    "end_frame": end,
                }
                for segment, (start, end) in zip(
                    request.resolved_segments, request.segment_frame_bounds(fps), strict=True
                )
            ],
        }
        if request.semantics:
            extra["semantics"] = dict(request.semantics)
        if self.config.allow_stub_text_encoder:
            extra["stub_text_encoder"] = True
            extra["semantically_meaningless"] = True

        return GenerationMetadata(
            prompt=request.prompt,
            generator=GENERATOR_NAME,
            model_name=self._resolved_model_name or self.config.model_name,
            fps=fps,
            num_frames=num_frames,
            skeleton_name=self.skeleton.name,
            seed=request.seed,
            model_repo_id=_repo_id_for(self._resolved_model_name),
            model_revision=self._checkpoint_revision,
            kimodo_git_rev=KIMODO_GIT_REV,
            diffusion_steps=self.config.diffusion_steps,
            cfg_type=self.config.cfg_type,
            cfg_weights=self.config.cfg_weights,
            post_processing=self.config.post_processing,
            text_encoder="stub" if self.config.allow_stub_text_encoder else self.config.text_encoder_mode,
            text_encoder_device=self.config.text_encoder_device,
            extra=extra,
        )


# ---------------------------------------------------------------------------
# Output conversion
# ---------------------------------------------------------------------------


def _as_batched_numpy(output: dict[str, Any]) -> dict[str, np.ndarray]:
    """Normalise Kimodo's output dict to ``[S, ...]`` NumPy arrays.

    Kimodo squeezes the sample axis away when a single unbatched sample is
    requested, so re-add it rather than letting the ambiguity leak downstream.
    """
    missing = [key for key in _REQUIRED_OUTPUT_KEYS if key not in output]
    if missing:
        raise CheckpointUnavailableError(
            f"Kimodo output is missing expected key(s) {missing}. "
            f"Got: {sorted(output)}. This usually means the pinned Kimodo revision "
            "changed its output format.",
            "Check kimodo.pin against the upstream CHANGELOG, then re-run the integration test.",
        )

    # posed_joints is [T, J, 3] unbatched, [S, T, J, 3] batched.
    batched = np.asarray(output["posed_joints"]).ndim == 4
    arrays: dict[str, np.ndarray] = {}
    for key in _OUTPUT_KEYS:
        if key not in output or output[key] is None:
            continue
        array = np.asarray(output[key])
        arrays[key] = array if batched else array[None, ...]
    return arrays


def _sequence_from_arrays(
    arrays: dict[str, np.ndarray],
    index: int,
    skeleton: SkeletonDefinition,
    metadata: GenerationMetadata,
) -> MotionSequence:
    """Slice sample ``index`` out of batched arrays into a MotionSequence."""

    def get(key: str) -> np.ndarray | None:
        array = arrays.get(key)
        return None if array is None else array[index]

    joints = get("posed_joints")
    assert joints is not None
    if joints.shape[0] != metadata.num_frames:
        # Kimodo pads or trims multi-prompt segments; trust the array, record the truth.
        metadata = replace(metadata, num_frames=int(joints.shape[0]))

    return MotionSequence(
        joints_3d=joints,
        local_rotations=get("local_rot_mats"),  # type: ignore[arg-type]
        global_rotations=get("global_rot_mats"),  # type: ignore[arg-type]
        root_positions=get("root_positions"),  # type: ignore[arg-type]
        foot_contacts=get("foot_contacts"),
        smooth_root_positions=get("smooth_root_pos"),
        root_heading=get("global_root_heading"),
        skeleton=skeleton,
        metadata=metadata,
        up_axis="y",
    )


def _repo_id_for(resolved_name: str | None) -> str | None:
    """Hugging Face repo id for a resolved Kimodo short key."""
    if resolved_name is None:
        return None
    try:
        from kimodo.model.registry import MODEL_NAMES
    except ImportError:  # pragma: no cover - only reachable without Kimodo
        return None
    return MODEL_NAMES.get(resolved_name)


def _resolve_checkpoint_revision(resolved_name: str | None) -> str | None:
    """Commit sha of the checkpoint snapshot actually on disk.

    Kimodo downloads from ``main`` without pinning a revision, so the honest
    thing to record is what we ended up with, not what ``kimodo.pin`` hoped for.
    """
    repo_id = _repo_id_for(resolved_name)
    if repo_id is None:
        return None
    try:
        from huggingface_hub import snapshot_download

        path = snapshot_download(repo_id=repo_id, local_files_only=True)
    except Exception:  # noqa: BLE001 - provenance is best-effort, never fatal
        return None
    match = _SNAPSHOT_SHA.search(os.path.realpath(path) + "/") or _SNAPSHOT_SHA.search(path + "/")
    return match.group(1) if match else None
