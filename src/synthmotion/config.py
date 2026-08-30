"""Configuration for the Kimodo motion generator.

Kept deliberately flat: one frozen dataclass plus the small amount of glue
needed to push settings into the environment variables that upstream Kimodo
reads.  There is no config framework and no YAML layer -- add one only when
there is a second backend that needs it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .errors import ConfigurationError
from .pins import KIMODO_CHECKPOINT_REPO

CFGType = Literal["separated", "regular", "nocfg"]
TextEncoderMode = Literal["local", "api"]

#: Model name passed to Kimodo's resolver. Derived from the pinned checkpoint
#: repo so there is one place to change the checkpoint.
DEFAULT_MODEL_NAME = KIMODO_CHECKPOINT_REPO.split("/", 1)[1]

#: Kimodo's own CLI default, and not negotiable for dataset work.  Measured on
#: "A person walks forward at a steady pace." at 4 s, seeds 0 and 1: at 30 steps
#: half the samples collapsed into a 2.6 m/s glide with zero steps, 2.0 m/s foot
#: skate and the feet 10 cm off the floor; at 100 steps every sample was a clean
#: 7-8 step walk with 0.03 m/s skate.  Under-stepping DDIM does not degrade a
#: motion gracefully -- it silently produces confident nonsense that still looks
#: like a skeleton, which is precisely what the validator then has to catch.
#: The cost is ~3x wall clock (roughly 4 s -> 12 s per 4 s clip on an RTX 4070),
#: which is irrelevant next to the cost of reviewing a bad clip.
DEFAULT_DIFFUSION_STEPS = 100

#: The LLM2Vec text encoder is an 8B model: ~17 GB VRAM on GPU versus <3 GB for
#: the whole pipeline when it runs on CPU. Default to CPU so a 12 GB card works
#: out of the box; override to "cuda" on the A6000.
DEFAULT_TEXT_ENCODER_DEVICE = "cpu"


@dataclass(frozen=True)
class KimodoConfig:
    """Settings for :class:`~synthmotion.generators.kimodo.KimodoMotionGenerator`.

    Attributes:
        model_name: Kimodo model identifier, e.g. ``"Kimodo-SOMA-RP-v1.1"``.
            Anything Kimodo's resolver accepts works, but pin an explicit
            version so runs stay reproducible when upstream adds a newer one.
        device: Device for the diffusion model. ``None`` picks cuda when
            available, else cpu.
        text_encoder_device: Device for the LLM2Vec text encoder, kept separate
            from ``device`` because it dominates VRAM usage.
        text_encoder_mode: ``"local"`` loads the encoder in-process;
            ``"api"`` talks to a ``kimodo_textencoder`` service at
            ``text_encoder_url``, letting several workers share one encoder.
        text_encoder_url: Service URL, used only when mode is ``"api"``.
        text_encoder_fp32: Load the encoder in fp32 instead of bfloat16. Slower
            and larger, but avoids bf16 emulation on CPUs without native support.
        diffusion_steps: DDIM denoising steps.
        cfg_type: Classifier-free guidance strategy.
        text_cfg_weight: Guidance weight on the text condition.
        constraint_cfg_weight: Guidance weight on kinematic constraints. Unused
            until constraints are wired up, but part of the CFG pair Kimodo takes.
        post_processing: Apply Kimodo's foot-skate and constraint cleanup.
        cache_dir: Overrides ``HF_HOME`` for checkpoint downloads.
        allow_stub_text_encoder: Diagnostic escape hatch. Replaces the text
            encoder with deterministic noise so the rest of the pipeline can be
            exercised without access to the gated Llama base model. Motions
            generated this way are structurally valid but semantically
            meaningless, and are tagged as such in their metadata.
    """

    model_name: str = DEFAULT_MODEL_NAME
    device: str | None = None
    text_encoder_device: str = DEFAULT_TEXT_ENCODER_DEVICE
    text_encoder_mode: TextEncoderMode = "local"
    text_encoder_url: str | None = None
    text_encoder_fp32: bool = False
    diffusion_steps: int = DEFAULT_DIFFUSION_STEPS
    cfg_type: CFGType = "separated"
    text_cfg_weight: float = 2.0
    constraint_cfg_weight: float = 2.0
    post_processing: bool = True
    cache_dir: Path | None = None
    allow_stub_text_encoder: bool = False

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise ConfigurationError("model_name must not be empty.")
        if self.diffusion_steps < 1:
            raise ConfigurationError(f"diffusion_steps must be >= 1; got {self.diffusion_steps}.")
        if self.cfg_type not in ("separated", "regular", "nocfg"):
            raise ConfigurationError(f"cfg_type must be separated/regular/nocfg; got {self.cfg_type!r}.")
        if self.text_encoder_mode not in ("local", "api"):
            raise ConfigurationError(f"text_encoder_mode must be local/api; got {self.text_encoder_mode!r}.")
        if self.text_encoder_mode == "api" and not self.text_encoder_url:
            raise ConfigurationError(
                "text_encoder_mode='api' requires text_encoder_url, e.g. http://127.0.0.1:9550/"
            )

    @property
    def cfg_weights(self) -> tuple[float, ...] | None:
        """CFG weights in the shape Kimodo expects for :attr:`cfg_type`."""
        if self.cfg_type == "nocfg":
            return None
        if self.cfg_type == "regular":
            return (self.text_cfg_weight,)
        return (self.text_cfg_weight, self.constraint_cfg_weight)

    def resolve_device(self) -> str:
        """Concrete device string for the diffusion model."""
        if self.device is not None:
            return self.device
        import torch  # local import: torch is only needed on the generation path

        return "cuda:0" if torch.cuda.is_available() else "cpu"

    def apply_environment(self) -> dict[str, str]:
        """Set the process environment variables upstream Kimodo reads.

        Kimodo configures its text encoder from ``os.environ`` at model-build
        time, so this must run before ``kimodo.load_model``.

        Returns:
            The variables that were set, for logging and provenance.
        """
        applied = {
            "TEXT_ENCODER_DEVICE": self.text_encoder_device,
            "TEXT_ENCODER_MODE": self.text_encoder_mode,
        }
        if self.text_encoder_url:
            applied["TEXT_ENCODER_URL"] = self.text_encoder_url
        if self.cache_dir is not None:
            applied["HF_HOME"] = str(self.cache_dir)
        os.environ.update(applied)
        return applied
