"""synthmotion -- synthetic human motion and perception dataset generation.

Motion generation is decoupled from rendering by design: generators emit a
canonical :class:`~synthmotion.motion.types.MotionSequence`, and every
downstream stage (validation, retargeting, rendering, dataset packaging)
consumes only that. See ARCHITECTURE.md.
"""

from .config import KimodoConfig
from .errors import (
    CheckpointUnavailableError,
    ConfigurationError,
    KimodoNotInstalledError,
    PreflightError,
    SynthMotionError,
    TextEncoderAccessError,
    ValidationError,
    VisualizationUnavailableError,
)
from .motion import (
    GenerationMetadata,
    MotionGenerationRequest,
    MotionGenerator,
    MotionSequence,
    SkeletonDefinition,
)

__version__ = "0.1.0"

__all__ = [
    "CheckpointUnavailableError",
    "ConfigurationError",
    "GenerationMetadata",
    "KimodoConfig",
    "KimodoNotInstalledError",
    "MotionGenerationRequest",
    "MotionGenerator",
    "MotionSequence",
    "PreflightError",
    "SkeletonDefinition",
    "SynthMotionError",
    "TextEncoderAccessError",
    "ValidationError",
    "VisualizationUnavailableError",
    "__version__",
]


def __getattr__(name: str) -> object:
    # KimodoMotionGenerator pulls in torch and kimodo; keep `import synthmotion`
    # cheap for the unit tests and for tooling.
    if name == "KimodoMotionGenerator":
        from .generators.kimodo import KimodoMotionGenerator

        return KimodoMotionGenerator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
