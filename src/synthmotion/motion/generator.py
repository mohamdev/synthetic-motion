"""The motion-generation interface the rest of the pipeline programs against.

Downstream stages must depend on this ABC, never on a concrete backend.  That
is what keeps motion generation decoupled from rendering, and what lets us swap
or add generators (a different Kimodo checkpoint, a retargeted variant, a
recorded-mocap replayer) without touching the consumers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import TracebackType

from .types import MotionGenerationRequest, MotionSequence


class MotionGenerator(ABC):
    """Produces :class:`MotionSequence` objects from text requests.

    Implementations are expected to load heavy resources lazily on first use and
    keep them alive across calls, so a loop over prompts costs one model load.
    Use as a context manager, or call :meth:`close`, to release GPU memory.
    """

    @property
    @abstractmethod
    def fps(self) -> float:
        """Frame rate of the motions this generator emits."""

    @abstractmethod
    def generate(self, request: MotionGenerationRequest) -> MotionSequence:
        """Generate one motion. For ``num_samples > 1`` this returns the first sample."""

    def generate_many(self, request: MotionGenerationRequest) -> list[MotionSequence]:
        """Generate ``request.num_samples`` motions.

        The default implementation calls :meth:`generate` repeatedly; backends
        that can batch should override it.
        """
        return [self.generate(request) for _ in range(request.num_samples)]

    def close(self) -> None:  # noqa: B027 - a no-op default is correct: not every
        # backend holds resources, and forcing every one to implement an empty
        # method buys nothing.
        """Release model resources. Safe to call more than once."""

    def __enter__(self) -> MotionGenerator:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
