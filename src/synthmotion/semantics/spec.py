"""Structured motion intent: what we asked for, in a form we can check.

A prompt string alone is a dead end for dataset generation. It cannot be
validated ("did this clip contain a jump?"), cannot be systematically varied
("the same squat at three depths"), and cannot become a training label. So the
prompt is *derived*, not authored: a :class:`SemanticMotionSpec` holds the
structured intent, renders itself to text for the model, and is retained
verbatim as the clip's semantic annotation.

The same spec drives three consumers, which is the point:

    SemanticMotionSpec ──▶ prompt text        (what Kimodo receives)
                       ──▶ expectations       (what MotionValidator checks)
                       ──▶ semantic labels    (what the dataset stores)

Keeping one source of truth for all three is what stops the prompt, the check
and the label from drifting apart.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..errors import ConfigurationError
from ..motion.types import MAX_DURATION_SECONDS, MotionGenerationRequest, PromptSegment

#: Default seconds per phase when a phase does not state its own duration.
DEFAULT_PHASE_SECONDS = 3.0


@dataclass(frozen=True)
class MotionPhase:
    """One action within a clip, with its modifying attributes.

    Attributes:
        action: Key into the action catalog, e.g. ``"squat"``.
        attributes: Attribute name to value, e.g. ``{"depth": "deep"}``. Values
            must be drawn from the vocabulary the action declares.
        duration_seconds: How long this phase should last.
        note: Free-form annotation, carried into the labels but never sent to
            the model. Use it to record why a phase exists.
    """

    action: str
    attributes: Mapping[str, str] = field(default_factory=dict)
    duration_seconds: float = DEFAULT_PHASE_SECONDS
    note: str | None = None

    def __post_init__(self) -> None:
        if not self.action or not self.action.strip():
            raise ConfigurationError("MotionPhase.action must be a non-empty string.")
        if self.duration_seconds <= 0:
            raise ConfigurationError(
                f"MotionPhase {self.action!r}: duration_seconds must be positive; "
                f"got {self.duration_seconds!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "attributes": dict(self.attributes),
            "duration_seconds": self.duration_seconds,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MotionPhase:
        return cls(
            action=str(data["action"]),
            attributes={str(k): str(v) for k, v in (data.get("attributes") or {}).items()},
            duration_seconds=float(data.get("duration_seconds", DEFAULT_PHASE_SECONDS)),
            note=data.get("note"),
        )


@dataclass(frozen=True)
class SemanticMotionSpec:
    """A complete, checkable description of one motion clip.

    A single-action clip has one phase; ``"squat then jump then stand still"``
    has three. Phases are generated as separate Kimodo segments rather than one
    run-on sentence, because that is the only way to know which frames were
    meant to contain which action.

    Attributes:
        phases: Ordered phases. At least one.
        spec_id: Stable identifier, used for filenames and review records.
        tags: Free-form corpus tags (``"locomotion"``, ``"pilot"``, ...).
        prompt_override: Use this exact text instead of the rendered prompt.
            For hand-written prompts that the catalog cannot express; the
            expectations still apply.
    """

    phases: tuple[MotionPhase, ...]
    spec_id: str = ""
    tags: tuple[str, ...] = ()
    prompt_override: str | None = None

    def __post_init__(self) -> None:
        if not self.phases:
            raise ConfigurationError("SemanticMotionSpec must have at least one phase.")
        if self.total_duration_seconds > MAX_DURATION_SECONDS:
            raise ConfigurationError(
                f"Spec {self.spec_id or '<unnamed>'} totals "
                f"{self.total_duration_seconds:.1f} s, over the {MAX_DURATION_SECONDS} s "
                "model limit. Shorten a phase or split the spec."
            )
        if not self.spec_id:
            object.__setattr__(self, "spec_id", self._derive_id())

    def _derive_id(self) -> str:
        parts = []
        for phase in self.phases:
            attrs = "-".join(str(phase.attributes[k]) for k in sorted(phase.attributes))
            parts.append(f"{phase.action}-{attrs}" if attrs else phase.action)
        return "__".join(parts)

    # -- derived views ------------------------------------------------------

    @property
    def is_composite(self) -> bool:
        return len(self.phases) > 1

    @property
    def actions(self) -> tuple[str, ...]:
        return tuple(phase.action for phase in self.phases)

    @property
    def total_duration_seconds(self) -> float:
        return float(sum(phase.duration_seconds for phase in self.phases))

    # -- the three consumers ------------------------------------------------

    def segments(self, catalog: Any) -> tuple[PromptSegment, ...]:
        """Render each phase to a timed prompt segment.

        Args:
            catalog: An :class:`~synthmotion.semantics.taxonomy.ActionCatalog`.
        """
        return tuple(
            PromptSegment(
                prompt=catalog.render_prompt(phase),
                duration_seconds=phase.duration_seconds,
            )
            for phase in self.phases
        )

    def prompt(self, catalog: Any) -> str:
        """The whole clip as one human-readable sentence, for logs and review."""
        if self.prompt_override:
            return self.prompt_override
        rendered = [catalog.render_prompt(phase) for phase in self.phases]
        if len(rendered) == 1:
            return rendered[0]
        # Join into one readable summary. Each phase renders as a full sentence
        # ("A person walks forward."), so drop the repeated subject after the
        # first. This text is for humans and labels only -- the model receives
        # the phases as separate segments.
        parts = [rendered[0].rstrip(".")]
        for text in rendered[1:]:
            clause = text.rstrip(".")
            for subject in ("A person ", "a person "):
                if clause.startswith(subject):
                    clause = clause[len(subject) :]
                    break
            parts.append(clause)
        return f"{parts[0]}, then {', then '.join(parts[1:])}."

    def to_request(
        self, catalog: Any, *, seed: int | None = None, num_samples: int = 1
    ) -> MotionGenerationRequest:
        """Build the generation request for this spec.

        A ``prompt_override`` is sent as a single segment, since we cannot know
        where its phase boundaries fall.
        """
        segments: tuple[PromptSegment, ...]
        if self.prompt_override:
            segments = (
                PromptSegment(prompt=self.prompt_override, duration_seconds=self.total_duration_seconds),
            )
        else:
            segments = self.segments(catalog)
        return MotionGenerationRequest(
            prompt=self.prompt(catalog),
            seed=seed,
            num_samples=num_samples,
            segments=segments,
            semantics=self.to_dict(),
        )

    # -- serialization ------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec_id": self.spec_id,
            "phases": [phase.to_dict() for phase in self.phases],
            "tags": list(self.tags),
            "prompt_override": self.prompt_override,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SemanticMotionSpec:
        phases: Sequence[Mapping[str, Any]] = data["phases"]
        return cls(
            phases=tuple(MotionPhase.from_dict(p) for p in phases),
            spec_id=str(data.get("spec_id", "")),
            tags=tuple(str(t) for t in data.get("tags", ())),
            prompt_override=data.get("prompt_override"),
        )
