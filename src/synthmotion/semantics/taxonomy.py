"""The action taxonomy: vocabulary, prompt rendering, and what to check.

An :class:`ActionDefinition` is the single place an action is defined. It owns
the attribute axes that can vary it, the template that turns it into English,
and the measurable expectations a correct performance must satisfy.

That last part is the load-bearing idea. Keeping "how we ask for a jump" next to
"how we know we got one" is what makes a failure like *"jump squat produced a
squat with no jump"* a detectable defect rather than something a human has to
notice. Adding an action is data, not code.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from string import Formatter
from typing import Any

from ..errors import ConfigurationError
from .spec import MotionPhase

_WHITESPACE = re.compile(r"\s+")


class Severity(str, Enum):
    """How much a violated expectation matters.

    ERROR means the clip does not show the requested action and is unusable as a
    labelled example. WARNING means it is questionable and worth a human's eyes.
    INFO records a measurement without judging it.
    """

    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


@dataclass(frozen=True)
class Expectation:
    """A bound on one measured signal, within the phase's own frame window.

    Attributes:
        signal: Name of a signal produced by
            :func:`~synthmotion.validation.signals.compute_signals`.
        minimum: Inclusive lower bound, or ``None`` for unbounded.
        maximum: Inclusive upper bound, or ``None`` for unbounded.
        severity: How to report a violation.
        describes: Short human phrase naming what is being checked, e.g.
            ``"squat depth"``. Used verbatim in findings and in the review UI.
        terminal_only: Check this only when the phase is the last in its clip.
            Some expectations are about how a phase *ends* rather than what it
            contains, and those are wrong mid-clip: "squat, then jump" should
            not require the squat to return to standing before the jump, or the
            validator fails a clip for doing exactly what was asked.
    """

    signal: str
    minimum: float | None = None
    maximum: float | None = None
    severity: Severity = Severity.ERROR
    describes: str = ""
    terminal_only: bool = False

    def __post_init__(self) -> None:
        if self.minimum is None and self.maximum is None:
            raise ConfigurationError(f"Expectation on {self.signal!r} sets neither minimum nor maximum.")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ConfigurationError(
                f"Expectation on {self.signal!r}: minimum {self.minimum} exceeds maximum {self.maximum}."
            )

    def bounds_text(self) -> str:
        if self.minimum is not None and self.maximum is not None:
            return f"{self.minimum:g}..{self.maximum:g}"
        if self.minimum is not None:
            return f">= {self.minimum:g}"
        return f"<= {self.maximum:g}"


@dataclass(frozen=True)
class AttributeAxis:
    """One dimension along which an action varies.

    Attributes:
        name: Axis name, e.g. ``"depth"``.
        phrases: Value key to the text fragment it contributes to the prompt.
            Fragments carry their own spacing so templates stay readable; a
            value may map to ``""`` to contribute nothing.
        default: Value used when a phase does not specify this axis.
        semantic: Whether the axis is a real semantic label worth training on,
            as opposed to phrasing variety. Non-semantic axes are still recorded.
    """

    name: str
    phrases: Mapping[str, str]
    default: str
    semantic: bool = True

    def __post_init__(self) -> None:
        if not self.phrases:
            raise ConfigurationError(f"Axis {self.name!r} has no values.")
        if self.default not in self.phrases:
            raise ConfigurationError(
                f"Axis {self.name!r}: default {self.default!r} is not one of {sorted(self.phrases)}."
            )

    @property
    def values(self) -> tuple[str, ...]:
        return tuple(self.phrases)


@dataclass(frozen=True)
class ActionDefinition:
    """One action: how to ask for it, how to vary it, how to check it.

    Attributes:
        key: Stable identifier, e.g. ``"squat"``.
        family: Grouping for corpus selection, e.g. ``"lower_body"``.
        summary: One line describing the action, shown in the review UI.
        template: Prompt template. ``{axis}`` placeholders are filled with the
            phrase for that axis's value; whitespace is normalised afterwards.
        axes: Attribute axes this action accepts.
        expectations: Checks that apply to every performance of this action.
        conditional: ``(axis, value)`` to extra expectations that apply only when
            that attribute is selected. This is how ``depth=deep`` tightens the
            squat-depth bound.
        alt_templates: Alternative phrasings of the *same* request, for the
            prompt search to try against ``template``. They take the same
            placeholders and are validated identically, so they cannot quietly
            ask for something easier. Use them for rewrites the generic rules in
            :mod:`.paraphrase` cannot reach -- a different verb, a restructured
            clause -- and promote a winner to ``template`` once it has held up
            over enough seeds.
        typical_seconds: Sensible default phase length for this action.
    """

    key: str
    family: str
    summary: str
    template: str
    axes: tuple[AttributeAxis, ...] = ()
    expectations: tuple[Expectation, ...] = ()
    conditional: Mapping[tuple[str, str], tuple[Expectation, ...]] = field(default_factory=dict)
    alt_templates: tuple[str, ...] = ()
    typical_seconds: float = 3.0

    def __post_init__(self) -> None:
        names = [axis.name for axis in self.axes]
        if len(set(names)) != len(names):
            raise ConfigurationError(f"Action {self.key!r} has duplicate axis names.")

        # Every {placeholder} must name a declared axis, and every axis must be
        # used. Checked at construction so a catalog typo fails at import rather
        # than partway through a batch run.
        for label, template in (
            ("template", self.template),
            *((f"alt_templates[{i}]", t) for i, t in enumerate(self.alt_templates)),
        ):
            placeholders = {f for _, f, _, _ in Formatter().parse(template) if f is not None}
            unknown = placeholders - set(names)
            if unknown:
                raise ConfigurationError(
                    f"Action {self.key!r}: {label} references {sorted(unknown)}, which "
                    f"{'is' if len(unknown) == 1 else 'are'} not an axis. Declared axes: {names}."
                )
            unused = set(names) - placeholders
            if unused:
                raise ConfigurationError(
                    f"Action {self.key!r}: axes {sorted(unused)} are declared but never used "
                    f"in {label}, so they would vary the label without varying the prompt."
                )
        for axis, value in self.conditional:
            if axis not in names:
                raise ConfigurationError(
                    f"Action {self.key!r}: conditional references unknown axis {axis!r}."
                )
            allowed = self.axis(axis).values
            if value not in allowed:
                raise ConfigurationError(
                    f"Action {self.key!r}: conditional references unknown value "
                    f"{value!r} on axis {axis!r} (allowed: {sorted(allowed)})."
                )

    def axis(self, name: str) -> AttributeAxis:
        for axis in self.axes:
            if axis.name == name:
                return axis
        raise KeyError(f"Action {self.key!r} has no axis {name!r}.")

    @property
    def axis_names(self) -> tuple[str, ...]:
        return tuple(axis.name for axis in self.axes)

    def resolve_attributes(self, attributes: Mapping[str, str]) -> dict[str, str]:
        """Fill in defaults and reject unknown axes or values."""
        for name in attributes:
            if name not in self.axis_names:
                raise ConfigurationError(
                    f"Action {self.key!r} has no attribute {name!r}. Known: {sorted(self.axis_names)}."
                )
        resolved: dict[str, str] = {}
        for axis in self.axes:
            value = attributes.get(axis.name, axis.default)
            if value not in axis.phrases:
                raise ConfigurationError(
                    f"Action {self.key!r}, attribute {axis.name!r}: {value!r} is not one "
                    f"of {sorted(axis.phrases)}."
                )
            resolved[axis.name] = value
        return resolved

    def render(self, attributes: Mapping[str, str]) -> str:
        """Render the prompt sentence for these attributes."""
        return self._render_template(self.template, attributes)

    def render_alt(self, index: int, attributes: Mapping[str, str]) -> str:
        """Render ``alt_templates[index]`` for these attributes."""
        return self._render_template(self.alt_templates[index], attributes)

    def _render_template(self, template: str, attributes: Mapping[str, str]) -> str:
        resolved = self.resolve_attributes(attributes)
        phrases = {axis.name: axis.phrases[resolved[axis.name]] for axis in self.axes}
        try:
            text = template.format(**phrases)
        except KeyError as exc:
            raise ConfigurationError(
                f"Action {self.key!r}: template references {exc} which is not an axis."
            ) from None
        # Templates embed optional fragments, so collapse the gaps they leave.
        text = _WHITESPACE.sub(" ", text).strip()
        return text.replace(" ,", ",").replace(" .", ".")

    def expectations_for(self, attributes: Mapping[str, str]) -> tuple[Expectation, ...]:
        """Base expectations plus any the selected attributes add."""
        resolved = self.resolve_attributes(attributes)
        found = list(self.expectations)
        for (axis_name, value), extra in self.conditional.items():
            if resolved.get(axis_name) == value:
                found.extend(extra)
        return tuple(found)


class ActionCatalog:
    """Registry of action definitions, keyed by action name."""

    def __init__(self, actions: tuple[ActionDefinition, ...]) -> None:
        keys = [action.key for action in actions]
        duplicates = {k for k in keys if keys.count(k) > 1}
        if duplicates:
            raise ConfigurationError(f"Duplicate action keys in catalog: {sorted(duplicates)}.")
        self._actions = {action.key: action for action in actions}

    def __len__(self) -> int:
        return len(self._actions)

    def __contains__(self, key: object) -> bool:
        return key in self._actions

    def __iter__(self) -> Any:
        return iter(self._actions.values())

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(self._actions)

    @property
    def families(self) -> tuple[str, ...]:
        return tuple(sorted({action.family for action in self._actions.values()}))

    def get(self, key: str) -> ActionDefinition:
        try:
            return self._actions[key]
        except KeyError:
            raise KeyError(
                f"Unknown action {key!r}. Known actions: {', '.join(sorted(self._actions))}."
            ) from None

    def in_family(self, family: str) -> tuple[ActionDefinition, ...]:
        return tuple(a for a in self._actions.values() if a.family == family)

    def render_prompt(self, phase: MotionPhase) -> str:
        """Prompt text for one phase."""
        return self.get(phase.action).render(phase.attributes)

    def expectations_for(self, phase: MotionPhase) -> tuple[Expectation, ...]:
        """Expectations that must hold within this phase's frame window."""
        return self.get(phase.action).expectations_for(phase.attributes)

    def resolve_phase(self, phase: MotionPhase) -> MotionPhase:
        """Return the phase with every axis filled in explicitly.

        Stored labels should be complete: ``{"depth": "deep"}`` becomes
        ``{"depth": "deep", "speed": "normal", "arms": "natural"}`` so a consumer
        never has to know the defaults to interpret them.
        """
        action = self.get(phase.action)
        return MotionPhase(
            action=phase.action,
            attributes=action.resolve_attributes(phase.attributes),
            duration_seconds=phase.duration_seconds,
            note=phase.note,
        )
