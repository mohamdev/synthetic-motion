"""Meaning-preserving rewrites of a rendered prompt.

Kimodo's compliance with a prompt is strongly sensitive to surface form. Two
sentences asking for the same thing can differ from never to always:

    "A person drops into a deep squat and immediately jumps up."
        -> flight time 0.00 s in 4/4 samples (seeds 0,1 x 30,100 steps)
    "a person squats down then jumps up into the air."
        -> flight time 0.43-0.50 s in 4/4 samples

That is not a model capability limit -- "a person jumps." jumps reliably. It is a
phrasing problem, and phrasing problems can be searched.

**Every rewrite here must preserve meaning.** The search that consumes them
scores variants with the *same* expectations as the original, so a variant can
only win by making the model perform what was already asked. Dropping "deep"
from a deep squat would raise the pass rate and corrupt the label, which is why
no rule removes a modifier. Rules only rewrite the subject, make sequencing
explicit, or append an outcome that the verb already entails.

The rules are deliberately regex-level and boring. Verb inflection is not
attempted; anything the generic rules cannot reach belongs in an action's
``alt_templates``, where a human states the alternative outright.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

__all__ = ["PromptVariant", "paraphrase", "SUBJECT_RULES", "SEQUENCER_RULES", "TELIC_CUES"]


@dataclass(frozen=True)
class PromptVariant:
    """One candidate phrasing and the rules that produced it.

    Attributes:
        text: The prompt to send to the model.
        rules: Names of the rules applied, in order. Empty for the baseline.
        origin: ``"baseline"``, ``"rules"`` or ``"catalog"`` (an
            ``alt_templates`` entry written by hand).
    """

    text: str
    rules: tuple[str, ...] = ()
    origin: str = "rules"

    @property
    def is_baseline(self) -> bool:
        return not self.rules and self.origin == "baseline"

    @property
    def label(self) -> str:
        """Short name for tables and report files."""
        if self.is_baseline:
            return "baseline"
        if self.origin == "catalog":
            return "catalog-alt"
        return "+".join(self.rules)


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

_Rule = tuple[str, Callable[[str], str | None]]


def _sub(pattern: str, replacement: str) -> Callable[[str], str | None]:
    """A rule that applies only when the pattern is present."""
    compiled = re.compile(pattern)

    def apply(text: str) -> str | None:
        new, count = compiled.subn(replacement, text)
        return new if count else None

    return apply


#: Who the sentence is about. HumanML3D-style captions -- the distribution these
#: text encoders were aligned on -- use several subjects interchangeably, and the
#: model is not equally responsive to all of them.
SUBJECT_RULES: tuple[_Rule, ...] = (
    ("subject_lower", _sub(r"^A person\b", "a person")),
    ("subject_someone", _sub(r"^A person\b", "Someone")),
    ("subject_the_person", _sub(r"^A person\b", "The person")),
)

#: Make ordering explicit. "and immediately" reads as simultaneity to the model
#: often enough that the second verb is dropped entirely; "then" does not.
SEQUENCER_RULES: tuple[_Rule, ...] = (
    ("seq_then", _sub(r"\s+and immediately\s+", ", then ")),
    ("seq_and_then", _sub(r"\s+and immediately\s+", " and then ")),
    (
        "seq_plain_then",
        _sub(
            r"\s+and\s+(?=(?:then\s+)?(?:jumps|stands|turns|steps|sits|kneels|lands|reaches|walks|runs)\b)",
            ", then ",
        ),
    ),
)

#: Outcome cues, keyed by a verb that must already be present. Each cue states
#: something the verb entails, so appending it cannot change the label. Keep it
#: that way: a cue that adds meaning turns the search into label corruption.
TELIC_CUES: tuple[tuple[str, str, str], ...] = (
    ("cue_into_the_air", r"\bjumps?\b(?![^.]*\b(?:into the air|off the ground)\b)", " into the air"),
    ("cue_off_the_ground", r"\bjumps?\b(?![^.]*\b(?:into the air|off the ground)\b)", " off the ground"),
    ("cue_new_direction", r"\bturns?\b(?![^.]*\bdirection\b)", " to face a new direction"),
    ("cue_onto_both_feet", r"\bstands? (?:back )?up\b(?![^.]*\bfeet\b)", " onto both feet"),
)


def _telic_rule(name: str, trigger: str, cue: str) -> _Rule:
    """Append ``cue`` before the final period when ``trigger`` matches."""
    compiled = re.compile(trigger)

    def apply(text: str) -> str | None:
        if not compiled.search(text):
            return None
        stem = text[:-1] if text.endswith(".") else text
        return f"{stem}{cue}."

    return (name, apply)


TELIC_RULES: tuple[_Rule, ...] = tuple(_telic_rule(*entry) for entry in TELIC_CUES)


#: Rules are grouped into independent slots. At most one rule fires per slot, so
#: the number of variants stays a small product rather than a power set.
_SLOTS: tuple[tuple[_Rule, ...], ...] = (SUBJECT_RULES, SEQUENCER_RULES, TELIC_RULES)


def paraphrase(
    text: str,
    *,
    extra: Iterable[str] = (),
    max_variants: int = 16,
) -> tuple[PromptVariant, ...]:
    """Candidate phrasings of ``text``, baseline first.

    Args:
        text: The rendered prompt to vary.
        extra: Hand-written alternatives (an action's ``alt_templates``, already
            rendered). These are kept verbatim and marked ``origin="catalog"``.
        max_variants: Cap on the returned list, baseline and ``extra`` included.
            Generated variants are truncated first, never the hand-written ones.

    Returns:
        Deduplicated variants. The baseline is always index 0 so a search can
        report whether anything actually beat it.
    """
    baseline = PromptVariant(text=text, rules=(), origin="baseline")
    seen = {text}
    generated: list[PromptVariant] = []

    # One rule per slot, plus the empty choice, gives combinations like
    # subject_someone + seq_then + cue_into_the_air without a power set.
    def expand(prefix_text: str, prefix_rules: tuple[str, ...], slot: int) -> None:
        if slot == len(_SLOTS):
            if prefix_rules and prefix_text not in seen:
                seen.add(prefix_text)
                generated.append(PromptVariant(text=prefix_text, rules=prefix_rules))
            return
        expand(prefix_text, prefix_rules, slot + 1)  # skip this slot
        for name, apply in _SLOTS[slot]:
            result = apply(prefix_text)
            if result is not None and result != prefix_text:
                expand(result, (*prefix_rules, name), slot + 1)

    expand(text, (), 0)

    hand_written: list[PromptVariant] = []
    for alternative in extra:
        alternative = alternative.strip()
        if alternative and alternative not in seen:
            seen.add(alternative)
            hand_written.append(PromptVariant(text=alternative, rules=(), origin="catalog"))

    budget = max(0, max_variants - 1 - len(hand_written))
    return (baseline, *hand_written, *generated[:budget])


@dataclass(frozen=True)
class ParaphraseReport:
    """What ``paraphrase`` produced for one prompt, for logging and tests."""

    prompt: str
    variants: tuple[PromptVariant, ...] = field(default_factory=tuple)

    def describe(self) -> Sequence[str]:
        return [f"{v.label:28s} {v.text}" for v in self.variants]
