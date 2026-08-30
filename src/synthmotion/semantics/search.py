"""Searching for the phrasing that makes the model do what the spec says.

The premise, measured rather than assumed: Kimodo can perform the actions we ask
for, but whether it does depends heavily on surface phrasing, and the pass/fail
signal we need to detect that is already sitting in :mod:`synthmotion.validation`.
So the loop closes on itself --

    catalog template ─▶ paraphrase ─▶ generate x seeds ─▶ validate ─▶ rank
          ▲                                                            │
          └──────────────── best variant, written back ────────────────┘

Two properties make this trustworthy rather than a way to launder bad labels:

* **Variants are meaning-preserving** (see :mod:`.paraphrase`), so a variant
  cannot win by asking for something easier.
* **Every variant is scored with the same expectations**, taken from the action
  definition, so the bar does not move between candidates.

The output is a ranked report, not an automatic catalog edit. A variant that
wins on two seeds has not earned a permanent place in the catalog; the CLI
prints a diff-ready line and leaves the decision to a person.
"""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..motion.generator import MotionGenerator
from ..validation.report import Verdict
from ..validation.validator import MotionValidator
from .paraphrase import PromptVariant, paraphrase
from .spec import MotionPhase, SemanticMotionSpec
from .taxonomy import ActionCatalog

log = logging.getLogger(__name__)

#: A pass is worth a point, a suspect half. Suspects are usually an unmeasurable
#: signal rather than a wrong motion, so treating them as failures would bias the
#: search toward phrasings that happen to keep every signal computable.
SUSPECT_CREDIT = 0.5


@dataclass(frozen=True)
class VariantScore:
    """How one phrasing performed across seeds."""

    variant: PromptVariant
    trials: int
    passes: int
    suspects: int
    fails: int
    #: ``describes`` phrase of each failed expectation -> how many trials it failed in.
    failed: Mapping[str, int] = field(default_factory=dict)
    #: Mean of each signal across trials, for eyeballing *why* a variant won.
    signals: Mapping[str, float] = field(default_factory=dict)

    @property
    def score(self) -> float:
        if not self.trials:
            return 0.0
        return (self.passes + SUSPECT_CREDIT * self.suspects) / self.trials

    @property
    def pass_rate(self) -> float:
        return self.passes / self.trials if self.trials else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.variant.text,
            "label": self.variant.label,
            "rules": list(self.variant.rules),
            "origin": self.variant.origin,
            "trials": self.trials,
            "passes": self.passes,
            "suspects": self.suspects,
            "fails": self.fails,
            "score": round(self.score, 4),
            "pass_rate": round(self.pass_rate, 4),
            "failed": dict(self.failed),
            "signals": {k: round(v, 4) for k, v in self.signals.items()},
        }


@dataclass(frozen=True)
class ActionSearchResult:
    """The ranked outcome for one action."""

    action: str
    attributes: Mapping[str, str]
    scores: tuple[VariantScore, ...]

    @property
    def baseline(self) -> VariantScore | None:
        for score in self.scores:
            if score.variant.is_baseline:
                return score
        return None

    @property
    def best(self) -> VariantScore | None:
        return self.scores[0] if self.scores else None

    @property
    def improved(self) -> bool:
        """Whether the best variant genuinely beat the catalog's own phrasing."""
        best, base = self.best, self.baseline
        if best is None or base is None or best.variant.is_baseline:
            return False
        return best.score > base.score

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "attributes": dict(self.attributes),
            "improved": self.improved,
            "baseline_score": round(self.baseline.score, 4) if self.baseline else None,
            "best_score": round(self.best.score, 4) if self.best else None,
            "scores": [s.to_dict() for s in self.scores],
        }


def _rank(scores: Iterable[VariantScore]) -> tuple[VariantScore, ...]:
    """Best first. Ties go to the baseline, then to the fewest rewrites.

    Preferring the baseline on a tie matters: without it, noise alone would keep
    proposing catalog churn that buys nothing.
    """
    return tuple(
        sorted(
            scores,
            key=lambda s: (-s.score, -s.pass_rate, not s.variant.is_baseline, len(s.variant.rules)),
        )
    )


def search_action(
    generator: MotionGenerator,
    catalog: ActionCatalog,
    action: str,
    *,
    attributes: Mapping[str, str] | None = None,
    seeds: Sequence[int] = (0, 1, 2),
    duration_seconds: float | None = None,
    max_variants: int = 8,
    validator: MotionValidator | None = None,
) -> ActionSearchResult:
    """Try every phrasing of ``action`` and rank them by validator score.

    Args:
        generator: A loaded generator. Reused across every trial.
        catalog: Catalog holding the action definition.
        action: Action key, e.g. ``"jump_squat"``.
        attributes: Attribute values to hold fixed, e.g. ``{"depth": "deep"}``.
            Defaults to the action's own defaults.
        seeds: One trial per seed per variant. Three is the minimum that
            distinguishes "always works" from "got lucky"; use more before
            trusting a result enough to edit the catalog.
        duration_seconds: Clip length. Defaults to the action's typical length.
        max_variants: Cap on phrasings tried, baseline included.
        validator: Defaults to a validator over ``catalog``.

    Returns:
        Ranked results, best first.
    """
    definition = catalog.get(action)
    validator = validator or MotionValidator(catalog)
    attributes = dict(attributes or {})
    resolved = definition.resolve_attributes(attributes)
    seconds = duration_seconds or definition.typical_seconds

    phase = MotionPhase(action=action, attributes=resolved, duration_seconds=seconds)
    base_spec = SemanticMotionSpec(phases=(phase,))
    baseline_text = catalog.render_prompt(phase)

    alternatives = tuple(
        definition.render_alt(index, resolved) for index in range(len(definition.alt_templates))
    )
    variants = paraphrase(baseline_text, extra=alternatives, max_variants=max_variants)
    log.info(
        "prompt search: %s%s, %d variant(s) x %d seed(s)",
        action,
        f" {resolved}" if resolved else "",
        len(variants),
        len(seeds),
    )

    scores: list[VariantScore] = []
    for variant in variants:
        spec = SemanticMotionSpec(
            phases=(phase,),
            spec_id=base_spec.spec_id,
            prompt_override=None if variant.is_baseline else variant.text,
        )
        passes = suspects = fails = 0
        failed: Counter[str] = Counter()
        totals: defaultdict[str, float] = defaultdict(float)
        for seed in seeds:
            motion = generator.generate(spec.to_request(catalog, seed=seed))
            report = validator.validate(motion, spec)
            if report.verdict is Verdict.PASS:
                passes += 1
            elif report.verdict is Verdict.SUSPECT:
                suspects += 1
            else:
                fails += 1
            for finding in report.failures:
                failed[finding.describes or finding.signal] += 1
            for phase_report in report.phases:
                for name, value in phase_report.signals.items():
                    totals[name] += value
        score = VariantScore(
            variant=variant,
            trials=len(seeds),
            passes=passes,
            suspects=suspects,
            fails=fails,
            failed=dict(failed),
            signals={k: v / len(seeds) for k, v in totals.items()} if seeds else {},
        )
        scores.append(score)
        log.info(
            "  %-42s score %.2f  (%d pass / %d suspect / %d fail)",
            variant.label,
            score.score,
            passes,
            suspects,
            fails,
        )

    return ActionSearchResult(action=action, attributes=resolved, scores=_rank(scores))


def search_actions(
    generator: MotionGenerator,
    catalog: ActionCatalog,
    actions: Sequence[str],
    *,
    seeds: Sequence[int] = (0, 1, 2),
    max_variants: int = 8,
    validator: MotionValidator | None = None,
    out_path: str | Path | None = None,
) -> tuple[ActionSearchResult, ...]:
    """Run :func:`search_action` over several actions and optionally save a report."""
    validator = validator or MotionValidator(catalog)
    results = []
    for index, action in enumerate(actions, start=1):
        log.info("[%d/%d] %s", index, len(actions), action)
        results.append(
            search_action(
                generator,
                catalog,
                action,
                seeds=seeds,
                max_variants=max_variants,
                validator=validator,
            )
        )
    if out_path is not None:
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "seeds": list(seeds),
            "max_variants": max_variants,
            "improved": [r.action for r in results if r.improved],
            "results": [r.to_dict() for r in results],
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), "utf-8")
        log.info("wrote %s", path)
    return tuple(results)
