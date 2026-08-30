"""MotionValidator: does this clip actually show what we asked for?

The validator answers two separate questions, and keeping them separate matters:

1. **Semantic** — did the requested action happen? Driven entirely by the
   expectations the catalog attaches to each action, evaluated over the frame
   window where that phase was requested. This is what catches a "jump squat"
   that contains no jump.
2. **Physical** — is the motion well-formed at all? Floor penetration, foot
   skate, jitter. These apply to every clip regardless of what was asked for.

A clip can be physically clean and semantically wrong, which is the failure mode
that matters most for a dataset: it looks fine, so it silently poisons the
labels.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from ..motion.types import MotionSequence
from ..semantics.catalog import DEFAULT_CATALOG
from ..semantics.spec import MotionPhase, SemanticMotionSpec
from ..semantics.taxonomy import ActionCatalog, Expectation, Severity
from .report import Finding, PhaseReport, ValidationReport, Verdict, decide_verdict
from .signals import Anatomy, compute_series, compute_signals, resolve_anatomy

log = logging.getLogger(__name__)

E = Expectation
S = Severity

#: Whole-clip physical plausibility. Bounds are loose: these exist to catch
#: broken motion, not to judge style. Measured baselines on good clips are
#: floor penetration <= 0.01 m and foot skate <= 0.04 m/s.
QUALITY_CHECKS: tuple[Expectation, ...] = (
    E("floor_penetration_m", maximum=0.08, describes="feet stay above the floor", severity=S.WARNING),
    # Hovering: the floor estimate follows the figure, so a clip whose feet never
    # reach y=0 looks perfectly grounded to every floor-relative signal.
    E("ground_offset_m", maximum=0.08, describes="stands on the ground, not floating", severity=S.WARNING),
    E("foot_skate_mps", maximum=0.35, describes="planted feet do not slide", severity=S.WARNING),
    E("max_joint_accel", maximum=900.0, describes="no jitter spikes", severity=S.WARNING),
)


def evaluate(
    expectation: Expectation,
    signals: dict[str, float],
    *,
    phase_index: int | None = None,
    phase_action: str | None = None,
) -> Finding:
    """Check one expectation against measured signals."""
    measured = signals.get(expectation.signal)
    if measured is None:
        return Finding(
            signal=expectation.signal,
            describes=expectation.describes,
            severity=expectation.severity,
            ok=False,
            measured=None,
            minimum=expectation.minimum,
            maximum=expectation.maximum,
            phase_index=phase_index,
            phase_action=phase_action,
        )
    ok = True
    if expectation.minimum is not None and measured < expectation.minimum:
        ok = False
    if expectation.maximum is not None and measured > expectation.maximum:
        ok = False
    return Finding(
        signal=expectation.signal,
        describes=expectation.describes,
        severity=expectation.severity,
        ok=ok,
        measured=float(measured),
        minimum=expectation.minimum,
        maximum=expectation.maximum,
        phase_index=phase_index,
        phase_action=phase_action,
    )


def segment_bounds_from_metadata(motion: MotionSequence) -> tuple[tuple[int, int], ...]:
    """Frame windows per requested segment, from the clip's own provenance.

    The generator records where each prompt segment landed, so a phase is
    checked over the frames that were actually asked to contain it.
    """
    segments = motion.metadata.extra.get("segments")
    if not isinstance(segments, Sequence) or not segments:
        return ()
    bounds = []
    for segment in segments:
        if not isinstance(segment, dict):
            return ()
        start, end = segment.get("start_frame"), segment.get("end_frame")
        if start is None or end is None:
            return ()
        bounds.append((int(start), int(end)))
    return tuple(bounds)


def _proportional_bounds(phases: Sequence[MotionPhase], num_frames: int) -> tuple[tuple[int, int], ...]:
    """Split the clip by phase duration, when provenance has no segment record."""
    total = sum(p.duration_seconds for p in phases) or 1.0
    bounds, cursor = [], 0
    for index, phase in enumerate(phases):
        share = phase.duration_seconds / total
        end = num_frames if index == len(phases) - 1 else cursor + int(round(share * num_frames))
        end = max(cursor + 1, min(end, num_frames))
        bounds.append((cursor, end))
        cursor = end
    return tuple(bounds)


class MotionValidator:
    """Checks a :class:`MotionSequence` against the spec that produced it.

    Args:
        catalog: Action catalog supplying per-action expectations.
        quality_checks: Whole-clip physical checks. Pass ``()`` to skip them.
    """

    def __init__(
        self,
        catalog: ActionCatalog | None = None,
        *,
        quality_checks: tuple[Expectation, ...] = QUALITY_CHECKS,
    ) -> None:
        self.catalog = catalog or DEFAULT_CATALOG
        self.quality_checks = quality_checks

    def validate(self, motion: MotionSequence, spec: SemanticMotionSpec | None = None) -> ValidationReport:
        """Validate ``motion``, using ``spec`` for the semantic expectations.

        Args:
            motion: The clip to check.
            spec: What was requested. If ``None``, it is recovered from the
                clip's own semantic metadata. Without either, only the physical
                quality checks run and the verdict reflects those alone.
        """
        anatomy = resolve_anatomy(motion)
        series = compute_series(motion, anatomy)
        clip_signals = compute_signals(motion, anatomy=anatomy, series=series)

        spec = spec or self.spec_from_metadata(motion)
        notes: list[str] = []
        phases: tuple[PhaseReport, ...] = ()

        if spec is None:
            notes.append("No SemanticMotionSpec available; only physical quality checks were run.")
        else:
            phases, phase_notes = self._validate_phases(motion, spec, anatomy, series)
            notes.extend(phase_notes)

        quality = tuple(evaluate(check, clip_signals) for check in self.quality_checks)
        findings = tuple(f for p in phases for f in p.findings) + quality

        return ValidationReport(
            verdict=decide_verdict(findings),
            phases=phases,
            quality=quality,
            clip_signals=clip_signals,
            spec_id=spec.spec_id if spec else None,
            notes=tuple(notes),
        )

    def _validate_phases(
        self,
        motion: MotionSequence,
        spec: SemanticMotionSpec,
        anatomy: Anatomy,
        series: Any,
    ) -> tuple[tuple[PhaseReport, ...], list[str]]:
        notes: list[str] = []
        bounds = segment_bounds_from_metadata(motion)
        if len(bounds) != len(spec.phases):
            bounds = _proportional_bounds(spec.phases, motion.num_frames)
            notes.append(
                "Segment boundaries were not recorded in the clip's provenance; "
                "phase windows were estimated from the requested durations."
            )

        reports = []
        for index, (phase, (start, end)) in enumerate(zip(spec.phases, bounds, strict=True)):
            if phase.action not in self.catalog:
                notes.append(f"Action {phase.action!r} is not in the catalog; phase not checked.")
                continue
            signals = compute_signals(motion, anatomy=anatomy, series=series, window=(start, end))
            resolved = self.catalog.resolve_phase(phase)
            is_last = index == len(spec.phases) - 1
            findings = tuple(
                evaluate(expectation, signals, phase_index=index, phase_action=phase.action)
                for expectation in self.catalog.expectations_for(phase)
                if is_last or not expectation.terminal_only
            )
            reports.append(
                PhaseReport(
                    index=index,
                    action=phase.action,
                    attributes=resolved.attributes,
                    prompt=self.catalog.render_prompt(phase),
                    start_frame=start,
                    end_frame=end,
                    signals=signals,
                    findings=findings,
                )
            )
        return tuple(reports), notes

    @staticmethod
    def spec_from_metadata(motion: MotionSequence) -> SemanticMotionSpec | None:
        """Recover the spec a clip was generated from, if it carries one."""
        semantics = motion.metadata.extra.get("semantics")
        if not isinstance(semantics, dict) or "phases" not in semantics:
            return None
        try:
            return SemanticMotionSpec.from_dict(semantics)
        except Exception as exc:  # noqa: BLE001 - malformed labels must not abort a batch
            log.warning("Could not rebuild spec from metadata: %s", exc)
            return None


def validate(
    motion: MotionSequence,
    spec: SemanticMotionSpec | None = None,
    *,
    catalog: ActionCatalog | None = None,
) -> ValidationReport:
    """Convenience wrapper around :class:`MotionValidator`."""
    return MotionValidator(catalog).validate(motion, spec)


__all__ = [
    "QUALITY_CHECKS",
    "MotionValidator",
    "Verdict",
    "evaluate",
    "segment_bounds_from_metadata",
    "validate",
]
