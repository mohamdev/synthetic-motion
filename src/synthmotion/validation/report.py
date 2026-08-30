"""Validation results: what was checked, what was measured, what failed.

Findings always carry the measured value alongside the bound it was compared
against. A report that says "squat depth 0.81, expected <= 0.55" is actionable —
it tells you whether to rephrase the prompt or move the threshold. A bare "FAIL"
is not, and would make the human review loop pointless.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from ..semantics.taxonomy import Severity


class Verdict(str, Enum):
    """Overall judgement for one clip.

    PASS      every expectation held.
    SUSPECT   only warnings failed, or something could not be measured. Worth a
              human's eyes -- this is the queue the review tool prioritises.
    FAIL      an expectation marked ERROR was violated: the clip does not show
              what was asked for.
    """

    PASS = "pass"
    SUSPECT = "suspect"
    FAIL = "fail"


@dataclass(frozen=True)
class Finding:
    """One expectation, evaluated.

    Attributes:
        signal: Signal that was checked.
        describes: Human phrase for what the check means.
        severity: Severity of the expectation that produced this finding.
        ok: Whether the expectation held. ``False`` with ``measured=None`` means
            the signal could not be computed, which is reported rather than
            silently passed.
        measured: The measured value, or ``None`` if unavailable.
        minimum: Lower bound, if any.
        maximum: Upper bound, if any.
        phase_index: Index of the phase this applies to, or ``None`` for a
            whole-clip quality check.
        phase_action: Action key of that phase.
    """

    signal: str
    describes: str
    severity: Severity
    ok: bool
    measured: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    phase_index: int | None = None
    phase_action: str | None = None

    @property
    def unmeasurable(self) -> bool:
        return self.measured is None

    def describe(self) -> str:
        """One line explaining the finding, suitable for a terminal or the UI."""
        where = f"[{self.phase_action}] " if self.phase_action else ""
        label = self.describes or self.signal
        if self.unmeasurable:
            return f"{where}{label}: {self.signal} could not be measured"
        bound = []
        if self.minimum is not None:
            bound.append(f">= {self.minimum:g}")
        if self.maximum is not None:
            bound.append(f"<= {self.maximum:g}")
        verdict = "ok" if self.ok else "expected"
        return f"{where}{label}: {self.measured:.3g} ({verdict} {' and '.join(bound)})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal": self.signal,
            "describes": self.describes,
            "severity": self.severity.value,
            "ok": self.ok,
            "measured": self.measured,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "phase_index": self.phase_index,
            "phase_action": self.phase_action,
            "message": self.describe(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Finding:
        return cls(
            signal=str(data["signal"]),
            describes=str(data.get("describes", "")),
            severity=Severity(data.get("severity", "error")),
            ok=bool(data["ok"]),
            measured=data.get("measured"),
            minimum=data.get("minimum"),
            maximum=data.get("maximum"),
            phase_index=data.get("phase_index"),
            phase_action=data.get("phase_action"),
        )


@dataclass(frozen=True)
class PhaseReport:
    """Findings and measurements for one phase's frame window."""

    index: int
    action: str
    attributes: Mapping[str, str]
    prompt: str
    start_frame: int
    end_frame: int
    signals: Mapping[str, float]
    findings: tuple[Finding, ...]

    @property
    def failures(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if not f.ok)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "action": self.action,
            "attributes": dict(self.attributes),
            "prompt": self.prompt,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "signals": {k: round(v, 4) for k, v in self.signals.items()},
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass(frozen=True)
class ValidationReport:
    """The full result of validating one clip."""

    verdict: Verdict
    phases: tuple[PhaseReport, ...] = ()
    quality: tuple[Finding, ...] = ()
    clip_signals: Mapping[str, float] = field(default_factory=dict)
    spec_id: str | None = None
    notes: tuple[str, ...] = ()

    @property
    def findings(self) -> tuple[Finding, ...]:
        """Every finding, phase checks first then whole-clip quality checks."""
        return tuple(f for phase in self.phases for f in phase.findings) + self.quality

    @property
    def failures(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if not f.ok)

    @property
    def errors(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.failures if f.severity is Severity.ERROR)

    @property
    def warnings(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.failures if f.severity is Severity.WARNING)

    def summary(self) -> str:
        """A one-line headline, e.g. ``fail: 2 errors, 1 warning``."""
        if self.verdict is Verdict.PASS:
            return f"pass: {len(self.findings)} checks"
        parts = []
        if self.errors:
            parts.append(f"{len(self.errors)} error{'s' if len(self.errors) != 1 else ''}")
        if self.warnings:
            parts.append(f"{len(self.warnings)} warning{'s' if len(self.warnings) != 1 else ''}")
        return f"{self.verdict.value}: {', '.join(parts) or 'no measurable checks'}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict.value,
            "summary": self.summary(),
            "spec_id": self.spec_id,
            "phases": [p.to_dict() for p in self.phases],
            "quality": [f.to_dict() for f in self.quality],
            "clip_signals": {k: round(v, 4) for k, v in self.clip_signals.items()},
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ValidationReport:
        phases: Sequence[Mapping[str, Any]] = data.get("phases", ())
        return cls(
            verdict=Verdict(data["verdict"]),
            phases=tuple(
                PhaseReport(
                    index=int(p["index"]),
                    action=str(p["action"]),
                    attributes=dict(p.get("attributes", {})),
                    prompt=str(p.get("prompt", "")),
                    start_frame=int(p["start_frame"]),
                    end_frame=int(p["end_frame"]),
                    signals=dict(p.get("signals", {})),
                    findings=tuple(Finding.from_dict(f) for f in p.get("findings", ())),
                )
                for p in phases
            ),
            quality=tuple(Finding.from_dict(f) for f in data.get("quality", ())),
            clip_signals=dict(data.get("clip_signals", {})),
            spec_id=data.get("spec_id"),
            notes=tuple(data.get("notes", ())),
        )


def decide_verdict(findings: Sequence[Finding]) -> Verdict:
    """PASS / SUSPECT / FAIL from a set of findings.

    An unmeasurable check never passes silently: it downgrades to SUSPECT so it
    reaches a human instead of being counted as a success.
    """
    failed = [f for f in findings if not f.ok]
    if any(f.severity is Severity.ERROR and not f.unmeasurable for f in failed):
        return Verdict.FAIL
    if failed:
        return Verdict.SUSPECT
    return Verdict.PASS
