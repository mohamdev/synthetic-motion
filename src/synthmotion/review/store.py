"""Persistence for human review verdicts.

Append-only JSONL, one record per submission. Append-only because a review is an
observation with a timestamp, not a mutable field: when a reviewer changes their
mind, that is a second observation and the history is worth keeping. Readers
collapse to the latest record per clip.

The records are the training signal for the *pipeline itself*. Two tags in
particular close the loop:

* ``mislabelled`` -- the motion is good and the validator is wrong, so a
  threshold in the catalog needs moving.
* ``missing_action`` / ``wrong_action`` -- the motion is genuinely wrong, so the
  prompt phrasing needs changing.

Telling those two apart is the whole reason a human is in the loop.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from ..errors import ConfigurationError

REVIEW_FILENAME = "reviews.jsonl"


class ReviewVerdict(str, Enum):
    """A human's judgement of a clip."""

    CLEAN = "clean"
    POOR = "poor"
    UNUSABLE = "unusable"
    SKIP = "skip"


#: Structured reasons, so review output is aggregatable rather than only prose.
#: The free-text comment stays available for everything these do not cover.
REVIEW_TAGS: tuple[tuple[str, str], ...] = (
    ("missing_action", "A requested action does not happen at all"),
    ("wrong_action", "Performs a different action than requested"),
    ("incomplete", "Starts the action but does not finish it"),
    ("too_subtle", "Right action, but far too weak or shallow"),
    ("too_extreme", "Right action, but exaggerated or unnatural in scale"),
    ("phase_bleed", "Phases blur together or occur in the wrong order"),
    ("unnatural", "Physically implausible or robotic movement"),
    ("foot_slide", "Feet slide along the ground"),
    ("jitter", "Twitchy or noisy motion"),
    ("mislabelled", "Motion is fine -- the validator is wrong"),
)

TAG_KEYS = tuple(key for key, _ in REVIEW_TAGS)


@dataclass(frozen=True)
class ReviewRecord:
    """One human judgement of one clip.

    Attributes:
        clip_id: Identifies the clip within the batch.
        verdict: The human's judgement.
        tags: Structured reasons drawn from :data:`TAG_KEYS`.
        comment: Free text. This is where the detail that drives prompt rewrites
            lives, so it is never truncated.
        reviewer: Who reviewed it.
        reviewed_at: UTC ISO timestamp.
        validator_verdict: What the validator said, recorded alongside so
            agreement can be measured without re-running validation.
        spec_id: The spec the clip came from.
    """

    clip_id: str
    verdict: ReviewVerdict
    tags: tuple[str, ...] = ()
    comment: str = ""
    reviewer: str = ""
    reviewed_at: str = field(default_factory=lambda: _dt.datetime.now(_dt.timezone.utc).isoformat())
    validator_verdict: str | None = None
    spec_id: str | None = None

    def __post_init__(self) -> None:
        unknown = [t for t in self.tags if t not in TAG_KEYS]
        if unknown:
            raise ConfigurationError(f"Unknown review tag(s) {unknown}. Known: {', '.join(TAG_KEYS)}.")

    @property
    def agrees_with_validator(self) -> bool | None:
        """Whether human and validator reached the same conclusion.

        ``None`` when either side has no opinion. Disagreements are the
        interesting rows: validator-pass/human-poor means a missing check,
        validator-fail/human-clean means a threshold that is too tight.
        """
        if self.validator_verdict is None or self.verdict is ReviewVerdict.SKIP:
            return None
        validator_ok = self.validator_verdict == "pass"
        human_ok = self.verdict is ReviewVerdict.CLEAN
        return validator_ok == human_ok

    def to_dict(self) -> dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "verdict": self.verdict.value,
            "tags": list(self.tags),
            "comment": self.comment,
            "reviewer": self.reviewer,
            "reviewed_at": self.reviewed_at,
            "validator_verdict": self.validator_verdict,
            "spec_id": self.spec_id,
            "agrees_with_validator": self.agrees_with_validator,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReviewRecord:
        return cls(
            clip_id=str(data["clip_id"]),
            verdict=ReviewVerdict(data["verdict"]),
            tags=tuple(data.get("tags") or ()),
            comment=str(data.get("comment", "")),
            reviewer=str(data.get("reviewer", "")),
            reviewed_at=str(data.get("reviewed_at", "")),
            validator_verdict=data.get("validator_verdict"),
            spec_id=data.get("spec_id"),
        )


class ReviewStore:
    """Append-only JSONL store of :class:`ReviewRecord`."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if self.path.is_dir():
            self.path = self.path / REVIEW_FILENAME

    def append(self, record: ReviewRecord) -> None:
        """Append one record, creating the file if needed."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record.to_dict(), ensure_ascii=False)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def __iter__(self) -> Iterator[ReviewRecord]:
        """Every record in write order. Malformed lines are skipped, not fatal."""
        if not self.path.is_file():
            return
        with self.path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield ReviewRecord.from_dict(json.loads(line))
                except (json.JSONDecodeError, KeyError, ValueError, ConfigurationError):
                    continue

    def latest(self) -> dict[str, ReviewRecord]:
        """The most recent record per clip."""
        found: dict[str, ReviewRecord] = {}
        for record in self:
            found[record.clip_id] = record
        return found

    def stats(self) -> dict[str, Any]:
        """Counts by verdict and tag, plus validator agreement."""
        latest = self.latest()
        verdicts: dict[str, int] = {}
        tags: dict[str, int] = {}
        agree = disagree = 0
        for record in latest.values():
            verdicts[record.verdict.value] = verdicts.get(record.verdict.value, 0) + 1
            for tag in record.tags:
                tags[tag] = tags.get(tag, 0) + 1
            agreement = record.agrees_with_validator
            if agreement is True:
                agree += 1
            elif agreement is False:
                disagree += 1
        return {
            "reviewed": len(latest),
            "verdicts": verdicts,
            "tags": tags,
            "validator_agree": agree,
            "validator_disagree": disagree,
        }

    def export_json(self, destination: str | Path) -> Path:
        """Write the collapsed latest-per-clip view, for downstream analysis."""
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "stats": self.stats(),
            "reviews": [r.to_dict() for r in self.latest().values()],
        }
        # Write via a temporary file so a crash cannot truncate an existing export.
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=destination.parent, delete=False
        ) as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            temporary = Path(handle.name)
        temporary.replace(destination)
        return destination
