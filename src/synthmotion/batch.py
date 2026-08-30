"""Generating and indexing a batch of clips.

A batch is a directory of NPZ clips plus an ``index.json`` holding, per clip, the
spec that produced it and the validation report. It is a working set for review
and iteration -- an interchange artifact like NPZ, not the final dataset format,
which is still undecided.

Generation is resumable: a clip whose NPZ already exists is skipped, so an
interrupted run continues rather than restarting.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .errors import ConfigurationError
from .io.npz import load_npz, save_npz
from .motion.generator import MotionGenerator
from .motion.types import MotionSequence
from .semantics.catalog import DEFAULT_CATALOG
from .semantics.spec import SemanticMotionSpec
from .semantics.taxonomy import ActionCatalog
from .validation.report import ValidationReport, Verdict
from .validation.validator import MotionValidator

log = logging.getLogger(__name__)

INDEX_FILENAME = "index.json"


@dataclass(frozen=True)
class ClipRecord:
    """One generated clip and everything known about it."""

    clip_id: str
    npz: str
    prompt: str
    seed: int | None
    spec: SemanticMotionSpec
    report: ValidationReport | None = None

    @property
    def verdict(self) -> str:
        return self.report.verdict.value if self.report else "unvalidated"

    def to_dict(self) -> dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "npz": self.npz,
            "prompt": self.prompt,
            "seed": self.seed,
            "spec": self.spec.to_dict(),
            "report": self.report.to_dict() if self.report else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ClipRecord:
        report = data.get("report")
        return cls(
            clip_id=str(data["clip_id"]),
            npz=str(data["npz"]),
            prompt=str(data.get("prompt", "")),
            seed=data.get("seed"),
            spec=SemanticMotionSpec.from_dict(data["spec"]),
            report=ValidationReport.from_dict(report) if report else None,
        )


@dataclass(frozen=True)
class BatchIndex:
    """The contents of one batch directory."""

    root: Path
    clips: tuple[ClipRecord, ...] = ()
    created_at: str = field(default_factory=lambda: _dt.datetime.now(_dt.timezone.utc).isoformat())

    def clip(self, clip_id: str) -> ClipRecord:
        for record in self.clips:
            if record.clip_id == clip_id:
                return record
        raise KeyError(f"No clip {clip_id!r} in batch {self.root}.")

    def load_motion(self, clip_id: str) -> MotionSequence:
        return load_npz(self.root / self.clip(clip_id).npz)

    def counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for record in self.clips:
            counts[record.verdict] = counts.get(record.verdict, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "created_at": self.created_at,
            "counts": self.counts(),
            "clips": [c.to_dict() for c in self.clips],
        }

    def save(self) -> Path:
        path = self.root / INDEX_FILENAME
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), "utf-8")
        return path


def load_batch(root: str | Path) -> BatchIndex:
    """Read a batch directory written by :func:`generate_batch`."""
    root = Path(root)
    path = root / INDEX_FILENAME
    if not path.is_file():
        raise ConfigurationError(
            f"{root} is not a batch directory ({INDEX_FILENAME} is missing). "
            "Create one with `synthmotion-batch`."
        )
    data = json.loads(path.read_text("utf-8"))
    return BatchIndex(
        root=root,
        clips=tuple(ClipRecord.from_dict(c) for c in data.get("clips", ())),
        created_at=str(data.get("created_at", "")),
    )


def clip_id_for(spec: SemanticMotionSpec, seed: int | None) -> str:
    """Stable identifier for a (spec, seed) pair."""
    suffix = "noseed" if seed is None else f"s{seed}"
    # Spec ids come from action and attribute names, so they are already safe
    # for a filename; guard anyway in case of a hand-written spec_id.
    stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in spec.spec_id)
    return f"{stem}__{suffix}"


def generate_batch(
    generator: MotionGenerator,
    specs: Sequence[SemanticMotionSpec],
    out_dir: str | Path,
    *,
    seeds: Iterable[int] = (0,),
    catalog: ActionCatalog | None = None,
    validator: MotionValidator | None = None,
    overwrite: bool = False,
    progress: bool = True,
) -> BatchIndex:
    """Generate, validate and index every (spec, seed) combination.

    Args:
        generator: A loaded motion generator.
        specs: Specs to generate.
        out_dir: Batch directory. Created if absent.
        seeds: Seeds per spec. More seeds gives sample variety for the same label.
        catalog: Catalog used to render prompts. Defaults to the shipped one.
        validator: Validator to run on each clip. ``None`` builds a default one.
        overwrite: Regenerate clips whose NPZ already exists.
        progress: Log a line per clip.

    Returns:
        The saved :class:`BatchIndex`.
    """
    catalog = catalog or DEFAULT_CATALOG
    validator = validator or MotionValidator(catalog)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    seeds = list(seeds)

    records: list[ClipRecord] = []
    total = len(specs) * len(seeds)
    done = 0
    for spec in specs:
        for seed in seeds:
            done += 1
            clip_id = clip_id_for(spec, seed)
            npz_name = f"{clip_id}.npz"
            npz_path = root / npz_name

            if npz_path.is_file() and not overwrite:
                motion = load_npz(npz_path)
            else:
                request = spec.to_request(catalog, seed=seed)
                motion = generator.generate(request)
                save_npz(motion, npz_path)

            report = validator.validate(motion, spec)
            record = ClipRecord(
                clip_id=clip_id,
                npz=npz_name,
                prompt=spec.prompt(catalog),
                seed=seed,
                spec=spec,
                report=report,
            )
            records.append(record)
            if progress:
                marker = {
                    Verdict.PASS: "pass",
                    Verdict.SUSPECT: "SUSPECT",
                    Verdict.FAIL: "FAIL",
                }[report.verdict]
                log.info("[%d/%d] %-8s %s", done, total, marker, clip_id)

    index = BatchIndex(root=root, clips=tuple(records))
    index.save()
    return index


def revalidate(
    root: str | Path,
    *,
    catalog: ActionCatalog | None = None,
    validator: MotionValidator | None = None,
) -> BatchIndex:
    """Re-run validation over an existing batch without regenerating anything.

    The loop this whole design is for: adjust a threshold in the catalog, run
    this, and see immediately whether the clips a human called clean now pass.
    """
    catalog = catalog or DEFAULT_CATALOG
    validator = validator or MotionValidator(catalog)
    index = load_batch(root)
    records = []
    for record in index.clips:
        motion = load_npz(index.root / record.npz)
        report = validator.validate(motion, record.spec)
        records.append(
            ClipRecord(
                clip_id=record.clip_id,
                npz=record.npz,
                prompt=record.prompt,
                seed=record.seed,
                spec=record.spec,
                report=report,
            )
        )
    updated = BatchIndex(root=index.root, clips=tuple(records), created_at=index.created_at)
    updated.save()
    return updated
