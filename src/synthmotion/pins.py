"""Pinned third-party revisions, parsed from ``kimodo.pin`` at the repo root.

``kimodo.pin`` is the single source of truth so that the bootstrap shell script
and the Python package can never disagree about which Kimodo revision was
tested.  When ``synthmotion`` is installed from a wheel the file is absent; in
that case the values fall back to the constants recorded here at packaging time
and :data:`PIN_FILE_FOUND` is ``False``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

# Recorded at packaging time. Kept in sync with kimodo.pin by tests/unit/test_pins.py.
_FALLBACK: Final[dict[str, str]] = {
    "KIMODO_REPO_URL": "https://github.com/nv-tlabs/kimodo.git",
    "KIMODO_GIT_REV": "1aece8c124d73d255ceff5086d983b844c9f4e94",
    "KIMODO_GIT_REV_DATE": "2026-07-13",
    "KIMODO_CHECKPOINT_REPO": "nvidia/Kimodo-SOMA-RP-v1.1",
    "KIMODO_CHECKPOINT_REVISION": "6c9233af1180b8151e3c4703477104af5dce9dd5",
    "KIMODO_TEXT_ENCODER_BASE": "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp",
    "KIMODO_TEXT_ENCODER_PEFT": "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised",
    "KIMODO_TEXT_ENCODER_GATED_BASE": "meta-llama/Meta-Llama-3-8B-Instruct",
}


def _find_pin_file() -> Path | None:
    """Walk up from this module looking for ``kimodo.pin``."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "kimodo.pin"
        if candidate.is_file():
            return candidate
    return None


def parse_pin_file(path: Path) -> dict[str, str]:
    """Parse the strict ``KEY=VALUE`` pin format. Blank lines and ``#`` comments ignored."""
    values: dict[str, str] = {}
    for lineno, raw in enumerate(path.read_text().splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"{path}:{lineno}: expected KEY=VALUE, got {raw!r}")
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip()
    return values


_pin_path = _find_pin_file()
PIN_FILE_FOUND: Final[bool] = _pin_path is not None
_PINS: Final[dict[str, str]] = {**_FALLBACK, **(parse_pin_file(_pin_path) if _pin_path else {})}

KIMODO_REPO_URL: Final[str] = _PINS["KIMODO_REPO_URL"]
KIMODO_GIT_REV: Final[str] = _PINS["KIMODO_GIT_REV"]
KIMODO_GIT_REV_DATE: Final[str] = _PINS["KIMODO_GIT_REV_DATE"]
KIMODO_CHECKPOINT_REPO: Final[str] = _PINS["KIMODO_CHECKPOINT_REPO"]
KIMODO_CHECKPOINT_REVISION: Final[str] = _PINS["KIMODO_CHECKPOINT_REVISION"]
KIMODO_TEXT_ENCODER_BASE: Final[str] = _PINS["KIMODO_TEXT_ENCODER_BASE"]
KIMODO_TEXT_ENCODER_PEFT: Final[str] = _PINS["KIMODO_TEXT_ENCODER_PEFT"]
KIMODO_TEXT_ENCODER_GATED_BASE: Final[str] = _PINS["KIMODO_TEXT_ENCODER_GATED_BASE"]

__all__ = [
    "KIMODO_CHECKPOINT_REPO",
    "KIMODO_CHECKPOINT_REVISION",
    "KIMODO_GIT_REV",
    "KIMODO_GIT_REV_DATE",
    "KIMODO_REPO_URL",
    "KIMODO_TEXT_ENCODER_BASE",
    "KIMODO_TEXT_ENCODER_GATED_BASE",
    "KIMODO_TEXT_ENCODER_PEFT",
    "PIN_FILE_FOUND",
    "parse_pin_file",
]
