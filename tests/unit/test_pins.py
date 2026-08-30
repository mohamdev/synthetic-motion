"""The pin file is the single source of truth for the tested Kimodo revision."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from synthmotion import pins

PIN_FILE = Path(__file__).resolve().parents[2] / "kimodo.pin"


@pytest.mark.skipif(not PIN_FILE.is_file(), reason="running from an installed wheel")
def test_module_constants_match_the_pin_file() -> None:
    values = pins.parse_pin_file(PIN_FILE)
    assert pins.KIMODO_GIT_REV == values["KIMODO_GIT_REV"]
    assert pins.KIMODO_CHECKPOINT_REPO == values["KIMODO_CHECKPOINT_REPO"]
    assert pins.KIMODO_CHECKPOINT_REVISION == values["KIMODO_CHECKPOINT_REVISION"]


@pytest.mark.skipif(not PIN_FILE.is_file(), reason="running from an installed wheel")
def test_packaging_fallbacks_match_the_pin_file() -> None:
    # The fallbacks are what an installed wheel reports; they must not drift.
    values = pins.parse_pin_file(PIN_FILE)
    assert pins._FALLBACK == values


@pytest.mark.skipif(not PIN_FILE.is_file(), reason="running from an installed wheel")
def test_pyproject_git_extra_matches_the_pin() -> None:
    pyproject = (PIN_FILE.parent / "pyproject.toml").read_text()
    revs = re.findall(r"kimodo\.git@([0-9a-f]{40})", pyproject)
    assert revs, "pyproject.toml should declare the pinned kimodo git dependency"
    assert set(revs) == {pins.KIMODO_GIT_REV}


def test_revisions_are_full_length_shas() -> None:
    assert re.fullmatch(r"[0-9a-f]{40}", pins.KIMODO_GIT_REV)
    assert re.fullmatch(r"[0-9a-f]{40}", pins.KIMODO_CHECKPOINT_REVISION)


def test_we_are_pinned_to_the_commercially_licensed_soma_checkpoint() -> None:
    # Kimodo-SMPLX-RP is under the NVIDIA R&D (non-commercial) model licence and
    # is deliberately out of scope. See THIRD_PARTY_NOTICES.md.
    assert pins.KIMODO_CHECKPOINT_REPO == "nvidia/Kimodo-SOMA-RP-v1.1"
    assert "SMPLX" not in pins.KIMODO_CHECKPOINT_REPO


def test_pin_parser_rejects_malformed_lines(tmp_path: Path) -> None:
    bad = tmp_path / "bad.pin"
    bad.write_text("# comment\n\nNOT_A_PAIR\n")
    with pytest.raises(ValueError, match="expected KEY=VALUE"):
        pins.parse_pin_file(bad)


def test_pin_parser_ignores_comments_and_blanks(tmp_path: Path) -> None:
    good = tmp_path / "good.pin"
    good.write_text("# header\n\nA=1\n  B=two  \n")
    assert pins.parse_pin_file(good) == {"A": "1", "B": "two"}
