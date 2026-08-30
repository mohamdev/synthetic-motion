"""Preflight reporting: statuses, remediation text and typed escalation."""

from __future__ import annotations

import pytest

from synthmotion.errors import PreflightError
from synthmotion.preflight import (
    CheckResult,
    PreflightReport,
    Status,
    check_python,
    require_generation_ready,
    run_preflight,
)


def test_python_check_passes_on_a_supported_interpreter() -> None:
    assert check_python().status is Status.OK


def test_report_is_ok_when_only_warnings_are_present() -> None:
    report = PreflightReport(
        (
            CheckResult("a", Status.OK, "fine"),
            CheckResult("b", Status.WARN, "degraded", "do the thing"),
        )
    )
    assert report.ok
    assert report.get("b") is not None
    assert report.get("missing") is None


def test_report_is_not_ok_when_a_check_fails() -> None:
    report = PreflightReport((CheckResult("a", Status.FAIL, "broken", "fix it"),))
    assert not report.ok


def test_failure_formatting_includes_remediation() -> None:
    text = CheckResult("a", Status.FAIL, "broken", "run this\nand that").format()
    assert "[FAIL] a: broken" in text
    assert "run this" in text and "and that" in text


def test_ok_formatting_omits_remediation() -> None:
    assert "irrelevant" not in CheckResult("a", Status.OK, "fine", "irrelevant").format()


def test_run_preflight_never_raises_on_failure() -> None:
    def failing() -> CheckResult:
        return CheckResult("x", Status.FAIL, "nope", "fix")

    assert not run_preflight((failing,)).ok


def test_require_generation_ready_raises_a_typed_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import synthmotion.preflight as preflight

    monkeypatch.setattr(
        preflight,
        "check_kimodo",
        lambda: CheckResult("kimodo", Status.FAIL, "not installed", "bootstrap it"),
    )
    with pytest.raises(PreflightError) as excinfo:
        require_generation_ready()
    assert "not installed" in str(excinfo.value)
    assert "bootstrap it" in str(excinfo.value)


def test_stub_mode_skips_the_gated_text_encoder_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    import synthmotion.preflight as preflight

    called: list[str] = []

    def gated() -> CheckResult:
        called.append("gated")
        return CheckResult("text-encoder-access", Status.FAIL, "no access", "ask for it")

    monkeypatch.setattr(preflight, "check_text_encoder_access", gated)
    monkeypatch.setattr(preflight, "check_kimodo", lambda: CheckResult("kimodo", Status.OK, "ok"))
    monkeypatch.setattr(preflight, "check_torch_cuda", lambda: CheckResult("cuda", Status.OK, "ok"))
    monkeypatch.setattr(preflight, "check_checkpoint", lambda: CheckResult("checkpoint", Status.OK, "ok"))

    require_generation_ready(allow_stub_text_encoder=True)
    assert called == []
