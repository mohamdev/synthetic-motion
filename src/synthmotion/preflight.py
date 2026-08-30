"""Environment preconditions, checked before anything expensive happens.

The point is to fail in one readable paragraph instead of 300 lines of
third-party traceback.  Every check reports a status and, when it fails,
copy-pasteable remediation.

Checks are cheap and side-effect free except :func:`check_checkpoint`, which may
consult the Hugging Face API (but never downloads weights).
"""

from __future__ import annotations

import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from .errors import (
    CheckpointUnavailableError,
    KimodoNotInstalledError,
    PreflightError,
    TextEncoderAccessError,
    VisualizationUnavailableError,
)
from .pins import (
    KIMODO_CHECKPOINT_REPO,
    KIMODO_GIT_REV,
    KIMODO_TEXT_ENCODER_BASE,
    KIMODO_TEXT_ENCODER_GATED_BASE,
)

MIN_PYTHON = (3, 10)

#: Below this, the text encoder cannot share the GPU with the diffusion model.
TEXT_ENCODER_GPU_MIN_GB = 20.0


class Status(str, Enum):
    OK = "ok"
    WARN = "warn"
    FAIL = "fail"


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: Status
    detail: str
    remediation: str | None = None

    @property
    def ok(self) -> bool:
        return self.status is not Status.FAIL

    def format(self) -> str:
        mark = {Status.OK: "[ ok ]", Status.WARN: "[warn]", Status.FAIL: "[FAIL]"}[self.status]
        line = f"{mark} {self.name}: {self.detail}"
        if self.remediation and self.status is not Status.OK:
            indented = "\n".join(f"       {ln}" for ln in self.remediation.splitlines())
            line = f"{line}\n{indented}"
        return line


@dataclass(frozen=True)
class PreflightReport:
    results: tuple[CheckResult, ...]

    @property
    def ok(self) -> bool:
        return all(r.ok for r in self.results)

    def get(self, name: str) -> CheckResult | None:
        return next((r for r in self.results if r.name == name), None)

    def format(self) -> str:
        return "\n".join(r.format() for r in self.results)


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------


def check_python() -> CheckResult:
    version = ".".join(str(p) for p in sys.version_info[:3])
    if sys.version_info[:2] < MIN_PYTHON:
        return CheckResult(
            "python",
            Status.FAIL,
            f"Python {version} is too old (need >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]}).",
            "conda create -n synthetic-motion python=3.12 && conda activate synthetic-motion",
        )
    return CheckResult("python", Status.OK, f"Python {version}")


def check_torch_cuda() -> CheckResult:
    try:
        import torch
    except ImportError as exc:
        return CheckResult(
            "torch",
            Status.FAIL,
            f"PyTorch is not importable ({exc}).",
            "pip install torch --index-url https://download.pytorch.org/whl/cu124",
        )

    if not torch.cuda.is_available():
        return CheckResult(
            "cuda",
            Status.WARN,
            f"torch {torch.__version__} sees no CUDA device; generation will fall back to CPU "
            "and take minutes per clip.",
            "Check `nvidia-smi`, and that the installed torch build matches your driver "
            "(torch.version.cuda is "
            f"{torch.version.cuda}).",
        )

    name = torch.cuda.get_device_name(0)
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    detail = f"{name}, {total_gb:.1f} GB VRAM, torch {torch.__version__} (cuda {torch.version.cuda})"
    if total_gb < TEXT_ENCODER_GPU_MIN_GB:
        return CheckResult(
            "cuda",
            Status.OK,
            f"{detail} -- keep TEXT_ENCODER_DEVICE=cpu (the default) on this card.",
        )
    return CheckResult("cuda", Status.OK, detail)


def check_kimodo() -> CheckResult:
    try:
        import kimodo
    except ImportError as exc:
        return CheckResult(
            "kimodo",
            Status.FAIL,
            f"Kimodo is not installed ({exc}).",
            "./scripts/bootstrap_kimodo.sh",
        )

    location = getattr(kimodo, "__file__", "?")
    installed_rev = _installed_kimodo_rev()
    if installed_rev and installed_rev != KIMODO_GIT_REV:
        return CheckResult(
            "kimodo",
            Status.WARN,
            f"installed from {location} at revision {installed_rev[:12]}, but kimodo.pin "
            f"records {KIMODO_GIT_REV[:12]}.",
            "./scripts/bootstrap_kimodo.sh  # re-pins and reinstalls",
        )
    rev = f" @ {KIMODO_GIT_REV[:12]}" if installed_rev else ""
    return CheckResult("kimodo", Status.OK, f"importable from {location}{rev}")


def _installed_kimodo_rev() -> str | None:
    """Git revision of the third_party clone, if it is present."""
    import subprocess
    from pathlib import Path

    for parent in Path(__file__).resolve().parents:
        clone = parent / "third_party" / "kimodo"
        if (clone / ".git").exists():
            git = shutil.which("git")
            if git is None:
                return None
            result = subprocess.run(
                [git, "-C", str(clone), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
            )
            return result.stdout.strip() or None
    return None


def check_huggingface_auth() -> CheckResult:
    try:
        from huggingface_hub import whoami
    except ImportError as exc:
        return CheckResult(
            "hf-auth",
            Status.FAIL,
            f"huggingface_hub is not importable ({exc}).",
            "pip install huggingface_hub",
        )
    try:
        user = whoami()
    except Exception as exc:  # noqa: BLE001 - hub raises several unrelated auth errors
        return CheckResult(
            "hf-auth",
            Status.FAIL,
            f"not authenticated with Hugging Face ({type(exc).__name__}).",
            "hf auth login          # or: export HF_TOKEN=...",
        )
    return CheckResult("hf-auth", Status.OK, f"authenticated as {user.get('name', '?')}")


def check_text_encoder_access() -> CheckResult:
    """Verify read access to the gated Llama base model the text encoder needs.

    The LLM2Vec repos hold only LoRA adapters; the 8B base weights come from
    ``meta-llama/Meta-Llama-3-8B-Instruct``, which is gated per-user.
    """
    try:
        from huggingface_hub import auth_check
    except ImportError:
        return CheckResult(
            "text-encoder-access", Status.WARN, "huggingface_hub too old to check gated access; skipping."
        )

    remediation = (
        f"1. Open https://huggingface.co/{KIMODO_TEXT_ENCODER_GATED_BASE} and accept the\n"
        "   Llama 3 Community License (grants are usually near-instant).\n"
        "2. Make sure the token you are logged in with belongs to the account that\n"
        "   was granted access:  hf auth whoami\n"
        "3. Re-run:  synthmotion-preflight"
    )
    try:
        auth_check(KIMODO_TEXT_ENCODER_GATED_BASE)
    except Exception as exc:  # noqa: BLE001 - GatedRepoError/HfHubHTTPError/OSError all land here
        return CheckResult(
            "text-encoder-access",
            Status.FAIL,
            f"no access to the gated base model {KIMODO_TEXT_ENCODER_GATED_BASE} ({type(exc).__name__}).",
            remediation,
        )
    return CheckResult(
        "text-encoder-access",
        Status.OK,
        f"{KIMODO_TEXT_ENCODER_GATED_BASE} readable (adapters: {KIMODO_TEXT_ENCODER_BASE})",
    )


def check_checkpoint() -> CheckResult:
    """Confirm the Kimodo checkpoint repo is reachable. Does not download weights."""
    try:
        from huggingface_hub import model_info
    except ImportError as exc:
        return CheckResult("checkpoint", Status.FAIL, f"huggingface_hub is not importable ({exc}).")
    try:
        info = model_info(KIMODO_CHECKPOINT_REPO)
    except Exception as exc:  # noqa: BLE001 - network and auth failures both matter here
        return CheckResult(
            "checkpoint",
            Status.FAIL,
            f"cannot reach {KIMODO_CHECKPOINT_REPO} ({type(exc).__name__}: {exc}).",
            "Check network access, then re-run. The checkpoint is public and ungated.",
        )
    revision = (info.sha or "unknown")[:12]
    return CheckResult("checkpoint", Status.OK, f"{KIMODO_CHECKPOINT_REPO} @ {revision}")


def check_rerun() -> CheckResult:
    try:
        import rerun
    except ImportError:
        return CheckResult(
            "rerun",
            Status.WARN,
            "rerun-sdk is not installed; the viewer is unavailable (generation still works).",
            "pip install 'rerun-sdk>=0.20'",
        )
    return CheckResult("rerun", Status.OK, f"rerun-sdk {rerun.__version__}")


ALL_CHECKS: tuple[Callable[[], CheckResult], ...] = (
    check_python,
    check_torch_cuda,
    check_kimodo,
    check_huggingface_auth,
    check_text_encoder_access,
    check_checkpoint,
    check_rerun,
)


def run_preflight(checks: tuple[Callable[[], CheckResult], ...] = ALL_CHECKS) -> PreflightReport:
    """Run every check and collect the results. Never raises for a failed check."""
    return PreflightReport(tuple(check() for check in checks))


# ---------------------------------------------------------------------------
# Enforcement helpers used on the generation path
# ---------------------------------------------------------------------------


def _raise(result: CheckResult, error_type: type[PreflightError]) -> None:
    raise error_type(result.detail, result.remediation)


def require_generation_ready(*, allow_stub_text_encoder: bool = False) -> PreflightReport:
    """Fail fast, with a typed error, if motion generation cannot possibly work.

    Args:
        allow_stub_text_encoder: Skip the gated-Llama check. Only for the
            plumbing diagnostic, which does not use the real text encoder.

    Raises:
        KimodoNotInstalledError, TextEncoderAccessError, CheckpointUnavailableError
    """
    checks: list[Callable[[], CheckResult]] = [check_python, check_torch_cuda, check_kimodo]
    if not allow_stub_text_encoder:
        checks += [check_huggingface_auth, check_text_encoder_access]
    checks.append(check_checkpoint)

    report = run_preflight(tuple(checks))
    errors: dict[str, type[PreflightError]] = {
        "kimodo": KimodoNotInstalledError,
        "hf-auth": TextEncoderAccessError,
        "text-encoder-access": TextEncoderAccessError,
        "checkpoint": CheckpointUnavailableError,
    }
    for result in report.results:
        if result.status is Status.FAIL:
            _raise(result, errors.get(result.name, PreflightError))
    return report


def require_rerun() -> None:
    """Raise :class:`VisualizationUnavailableError` if rerun-sdk is missing."""
    result = check_rerun()
    if result.status is not Status.OK:
        raise VisualizationUnavailableError(result.detail, result.remediation)
