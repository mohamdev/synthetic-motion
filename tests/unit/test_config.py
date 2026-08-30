"""KimodoConfig validation and environment plumbing."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from synthmotion.config import DEFAULT_MODEL_NAME, KimodoConfig
from synthmotion.errors import ConfigurationError


def test_defaults_target_the_pinned_commercial_checkpoint() -> None:
    config = KimodoConfig()
    assert config.model_name == DEFAULT_MODEL_NAME == "Kimodo-SOMA-RP-v1.1"
    # The 12 GB dev card cannot hold the 8B text encoder alongside the model.
    assert config.text_encoder_device == "cpu"


def test_empty_model_name_rejected() -> None:
    with pytest.raises(ConfigurationError, match="model_name"):
        KimodoConfig(model_name="  ")


def test_non_positive_diffusion_steps_rejected() -> None:
    with pytest.raises(ConfigurationError, match="diffusion_steps"):
        KimodoConfig(diffusion_steps=0)


def test_unknown_cfg_type_rejected() -> None:
    with pytest.raises(ConfigurationError, match="cfg_type"):
        KimodoConfig(cfg_type="magic")  # type: ignore[arg-type]


def test_api_mode_requires_a_url() -> None:
    with pytest.raises(ConfigurationError, match="text_encoder_url"):
        KimodoConfig(text_encoder_mode="api")


@pytest.mark.parametrize(
    ("cfg_type", "expected"),
    [("separated", (2.0, 2.0)), ("regular", (2.0,)), ("nocfg", None)],
)
def test_cfg_weights_match_kimodos_expected_shape(cfg_type: str, expected: tuple[float, ...] | None) -> None:
    assert KimodoConfig(cfg_type=cfg_type).cfg_weights == expected  # type: ignore[arg-type]


def test_apply_environment_sets_what_kimodo_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEXT_ENCODER_URL", raising=False)
    applied = KimodoConfig(text_encoder_device="cuda").apply_environment()
    assert applied["TEXT_ENCODER_DEVICE"] == "cuda"
    assert applied["TEXT_ENCODER_MODE"] == "local"
    assert os.environ["TEXT_ENCODER_DEVICE"] == "cuda"
    assert "TEXT_ENCODER_URL" not in applied


def test_apply_environment_forwards_service_url_and_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = KimodoConfig(
        text_encoder_mode="api", text_encoder_url="http://127.0.0.1:9550/", cache_dir=tmp_path
    )
    applied = config.apply_environment()
    assert applied["TEXT_ENCODER_MODE"] == "api"
    assert applied["TEXT_ENCODER_URL"] == "http://127.0.0.1:9550/"
    assert applied["HF_HOME"] == str(tmp_path)


def test_config_is_immutable() -> None:
    with pytest.raises(AttributeError):
        KimodoConfig().diffusion_steps = 5  # type: ignore[misc]
