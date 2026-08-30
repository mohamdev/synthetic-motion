"""GenerationMetadata serialization and the extensibility contract."""

from __future__ import annotations

from synthmotion.motion.types import GenerationMetadata


def test_roundtrip_preserves_every_field(metadata: GenerationMetadata) -> None:
    assert GenerationMetadata.from_dict(metadata.to_dict()) == metadata


def test_duration_derives_from_frames_and_fps(metadata: GenerationMetadata) -> None:
    assert metadata.duration_seconds == metadata.num_frames / metadata.fps


def test_with_extra_merges_without_mutating(metadata: GenerationMetadata) -> None:
    tagged = metadata.with_extra(avatar_id="av_001", renderer="replicator-0.1")
    assert tagged.extra == {"avatar_id": "av_001", "renderer": "replicator-0.1"}
    assert metadata.extra == {}
    assert tagged.prompt == metadata.prompt


def test_unknown_extra_keys_survive_a_roundtrip(metadata: GenerationMetadata) -> None:
    # Later stages add keys under `extra`; older readers must not lose them.
    tagged = metadata.with_extra(scene={"lighting": "studio"}, camera_count=4)
    assert GenerationMetadata.from_dict(tagged.to_dict()).extra == tagged.extra


def test_optional_fields_default_to_none() -> None:
    minimal = GenerationMetadata(
        prompt="p", generator="g", model_name="m", fps=30.0, num_frames=10, skeleton_name="s"
    )
    assert minimal.seed is None
    assert minimal.cfg_weights is None
    assert minimal.created_at  # stamped automatically
    assert GenerationMetadata.from_dict(minimal.to_dict()) == minimal
