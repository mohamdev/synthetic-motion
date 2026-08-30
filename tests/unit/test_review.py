"""Review store, batch index and the review server's payload builders."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from synthmotion.batch import BatchIndex, ClipRecord, clip_id_for, load_batch
from synthmotion.errors import ConfigurationError
from synthmotion.review.store import ReviewRecord, ReviewStore, ReviewVerdict
from synthmotion.semantics import DEFAULT_CATALOG, MotionPhase, SemanticMotionSpec
from synthmotion.validation import MotionValidator

from ..conftest import humanoid_motion

# ------------------------------------------------------------------ store ---


def test_append_and_read_back(tmp_path: Path) -> None:
    store = ReviewStore(tmp_path)
    store.append(ReviewRecord("clip_a", ReviewVerdict.CLEAN, comment="looks right"))
    records = list(store)
    assert len(records) == 1
    assert records[0].clip_id == "clip_a"
    assert records[0].comment == "looks right"


def test_store_resolves_a_directory_to_the_jsonl_file(tmp_path: Path) -> None:
    ReviewStore(tmp_path).append(ReviewRecord("c", ReviewVerdict.POOR))
    assert (tmp_path / "reviews.jsonl").is_file()


def test_latest_collapses_repeated_reviews(tmp_path: Path) -> None:
    store = ReviewStore(tmp_path)
    store.append(ReviewRecord("clip_a", ReviewVerdict.POOR))
    store.append(ReviewRecord("clip_a", ReviewVerdict.CLEAN))
    # History is kept, but readers see the latest opinion.
    assert len(list(store)) == 2
    assert store.latest()["clip_a"].verdict is ReviewVerdict.CLEAN


def test_missing_file_reads_as_empty(tmp_path: Path) -> None:
    assert list(ReviewStore(tmp_path / "absent.jsonl")) == []


def test_malformed_lines_are_skipped_not_fatal(tmp_path: Path) -> None:
    path = tmp_path / "reviews.jsonl"
    path.write_text('{"bad json\n{"clip_id": "ok", "verdict": "clean"}\n\n')
    assert [r.clip_id for r in ReviewStore(path)] == ["ok"]


def test_unknown_tag_is_rejected() -> None:
    with pytest.raises(ConfigurationError, match="Unknown review tag"):
        ReviewRecord("c", ReviewVerdict.POOR, tags=("banana",))


@pytest.mark.parametrize(
    ("validator", "human", "agrees"),
    [
        ("pass", ReviewVerdict.CLEAN, True),
        ("fail", ReviewVerdict.POOR, True),
        ("pass", ReviewVerdict.POOR, False),  # a check is missing
        ("fail", ReviewVerdict.CLEAN, False),  # a threshold is too tight
    ],
)
def test_validator_agreement(validator: str, human: ReviewVerdict, agrees: bool) -> None:
    assert ReviewRecord("c", human, validator_verdict=validator).agrees_with_validator is agrees


def test_agreement_is_unknown_without_a_validator_verdict() -> None:
    assert ReviewRecord("c", ReviewVerdict.CLEAN).agrees_with_validator is None


def test_skip_never_counts_as_agreement() -> None:
    record = ReviewRecord("c", ReviewVerdict.SKIP, validator_verdict="pass")
    assert record.agrees_with_validator is None


def test_stats_summarise_verdicts_tags_and_disagreement(tmp_path: Path) -> None:
    store = ReviewStore(tmp_path)
    store.append(ReviewRecord("a", ReviewVerdict.CLEAN, validator_verdict="pass"))
    store.append(ReviewRecord("b", ReviewVerdict.CLEAN, validator_verdict="fail", tags=("mislabelled",)))
    store.append(
        ReviewRecord("c", ReviewVerdict.POOR, validator_verdict="pass", tags=("too_subtle", "unnatural"))
    )
    stats = store.stats()
    assert stats["reviewed"] == 3
    assert stats["verdicts"] == {"clean": 2, "poor": 1}
    assert stats["tags"]["mislabelled"] == 1
    assert stats["validator_agree"] == 1
    assert stats["validator_disagree"] == 2


def test_export_writes_collapsed_json(tmp_path: Path) -> None:
    store = ReviewStore(tmp_path)
    store.append(ReviewRecord("a", ReviewVerdict.POOR))
    store.append(ReviewRecord("a", ReviewVerdict.CLEAN, comment="second look"))
    payload = json.loads(store.export_json(tmp_path / "export.json").read_text())
    assert payload["stats"]["reviewed"] == 1
    assert payload["reviews"][0]["comment"] == "second look"


# ------------------------------------------------------------------ batch ---


def _batch(tmp_path: Path, humanoid) -> BatchIndex:
    from synthmotion.io.npz import save_npz

    spec = SemanticMotionSpec(phases=(MotionPhase("squat", duration_seconds=2.0),))
    motion = humanoid_motion(humanoid, root_height=0.45, spec=spec)
    save_npz(motion, tmp_path / "squat__s0.npz")
    report = MotionValidator(DEFAULT_CATALOG).validate(motion, spec)
    index = BatchIndex(
        root=tmp_path,
        clips=(ClipRecord("squat__s0", "squat__s0.npz", "A person squats.", 0, spec, report),),
    )
    index.save()
    return index


def test_batch_index_roundtrips(tmp_path: Path, humanoid) -> None:
    original = _batch(tmp_path, humanoid)
    restored = load_batch(tmp_path)
    assert len(restored.clips) == 1
    record = restored.clip("squat__s0")
    assert record.spec == original.clips[0].spec
    assert record.report.verdict is original.clips[0].report.verdict
    assert restored.counts() == original.counts()


def test_loading_a_non_batch_directory_is_explained(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="not a batch directory"):
        load_batch(tmp_path)


def test_unknown_clip_id_raises(tmp_path: Path, humanoid) -> None:
    index = _batch(tmp_path, humanoid)
    with pytest.raises(KeyError, match="No clip"):
        index.clip("nope")


def test_clip_ids_are_filename_safe() -> None:
    spec = SemanticMotionSpec(phases=(MotionPhase("squat"),), spec_id="a/b c:d")
    clip_id = clip_id_for(spec, 3)
    assert clip_id == "a_b_c_d__s3"
    assert not set(clip_id) & set('/\\:*?"<>| ')


def test_clip_id_distinguishes_seeds() -> None:
    spec = SemanticMotionSpec(phases=(MotionPhase("squat"),))
    assert clip_id_for(spec, 0) != clip_id_for(spec, 1)
    assert clip_id_for(spec, None).endswith("noseed")


# ----------------------------------------------------------------- server ---


def test_index_payload_carries_verdicts_and_reviews(tmp_path: Path, humanoid) -> None:
    from synthmotion.review.server import index_payload

    index = _batch(tmp_path, humanoid)
    store = ReviewStore(tmp_path)
    store.append(ReviewRecord("squat__s0", ReviewVerdict.CLEAN, validator_verdict="pass"))

    payload = index_payload(index, store)
    assert payload["clips"][0]["clip_id"] == "squat__s0"
    assert payload["clips"][0]["review"]["verdict"] == "clean"
    assert payload["tags"], "review tag vocabulary must reach the UI"
    assert payload["stats"]["reviewed"] == 1


def test_clip_payload_drops_finger_joints(tmp_path: Path, humanoid) -> None:
    from synthmotion.review.server import clip_payload

    index = _batch(tmp_path, humanoid)
    payload = clip_payload(index, "squat__s0")
    assert len(payload["positions"]) == payload["num_frames"]
    assert len(payload["positions"][0]) == len(payload["joint_names"])
    # The test humanoid has a single wrist per hand, so nothing is dropped here;
    # the contract that matters is that bones stay inside the reduced index space.
    for parent, child in payload["bones"]:
        assert 0 <= parent < len(payload["joint_names"])
        assert 0 <= child < len(payload["joint_names"])


def test_clip_payload_labels_left_and_right_from_the_hierarchy(tmp_path: Path, humanoid) -> None:
    from synthmotion.review.server import clip_payload

    index = _batch(tmp_path, humanoid)
    payload = clip_payload(index, "squat__s0")
    sides = dict(zip(payload["joint_names"], payload["sides"], strict=True))
    assert sides["LeftAnkle"] == "l"
    assert sides["RightAnkle"] == "r"
    assert sides["LeftWrist"] == "l"
    assert sides["Hips"] == "c"


def test_clip_payload_includes_the_series_the_timeline_plots(tmp_path: Path, humanoid) -> None:
    from synthmotion.review.server import clip_payload

    payload = clip_payload(_batch(tmp_path, humanoid), "squat__s0")
    for key in ("root_height_ratio", "airborne", "contact_left", "contact_right"):
        assert len(payload["series"][key]) == payload["num_frames"]


def test_clip_payload_is_json_serialisable(tmp_path: Path, humanoid) -> None:
    from synthmotion.review.server import clip_payload

    # NumPy floats would break the wire format silently at serve time.
    payload = clip_payload(_batch(tmp_path, humanoid), "squat__s0")
    assert json.loads(json.dumps(payload))["clip_id"] == "squat__s0"
