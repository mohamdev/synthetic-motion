"""End-to-end Kimodo tests. Opt-in: needs the checkpoint and a GPU.

Run with::

    pytest -m integration -v

Two tiers, see tests/integration/README.md:
  * ``stub_generator`` -- real checkpoint, real diffusion, stub text encoder.
    Validates the pipeline. Says nothing about prompt following.
  * ``real_generator`` -- adds the gated LLM2Vec/Llama text encoder. Skipped
    when access has not been granted.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from synthmotion.config import KimodoConfig
from synthmotion.io.npz import load_npz, save_npz
from synthmotion.motion.skeleton import GROUP_HEAD, GROUP_LEFT_FOOT
from synthmotion.motion.types import MotionGenerationRequest, MotionSequence
from synthmotion.pins import KIMODO_CHECKPOINT_REPO, KIMODO_GIT_REV

pytestmark = pytest.mark.integration

# Enough denoising to produce coherent motion, few enough to keep the suite quick.
TEST_DIFFUSION_STEPS = 16
TEST_DURATION = 2.0

SMOKE_PROMPTS = (
    "A person walks forward at a normal pace.",
    "A person performs a deep squat with both arms extended forward.",
    "A person jumps vertically and lands on both feet.",
)


@pytest.fixture(scope="module")
def stub_generator() -> Iterator[object]:
    from synthmotion.generators.kimodo import KimodoMotionGenerator

    generator = KimodoMotionGenerator(
        KimodoConfig(diffusion_steps=TEST_DIFFUSION_STEPS, allow_stub_text_encoder=True)
    )
    generator.load()
    yield generator
    generator.close()


@pytest.fixture(scope="module")
def real_generator() -> Iterator[object]:
    from synthmotion.generators.kimodo import KimodoMotionGenerator
    from synthmotion.preflight import Status, check_text_encoder_access

    access = check_text_encoder_access()
    if access.status is Status.FAIL:
        pytest.skip(f"gated text encoder unavailable: {access.detail}")

    generator = KimodoMotionGenerator(KimodoConfig(diffusion_steps=TEST_DIFFUSION_STEPS))
    generator.load()
    yield generator
    generator.close()


def _first_in_group(motion: MotionSequence, group: str) -> int | None:
    """First joint index in a semantic group, or None if the skeleton lacks it."""
    indices = motion.skeleton.group(group)
    return indices[0] if indices else None


def _chain_length_to_root(motion: MotionSequence, joint: int | None) -> float:
    """Summed bone lengths from ``joint`` up to the root.

    Pose-invariant: bones are rigid, so this measures the skeleton's size rather
    than how it happens to be posed in this clip.
    """
    if joint is None:
        return 0.0
    total, index = 0.0, joint
    while motion.skeleton.parents[index] >= 0:
        parent = motion.skeleton.parents[index]
        segment = motion.joints_3d[:, index] - motion.joints_3d[:, parent]
        total += float(np.linalg.norm(segment, axis=-1).mean())
        index = parent
    return total


def _assert_structurally_sound(motion: MotionSequence, expected_frames: int) -> None:
    """Checks that hold for any generated clip, whatever the text encoder."""
    joints = motion.num_joints
    assert motion.num_frames == expected_frames
    assert motion.joints_3d.shape == (expected_frames, joints, 3)
    assert motion.local_rotations.shape == (expected_frames, joints, 3, 3)
    assert motion.global_rotations.shape == (expected_frames, joints, 3, 3)
    assert motion.root_positions.shape == (expected_frames, 3)

    assert motion.foot_contacts is not None
    assert motion.foot_contacts.shape == (expected_frames, len(motion.skeleton.contact_channels))
    assert motion.smooth_root_positions is not None
    assert motion.smooth_root_positions.shape == (expected_frames, 3)
    assert motion.root_heading is not None
    assert motion.root_heading.shape == (expected_frames, 2)

    for name in ("joints_3d", "local_rotations", "global_rotations", "root_positions"):
        array = getattr(motion, name)
        assert array.dtype == np.float32, name
        assert np.isfinite(array).all(), f"{name} contains NaN or Inf"

    # Rotations must be proper rotation matrices, or every downstream consumer
    # (retargeting, BVH, renderer) silently inherits a broken basis.
    rotations = motion.global_rotations.reshape(-1, 3, 3)
    identity = rotations @ np.transpose(rotations, (0, 2, 1))
    assert np.abs(identity - np.eye(3)).max() < 1e-3
    assert np.abs(np.linalg.det(rotations) - 1.0).max() < 1e-3

    # Bones are rigid: length must not drift across the clip.
    bones = np.asarray(motion.skeleton.bones())
    segments = motion.joints_3d[:, bones[:, 1]] - motion.joints_3d[:, bones[:, 0]]
    lengths = np.linalg.norm(segments, axis=-1)
    assert (lengths.std(axis=0) / (lengths.mean(axis=0) + 1e-9)).max() < 1e-3

    # A human-scaled figure, measured pose-invariantly. Bounding-box height is
    # NOT a scale check: a deep squat legitimately compresses it to 0.85 m and a
    # jump stretches it to 1.82 m. Summed bone lengths along the root-to-ankle
    # and root-to-head chains are rigid, so they measure the skeleton itself.
    stature = _chain_length_to_root(motion, _first_in_group(motion, GROUP_LEFT_FOOT))
    head = _first_in_group(motion, GROUP_HEAD)
    if head is not None:
        stature += _chain_length_to_root(motion, head)
    assert 1.2 < stature < 2.1, f"implausible skeleton scale {stature:.2f} m"

    # Standing on the ground plane, not through it.
    up = "xyz".index(motion.up_axis)
    assert motion.joints_3d[:, :, up].min() > -0.15


def test_expected_checkpoint_and_skeleton(stub_generator: object) -> None:
    assert stub_generator.fps == 30.0  # type: ignore[attr-defined]
    skeleton = stub_generator.skeleton  # type: ignore[attr-defined]
    # Kimodo works internally on somaskel30 but emits somaskel77 since 2026-03-19.
    assert skeleton.name == "somaskel77"
    assert skeleton.num_joints == 77
    assert skeleton.contact_channels == (
        "LeftFoot",
        "LeftToeBase",
        "LeftToeEnd",
        "RightFoot",
        "RightToeBase",
        "RightToeEnd",
    )


def test_adapter_matches_upstream_skeleton_exactly() -> None:
    """Our SkeletonDefinition must be a faithful view of Kimodo's own object."""
    from kimodo.skeleton import SOMASkeleton77

    from synthmotion.generators.kimodo_skeleton import skeleton_definition_from_kimodo

    upstream = SOMASkeleton77()
    definition = skeleton_definition_from_kimodo(upstream)
    assert list(definition.joint_names) == list(upstream.bone_order_names)
    assert list(definition.parents) == upstream.joint_parents.tolist()
    assert definition.root_index == upstream.root_idx
    assert list(definition.group("feet")) == list(upstream.foot_joint_idx)


def test_stub_generation_is_structurally_sound(stub_generator: object) -> None:
    request = MotionGenerationRequest(prompt=SMOKE_PROMPTS[0], duration_seconds=TEST_DURATION, seed=42)
    motion = stub_generator.generate(request)  # type: ignore[attr-defined]
    _assert_structurally_sound(motion, expected_frames=int(TEST_DURATION * 30))
    assert motion.metadata.extra["stub_text_encoder"] is True


def test_metadata_records_full_provenance(stub_generator: object) -> None:
    motion = stub_generator.generate(  # type: ignore[attr-defined]
        MotionGenerationRequest(prompt=SMOKE_PROMPTS[1], duration_seconds=TEST_DURATION, seed=7)
    )
    meta = motion.metadata
    assert meta.prompt == SMOKE_PROMPTS[1]
    assert meta.seed == 7
    assert meta.generator == "kimodo"
    assert meta.model_repo_id == KIMODO_CHECKPOINT_REPO
    assert meta.model_revision and len(meta.model_revision) == 40
    assert meta.kimodo_git_rev == KIMODO_GIT_REV
    assert meta.diffusion_steps == TEST_DIFFUSION_STEPS
    assert meta.cfg_type == "separated"
    assert meta.cfg_weights == (2.0, 2.0)
    assert meta.fps == 30.0
    assert meta.skeleton_name == "somaskel77"
    assert meta.created_at


def test_model_is_loaded_once_and_reused(stub_generator: object) -> None:
    """The whole point of the generator object: no reload per prompt."""
    assert stub_generator.is_loaded  # type: ignore[attr-defined]
    model_identity = id(stub_generator._model)  # type: ignore[attr-defined]
    for prompt in SMOKE_PROMPTS:
        motion = stub_generator.generate(  # type: ignore[attr-defined]
            MotionGenerationRequest(prompt=prompt, duration_seconds=TEST_DURATION, seed=1)
        )
        assert motion.num_frames == int(TEST_DURATION * 30)
    assert id(stub_generator._model) == model_identity  # type: ignore[attr-defined]


def test_same_seed_reproduces_the_same_motion(stub_generator: object) -> None:
    request = MotionGenerationRequest(prompt=SMOKE_PROMPTS[0], duration_seconds=1.0, seed=123)
    first = stub_generator.generate(request)  # type: ignore[attr-defined]
    second = stub_generator.generate(request)  # type: ignore[attr-defined]
    np.testing.assert_allclose(first.joints_3d, second.joints_3d, atol=1e-5)


def test_num_samples_returns_distinct_motions(stub_generator: object) -> None:
    motions = stub_generator.generate_many(  # type: ignore[attr-defined]
        MotionGenerationRequest(prompt=SMOKE_PROMPTS[2], duration_seconds=1.0, seed=5, num_samples=2)
    )
    assert len(motions) == 2
    assert not np.allclose(motions[0].joints_3d, motions[1].joints_3d)


def test_npz_roundtrip_after_real_generation(stub_generator: object, tmp_path: Path) -> None:
    motion = stub_generator.generate(  # type: ignore[attr-defined]
        MotionGenerationRequest(prompt=SMOKE_PROMPTS[0], duration_seconds=1.0, seed=3)
    )
    restored = load_npz(save_npz(motion, tmp_path / "clip.npz"))
    np.testing.assert_array_equal(restored.joints_3d, motion.joints_3d)
    assert restored.metadata == motion.metadata
    assert restored.skeleton == motion.skeleton


def test_generated_npz_loads_in_kimodos_own_tooling(stub_generator: object, tmp_path: Path) -> None:
    """Our NPZ must stay openable in the official demo for cross-checking."""
    from kimodo.exports.motion_formats import infer_npz_kind
    from kimodo.exports.motion_io import load_kimodo_npz

    motion = stub_generator.generate(  # type: ignore[attr-defined]
        MotionGenerationRequest(prompt=SMOKE_PROMPTS[0], duration_seconds=1.0, seed=3)
    )
    path = save_npz(motion, tmp_path / "clip.npz")
    assert infer_npz_kind(str(path)) == "kimodo"
    raw = load_kimodo_npz(str(path))
    assert raw["posed_joints"].shape == motion.joints_3d.shape


def test_bvh_export(stub_generator: object, tmp_path: Path) -> None:
    from synthmotion.io.bvh import save_bvh

    motion = stub_generator.generate(  # type: ignore[attr-defined]
        MotionGenerationRequest(prompt=SMOKE_PROMPTS[0], duration_seconds=1.0, seed=3)
    )
    path = save_bvh(motion, tmp_path / "clip.bvh")
    assert path.is_file() and path.stat().st_size > 0
    assert path.read_text().startswith("HIERARCHY")


def test_rerun_logging_produces_a_recording(stub_generator: object, tmp_path: Path) -> None:
    import rerun as rr

    from synthmotion.visualization.rerun_viewer import log_motion

    motion = stub_generator.generate(  # type: ignore[attr-defined]
        MotionGenerationRequest(prompt=SMOKE_PROMPTS[0], duration_seconds=1.0, seed=3)
    )
    path = tmp_path / "clip.rrd"
    rr.init("synthmotion-test", spawn=False)
    rr.save(str(path))
    log_motion(motion)
    rr.disconnect()
    assert path.is_file() and path.stat().st_size > 0


# ---------------------------------------------------------------------------
# Needs the gated text encoder
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prompt", SMOKE_PROMPTS)
def test_real_text_encoder_generation(real_generator: object, prompt: str) -> None:
    motion = real_generator.generate(  # type: ignore[attr-defined]
        MotionGenerationRequest(prompt=prompt, duration_seconds=TEST_DURATION, seed=42)
    )
    _assert_structurally_sound(motion, expected_frames=int(TEST_DURATION * 30))
    assert "stub_text_encoder" not in motion.metadata.extra
    assert motion.metadata.text_encoder == "local"


def test_walking_prompt_moves_the_root(real_generator: object) -> None:
    """A weak but real semantic check: walking forward must translate the root.

    Deliberately loose -- this catches a mis-wired text encoder, not motion
    quality. Judge quality in the Rerun viewer.
    """
    motion = real_generator.generate(  # type: ignore[attr-defined]
        MotionGenerationRequest(
            prompt="A person walks forward at a normal pace.", duration_seconds=4.0, seed=42
        )
    )
    ground_axes = [i for i in range(3) if i != "xyz".index(motion.up_axis)]
    travelled = np.linalg.norm(motion.root_positions[-1, ground_axes] - motion.root_positions[0, ground_axes])
    assert travelled > 0.5, f"walking 4 s moved the root only {travelled:.2f} m"


# ---------------------------------------------------------------------------
# Semantic specs, multi-segment generation and validation, end to end
# ---------------------------------------------------------------------------


def test_multi_segment_generation_records_phase_windows(stub_generator: object) -> None:
    """The validator can only check a phase if the generator says where it landed."""
    from synthmotion.semantics import DEFAULT_CATALOG, MotionPhase, SemanticMotionSpec

    spec = SemanticMotionSpec(
        phases=(
            MotionPhase("squat", duration_seconds=1.5),
            MotionPhase("jump_vertical", duration_seconds=1.5),
        )
    )
    request = spec.to_request(DEFAULT_CATALOG, seed=11)
    motion = stub_generator.generate(request)  # type: ignore[attr-defined]

    assert motion.num_frames == 90
    segments = motion.metadata.extra["segments"]
    assert [s["prompt"] for s in segments] == [s.prompt for s in request.segments]
    assert (segments[0]["start_frame"], segments[0]["end_frame"]) == (0, 45)
    assert (segments[1]["start_frame"], segments[1]["end_frame"]) == (45, 90)


def test_validator_runs_over_a_real_clip(stub_generator: object) -> None:
    """Plumbing check: signals compute and every phase is reported.

    The stub text encoder means the motion is arbitrary, so this asserts the
    validator *ran* over the real 77-joint skeleton, not that the clip is good.
    """
    from synthmotion.semantics import DEFAULT_CATALOG, MotionPhase, SemanticMotionSpec
    from synthmotion.validation import MotionValidator

    spec = SemanticMotionSpec(
        phases=(
            MotionPhase("idle_stand", duration_seconds=1.0),
            MotionPhase("squat", {"depth": "deep"}, duration_seconds=1.5),
        )
    )
    motion = stub_generator.generate(spec.to_request(DEFAULT_CATALOG, seed=3))  # type: ignore[attr-defined]
    report = MotionValidator(DEFAULT_CATALOG).validate(motion, spec)

    assert [p.action for p in report.phases] == ["idle_stand", "squat"]
    assert report.phases[0].end_frame == report.phases[1].start_frame == 30
    assert not report.notes, f"unexpected validation notes: {report.notes}"
    # Scale signals must be physically sane on the real skeleton.
    assert 1.2 < report.clip_signals["stature_m"] < 2.1
    assert 0.6 < report.clip_signals["leg_length_m"] < 1.4
    for phase in report.phases:
        assert phase.findings, f"{phase.action} produced no findings"
        assert all(f.measured is not None for f in phase.findings), (
            f"{phase.action}: some expectations reference signals that are never computed: "
            f"{[f.signal for f in phase.findings if f.measured is None]}"
        )


def test_every_catalog_expectation_names_a_real_signal(stub_generator: object) -> None:
    """A typo in a signal name would make an expectation silently unmeasurable.

    Computed once against a real clip, which is the only place the full signal
    set exists.
    """
    from synthmotion.semantics import DEFAULT_CATALOG
    from synthmotion.semantics.corpus import attribute_combinations
    from synthmotion.validation.signals import compute_signals
    from synthmotion.validation.validator import QUALITY_CHECKS

    motion = stub_generator.generate(  # type: ignore[attr-defined]
        MotionGenerationRequest(prompt=SMOKE_PROMPTS[0], duration_seconds=3.0, seed=1)
    )
    available = set(compute_signals(motion))

    missing: dict[str, set[str]] = {}
    for action in DEFAULT_CATALOG:
        for attributes in attribute_combinations(action):
            for expectation in action.expectations_for(attributes):
                if expectation.signal not in available:
                    missing.setdefault(action.key, set()).add(expectation.signal)
    for check in QUALITY_CHECKS:
        if check.signal not in available:
            missing.setdefault("<quality>", set()).add(check.signal)

    assert not missing, f"expectations reference unknown signals: {missing}"
