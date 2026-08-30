"""Kinematic signals and the MotionValidator, on motions with known properties."""

from __future__ import annotations

import numpy as np
import pytest

from synthmotion.errors import ValidationError
from synthmotion.motion.skeleton import SkeletonDefinition
from synthmotion.semantics import (
    ActionCatalog,
    ActionDefinition,
    AttributeAxis,
    Expectation,
    MotionPhase,
    SemanticMotionSpec,
    Severity,
)
from synthmotion.validation import (
    Finding,
    MotionValidator,
    Verdict,
    compute_series,
    compute_signals,
    decide_verdict,
    evaluate,
    resolve_anatomy,
)

from ..conftest import humanoid_motion

FPS = 30.0
FRAMES = 60


# ------------------------------------------------------------- anatomy ------


def test_anatomy_resolves_joints_from_the_hierarchy(humanoid: SkeletonDefinition) -> None:
    anatomy = resolve_anatomy(humanoid_motion(humanoid))
    names = humanoid.joint_names
    assert names[anatomy.left_ankle] == "LeftAnkle"
    assert names[anatomy.left_knee] == "LeftKnee"
    assert names[anatomy.left_hip] == "LeftHip"
    # Chest is the deepest common ancestor of the two wrists.
    assert names[anatomy.chest] == "Chest"
    assert names[anatomy.left_shoulder] == "LeftShoulder"
    assert names[anatomy.head] == "Head"


def test_anatomy_scales_are_pose_invariant(humanoid: SkeletonDefinition) -> None:
    standing = resolve_anatomy(humanoid_motion(humanoid, root_height=0.9))
    squatting = resolve_anatomy(humanoid_motion(humanoid, root_height=0.4))
    # Leg length is a rigid property; a squat must not change it. The tolerance
    # is float32 rounding, far below the ~40% error a pose-dependent measure
    # would produce here.
    assert standing.leg_length_m == pytest.approx(squatting.leg_length_m, rel=1e-3)
    assert standing.stature_m > 1.0


def test_contact_channels_map_to_the_correct_side(humanoid: SkeletonDefinition) -> None:
    anatomy = resolve_anatomy(humanoid_motion(humanoid))
    assert anatomy.contact_channels_left == (0, 1)
    assert anatomy.contact_channels_right == (2, 3)


def test_skeleton_without_feet_is_rejected(motion) -> None:
    # `motion` uses the 5-joint tiny skeleton, which has foot groups; strip them
    # to prove the signals refuse to guess rather than returning nonsense.
    import dataclasses

    bare = dataclasses.replace(motion.skeleton, groups={}, contact_channels=())
    stripped = dataclasses.replace(motion, skeleton=bare, foot_contacts=None)
    with pytest.raises(ValidationError, match="no left/right foot groups"):
        resolve_anatomy(stripped)


# -------------------------------------------------------------- signals -----


def test_standing_still_has_no_travel_and_no_flight(humanoid: SkeletonDefinition) -> None:
    signals = compute_signals(humanoid_motion(humanoid))
    assert signals["travel_m"] == pytest.approx(0.0, abs=1e-5)
    assert signals["flight_time_s"] == 0.0
    assert signals["contact_fraction"] == 1.0
    assert signals["root_height_ratio_min"] == pytest.approx(1.0, abs=0.05)


def test_squat_depth_is_measured_as_a_leg_length_ratio(humanoid: SkeletonDefinition) -> None:
    # Pelvis dips from 0.9 m to 0.45 m; leg length is 0.9, so the ratio halves.
    height = np.concatenate([np.full(20, 0.9), np.full(20, 0.45), np.full(20, 0.9)])
    signals = compute_signals(humanoid_motion(humanoid, root_height=height))
    assert signals["root_height_ratio_min"] == pytest.approx(0.49, abs=0.02)
    assert signals["root_height_ratio_max"] == pytest.approx(0.98, abs=0.02)
    assert signals["root_height_ratio_range"] == pytest.approx(0.49, abs=0.02)


def test_knee_flexion_decreases_as_the_pelvis_drops(humanoid: SkeletonDefinition) -> None:
    tall = compute_signals(humanoid_motion(humanoid, root_height=0.9))
    low = compute_signals(humanoid_motion(humanoid, root_height=0.45))
    assert low["knee_flexion_min_deg"] < tall["knee_flexion_min_deg"]


def test_flight_phase_is_detected_when_both_feet_leave_the_ground(
    humanoid: SkeletonDefinition,
) -> None:
    lift = np.zeros(FRAMES, dtype=np.float32)
    lift[25:40] = 0.25  # 15 frames airborne at 30 fps = 0.5 s
    signals = compute_signals(humanoid_motion(humanoid, foot_lift=lift))
    assert signals["flight_time_s"] == pytest.approx(0.5, abs=1e-6)
    assert signals["apex_clearance_m"] == pytest.approx(0.25, abs=0.01)
    assert signals["airborne_fraction"] == pytest.approx(15 / FRAMES, abs=1e-6)


def test_a_tiny_foot_lift_is_not_a_flight_phase(humanoid: SkeletonDefinition) -> None:
    # Below the clearance threshold: contact labels alone would call this a jump.
    lift = np.zeros(FRAMES, dtype=np.float32)
    lift[25:40] = 0.01
    assert compute_signals(humanoid_motion(humanoid, foot_lift=lift))["flight_time_s"] == 0.0


def test_speed_is_duration_invariant(humanoid: SkeletonDefinition) -> None:
    # Same 1 m/s in both clips; the measured speed must not depend on length.
    short = humanoid_motion(humanoid, num_frames=30, forward=np.linspace(0, 1.0, 30))
    long = humanoid_motion(humanoid, num_frames=90, forward=np.linspace(0, 3.0, 90))
    assert compute_signals(short)["mean_speed_mps"] == pytest.approx(
        compute_signals(long)["mean_speed_mps"], rel=0.05
    )


def test_travel_measures_net_displacement(humanoid: SkeletonDefinition) -> None:
    signals = compute_signals(humanoid_motion(humanoid, forward=np.linspace(0, 4.0, FRAMES)))
    assert signals["travel_m"] == pytest.approx(4.0, abs=0.05)


def test_hand_height_ratio_tracks_raised_arms(humanoid: SkeletonDefinition) -> None:
    low = compute_signals(humanoid_motion(humanoid, hand_height=0.6))
    high = compute_signals(humanoid_motion(humanoid, hand_height=2.0))
    assert high["hand_height_ratio_max"] > 1.0 > low["hand_height_ratio_max"]


def test_start_and_end_signals_capture_direction(humanoid: SkeletonDefinition) -> None:
    rising = np.linspace(0.4, 0.9, FRAMES)
    signals = compute_signals(humanoid_motion(humanoid, root_height=rising))
    assert signals["root_height_ratio_gain"] > 0.4
    assert signals["root_height_ratio_start"] < signals["root_height_ratio_end"]


def test_window_restricts_measurement_to_a_phase(humanoid: SkeletonDefinition) -> None:
    # A jump in the second half only. Measured over the first half it is absent.
    lift = np.zeros(FRAMES, dtype=np.float32)
    lift[40:55] = 0.3
    motion = humanoid_motion(humanoid, foot_lift=lift)
    assert compute_signals(motion, window=(0, 30))["flight_time_s"] == 0.0
    assert compute_signals(motion, window=(30, FRAMES))["flight_time_s"] > 0.4


def test_series_lengths_match_the_clip(humanoid: SkeletonDefinition) -> None:
    motion = humanoid_motion(humanoid)
    series = compute_series(motion)
    for values in series.to_dict().values():
        assert len(values) == motion.num_frames


# ------------------------------------------------------------ evaluation ----


def _signals(**values: float) -> dict[str, float]:
    return dict(values)


def test_evaluate_passes_within_bounds() -> None:
    finding = evaluate(Expectation("x", minimum=1, maximum=3), _signals(x=2.0))
    assert finding.ok and finding.measured == 2.0


@pytest.mark.parametrize("value", [0.5, 3.5])
def test_evaluate_fails_outside_bounds(value: float) -> None:
    assert not evaluate(Expectation("x", minimum=1, maximum=3), _signals(x=value)).ok


def test_missing_signal_is_reported_not_silently_passed() -> None:
    finding = evaluate(Expectation("nope", minimum=1), _signals(x=1.0))
    assert not finding.ok
    assert finding.unmeasurable
    assert "could not be measured" in finding.describe()


def test_verdict_pass_when_everything_holds() -> None:
    assert decide_verdict([Finding("x", "d", Severity.ERROR, ok=True, measured=1.0)]) is Verdict.PASS


def test_verdict_fail_on_a_measured_error() -> None:
    findings = [Finding("x", "d", Severity.ERROR, ok=False, measured=9.0)]
    assert decide_verdict(findings) is Verdict.FAIL


def test_verdict_suspect_on_warnings_only() -> None:
    findings = [Finding("x", "d", Severity.WARNING, ok=False, measured=9.0)]
    assert decide_verdict(findings) is Verdict.SUSPECT


def test_unmeasurable_error_downgrades_to_suspect_not_fail() -> None:
    # We cannot claim the motion is wrong if we could not measure it.
    findings = [Finding("x", "d", Severity.ERROR, ok=False, measured=None)]
    assert decide_verdict(findings) is Verdict.SUSPECT


# ------------------------------------------------------------- validator ----

JUMP = ActionDefinition(
    key="jump",
    family="jump",
    summary="A jump.",
    template="A person jumps{arms}.",
    axes=(AttributeAxis(name="arms", phrases={"natural": ""}, default="natural"),),
    expectations=(Expectation("flight_time_s", minimum=0.08, describes="flight phase"),),
)
SQUAT = ActionDefinition(
    key="squat",
    family="lower_body",
    summary="A squat.",
    template="A person squats{arms}.",
    axes=(AttributeAxis(name="arms", phrases={"natural": ""}, default="natural"),),
    expectations=(Expectation("root_height_ratio_min", maximum=0.7, describes="squat depth"),),
)
CATALOG = ActionCatalog((JUMP, SQUAT))


def test_validator_passes_a_matching_motion(humanoid: SkeletonDefinition) -> None:
    lift = np.zeros(FRAMES, dtype=np.float32)
    lift[20:40] = 0.3
    spec = SemanticMotionSpec(phases=(MotionPhase("jump", duration_seconds=2.0),))
    report = MotionValidator(CATALOG).validate(humanoid_motion(humanoid, foot_lift=lift), spec)
    assert report.verdict is Verdict.PASS


def test_validator_catches_a_missing_jump(humanoid: SkeletonDefinition) -> None:
    """The reported real-world failure: a jump prompt that produced no jump."""
    squat_only = np.concatenate([np.full(20, 0.9), np.full(20, 0.45), np.full(20, 0.9)])
    spec = SemanticMotionSpec(phases=(MotionPhase("jump", duration_seconds=2.0),))
    report = MotionValidator(CATALOG).validate(humanoid_motion(humanoid, root_height=squat_only), spec)
    assert report.verdict is Verdict.FAIL
    failure = next(f for f in report.errors if f.signal == "flight_time_s")
    assert failure.measured == 0.0
    assert "flight phase" in failure.describe()


def test_each_phase_is_checked_in_its_own_window(humanoid: SkeletonDefinition) -> None:
    """A squat then a jump: both must be found where they were requested."""
    height = np.concatenate([np.full(30, 0.45), np.full(30, 0.9)])
    lift = np.zeros(FRAMES, dtype=np.float32)
    lift[35:50] = 0.3
    spec = SemanticMotionSpec(
        phases=(
            MotionPhase("squat", duration_seconds=1.0),
            MotionPhase("jump", duration_seconds=1.0),
        )
    )
    motion = humanoid_motion(humanoid, root_height=height, foot_lift=lift)
    report = MotionValidator(CATALOG).validate(motion, spec)
    assert report.verdict is Verdict.PASS
    assert [p.action for p in report.phases] == ["squat", "jump"]
    assert report.phases[0].start_frame == 0 and report.phases[0].end_frame == 30
    assert report.phases[1].start_frame == 30


def test_right_actions_in_the_wrong_order_are_caught(humanoid: SkeletonDefinition) -> None:
    """Both halves present, but swapped: a whole-clip check would pass this."""
    height = np.concatenate([np.full(30, 0.9), np.full(30, 0.45)])
    lift = np.zeros(FRAMES, dtype=np.float32)
    lift[8:22] = 0.3  # jump happens in the SQUAT phase
    spec = SemanticMotionSpec(
        phases=(
            MotionPhase("squat", duration_seconds=1.0),
            MotionPhase("jump", duration_seconds=1.0),
        )
    )
    motion = humanoid_motion(humanoid, root_height=height, foot_lift=lift)
    report = MotionValidator(CATALOG).validate(motion, spec)
    assert report.verdict is Verdict.FAIL
    assert {f.phase_action for f in report.errors} == {"squat", "jump"}


def test_spec_is_recovered_from_metadata_when_not_supplied(humanoid: SkeletonDefinition) -> None:
    spec = SemanticMotionSpec(phases=(MotionPhase("squat", duration_seconds=2.0),))
    motion = humanoid_motion(humanoid, root_height=0.45, spec=spec)
    report = MotionValidator(CATALOG).validate(motion)
    assert report.spec_id == spec.spec_id
    assert report.phases


def test_without_a_spec_only_quality_checks_run(humanoid: SkeletonDefinition) -> None:
    report = MotionValidator(CATALOG).validate(humanoid_motion(humanoid))
    assert not report.phases
    assert report.quality
    assert any("only physical quality checks" in note for note in report.notes)


def test_unknown_action_is_noted_not_fatal(humanoid: SkeletonDefinition) -> None:
    spec = SemanticMotionSpec(phases=(MotionPhase("moonwalk", duration_seconds=2.0),))
    report = MotionValidator(CATALOG).validate(humanoid_motion(humanoid), spec)
    assert any("not in the catalog" in note for note in report.notes)


def test_report_roundtrips_through_dict(humanoid: SkeletonDefinition) -> None:
    from synthmotion.validation.report import ValidationReport

    spec = SemanticMotionSpec(phases=(MotionPhase("squat", duration_seconds=2.0),))
    report = MotionValidator(CATALOG).validate(humanoid_motion(humanoid, root_height=0.45), spec)
    restored = ValidationReport.from_dict(report.to_dict())
    assert restored.verdict is report.verdict
    assert len(restored.phases) == len(report.phases)
    assert restored.summary() == report.summary()
