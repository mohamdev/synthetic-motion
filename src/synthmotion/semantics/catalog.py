"""The action catalog: the vocabulary of human motion we generate and check.

Data, not logic. Adding an action means adding an entry here.

Two conventions make the expectations portable across body sizes and clip
lengths, and both matter more than they look:

* **Heights are ratios, not metres.** ``root_height_ratio`` is pelvis height
  divided by leg length, so "deep squat" is ``<= 0.55`` for any skeleton rather
  than a number tuned to a 1.72 m figure.
* **Motion is rates, not totals.** ``mean_speed_mps`` rather than displacement,
  so a bound holds whether the phase is 2 s or 6 s.

Thresholds were sanity-checked against measured baselines from a real walk,
deep squat and vertical jump, which is enough to rule out bounds that separate
nothing (a normal walk's arm-swing already exceeds a naive "arm extends"
threshold). They are not fitted to a labelled corpus. They exist to be
corrected: the review tool records where a human disagrees with the validator,
and those disagreements are what should drive the numbers. Treat every constant
here as provisional.
"""

from __future__ import annotations

from .taxonomy import ActionCatalog, ActionDefinition, AttributeAxis, Expectation, Severity

E = Expectation
S = Severity

# ---------------------------------------------------------------------------
# Shared attribute axes
# ---------------------------------------------------------------------------

SPEED = AttributeAxis(
    name="speed",
    phrases={"slow": "slowly ", "normal": "", "fast": "quickly "},
    default="normal",
)
ARMS = AttributeAxis(
    name="arms",
    phrases={
        "natural": "",
        "forward": " with both arms extended forward",
        "overhead": " with both arms raised overhead",
        "crossed": " with arms crossed over the chest",
        "on_hips": " with hands on the hips",
        "at_sides": " with arms hanging at the sides",
    },
    default="natural",
)
DEPTH = AttributeAxis(
    name="depth",
    phrases={"shallow": "shallow ", "parallel": "", "deep": "deep "},
    default="parallel",
)
DIRECTION = AttributeAxis(
    name="direction",
    phrases={
        "forward": "forward",
        "backward": "backward",
        "left": "to the left",
        "right": "to the right",
    },
    default="forward",
)
TURN_SIDE = AttributeAxis(
    name="side",
    phrases={"left": "to the left", "right": "to the right"},
    default="left",
)
BODY_SIDE = AttributeAxis(
    name="side",
    phrases={"left": "left", "right": "right"},
    default="right",
)
AMPLITUDE = AttributeAxis(
    name="amplitude",
    phrases={"small": "slightly ", "moderate": "", "large": "widely "},
    default="moderate",
)

# ---------------------------------------------------------------------------
# Reusable expectation groups
# ---------------------------------------------------------------------------

#: The figure stays upright: pelvis never collapses toward the floor.
UPRIGHT = (E("root_height_ratio_min", minimum=0.72, describes="upright posture", severity=S.WARNING),)

#: The figure stays roughly in place.
STATIONARY = (E("travel_m", maximum=0.8, describes="stays in place"),)

#: At least one foot is on the ground essentially throughout.
GROUNDED = (E("flight_time_s", maximum=0.06, describes="no unexpected airborne phase", severity=S.WARNING),)


def _locomotion(
    key: str,
    summary: str,
    template: str,
    *,
    speed_range: tuple[float, float],
    family: str = "locomotion",
    extra: tuple[Expectation, ...] = (),
    axes: tuple[AttributeAxis, ...] = (SPEED, ARMS),
    conditional: dict[tuple[str, str], tuple[Expectation, ...]] | None = None,
    seconds: float = 4.0,
) -> ActionDefinition:
    """A travelling action, checked by speed rather than displacement."""
    low, high = speed_range
    return ActionDefinition(
        key=key,
        family=family,
        summary=summary,
        template=template,
        axes=axes,
        expectations=(
            # Not travelling at all means the action did not happen: an error.
            # Travelling too fast is the right action performed too vigorously,
            # which is a judgement call for a human: a warning.
            E("mean_speed_mps", minimum=low, describes="travels forward"),
            E("mean_speed_mps", maximum=high, describes="travel speed", severity=S.WARNING),
            E("step_count", minimum=2, describes="alternating steps", severity=S.WARNING),
            *extra,
        ),
        conditional=conditional or {},
        typical_seconds=seconds,
    )


ACTIONS: tuple[ActionDefinition, ...] = (
    # -- locomotion ---------------------------------------------------------
    _locomotion(
        "walk",
        "Walking on level ground.",
        "A person {speed}walks forward at a steady pace{arms}.",
        speed_range=(0.5, 2.2),
        extra=UPRIGHT,
        conditional={
            ("speed", "slow"): (E("mean_speed_mps", maximum=1.1, describes="slow walking pace"),),
            ("speed", "fast"): (E("mean_speed_mps", minimum=1.2, describes="brisk walking pace"),),
        },
    ),
    _locomotion(
        "walk_backward",
        "Walking backwards.",
        "A person {speed}walks backward{arms}.",
        speed_range=(0.3, 1.6),
        extra=UPRIGHT,
    ),
    _locomotion(
        "run",
        "Running, with a flight phase between steps.",
        "A person {speed}runs forward{arms}.",
        speed_range=(2.0, 7.0),
        extra=(
            E("flight_time_s", minimum=0.03, describes="flight phase between steps"),
            *UPRIGHT,
        ),
    ),
    _locomotion(
        "jog",
        "Jogging at an easy pace.",
        "A person jogs forward at an easy pace{arms}.",
        speed_range=(1.6, 4.0),
        axes=(ARMS,),
        extra=UPRIGHT,
    ),
    _locomotion(
        "sidestep",
        "Stepping sideways without turning.",
        "A person {speed}steps sideways {direction}{arms}.",
        speed_range=(0.3, 2.0),
        axes=(SPEED, DIRECTION, ARMS),
        extra=(E("abs_turn_angle_deg", maximum=60, describes="body does not turn"),),
    ),
    _locomotion(
        "crouch_walk",
        "Walking in a crouched posture.",
        "A person walks forward in a low crouch{arms}.",
        speed_range=(0.2, 1.5),
        axes=(ARMS,),
        extra=(E("root_height_ratio_max", maximum=0.88, describes="stays crouched"),),
    ),
    _locomotion(
        "march",
        "Marching with high knees.",
        "A person marches in place lifting the knees high{arms}.",
        speed_range=(0.0, 0.8),
        axes=(ARMS,),
        extra=(E("knee_lift_ratio_max", minimum=0.75, describes="high knee lift", severity=S.WARNING),),
    ),
    _locomotion(
        "tiptoe",
        "Walking quietly on the toes.",
        "A person walks forward quietly on tiptoes{arms}.",
        speed_range=(0.2, 1.5),
        axes=(ARMS,),
        extra=UPRIGHT,
    ),
    ActionDefinition(
        key="turn_in_place",
        family="locomotion",
        summary="Turning on the spot without travelling.",
        template="A person turns {side} in place{arms}.",
        axes=(TURN_SIDE, ARMS),
        expectations=(
            E("abs_turn_angle_deg", minimum=45, describes="turns on the spot"),
            *STATIONARY,
            *UPRIGHT,
        ),
        typical_seconds=3.0,
    ),
    ActionDefinition(
        key="walk_turn",
        family="locomotion",
        summary="Walking while curving to one side.",
        template="A person walks forward and turns {side}{arms}.",
        axes=(TURN_SIDE, ARMS),
        expectations=(
            E("mean_speed_mps", minimum=0.4, maximum=2.2, describes="walking speed"),
            E("abs_turn_angle_deg", minimum=35, describes="turn magnitude"),
        ),
        typical_seconds=4.0,
    ),
    # -- jumps --------------------------------------------------------------
    ActionDefinition(
        key="jump_vertical",
        family="jump",
        summary="A two-footed vertical jump and landing.",
        template="A person {speed}jumps straight up and lands on both feet{arms}.",
        axes=(SPEED, ARMS),
        expectations=(
            E("flight_time_s", minimum=0.08, describes="flight phase"),
            E("apex_clearance_m", minimum=0.04, describes="both feet leave the ground"),
            E("travel_m", maximum=0.9, describes="jump is vertical, not travelling"),
            E("root_height_ratio_min", maximum=0.90, describes="crouch before takeoff", severity=S.WARNING),
            E(
                "apex_clearance_ratio",
                maximum=0.55,
                describes="lands on both feet rather than tucking the knees up",
                severity=S.WARNING,
            ),
        ),
        typical_seconds=3.0,
    ),
    ActionDefinition(
        key="jump_forward",
        family="jump",
        summary="A broad jump forward.",
        template="A person jumps forward as far as possible and lands on both feet{arms}.",
        axes=(ARMS,),
        expectations=(
            E("flight_time_s", minimum=0.08, describes="flight phase"),
            E("apex_clearance_m", minimum=0.04, describes="both feet leave the ground"),
            E("travel_m", minimum=0.5, describes="forward distance covered"),
        ),
        typical_seconds=3.0,
    ),
    ActionDefinition(
        key="jump_squat",
        family="jump",
        summary="A squat driving directly into a jump.",
        template="A person drops into a {depth}squat and immediately jumps up{arms}.",
        axes=(DEPTH, ARMS),
        expectations=(
            # Both halves must be present. The common failure is the model
            # producing only the squat, which the flight check catches.
            E("root_height_ratio_min", maximum=0.72, describes="squat before the jump"),
            E("flight_time_s", minimum=0.08, describes="jump out of the squat"),
            E("apex_clearance_m", minimum=0.04, describes="both feet leave the ground"),
        ),
        conditional={
            ("depth", "deep"): (E("root_height_ratio_min", maximum=0.58, describes="deep squat"),),
        },
        # Candidates, not yet promoted. Measured over 3 seeds, the baseline scored
        # 0/3 and "..., then jumps up into the air" scored 1/3 -- a real gain but
        # noise-level at n=3, so it stays here until a longer run confirms it. The
        # terser second form jumped in 4/4 samples in a standalone A/B, but with a
        # shallower squat: the model appears to trade the two off within one
        # 3 s prompt, which is why the composite `squat -> jump_vertical` is the
        # more reliable way to ask for this. See PROJECT_CONTEXT.md section 7c.
        alt_templates=(
            "A person drops into a {depth}squat, then jumps up into the air{arms}.",
            "A person does a {depth}squat{arms}, then jumps up into the air.",
        ),
        typical_seconds=3.0,
    ),
    ActionDefinition(
        key="hop_one_leg",
        family="jump",
        summary="Hopping repeatedly on a single leg.",
        template="A person hops repeatedly on the {side} leg{arms}.",
        axes=(BODY_SIDE, ARMS),
        expectations=(
            E("flight_time_s", minimum=0.05, describes="hop flight phase"),
            E(
                "single_support_fraction",
                minimum=0.4,
                describes="one foot supports the body",
                severity=S.WARNING,
            ),
        ),
        typical_seconds=3.0,
    ),
    ActionDefinition(
        key="jumping_jack",
        family="jump",
        summary="Star jumps, arms and legs abducting together.",
        template="A person performs jumping jacks, swinging the arms overhead.",
        expectations=(
            E("flight_time_s", minimum=0.04, describes="feet leave the ground"),
            E("hand_height_ratio_max", minimum=0.95, describes="arms reach overhead"),
            E("travel_m", maximum=0.8, describes="stays in place"),
        ),
        typical_seconds=4.0,
    ),
    ActionDefinition(
        key="land",
        family="jump",
        summary="Absorbing a landing from a drop.",
        template="A person lands from a drop and absorbs the impact by bending the knees.",
        expectations=(
            E("root_height_ratio_min", maximum=0.80, describes="knees absorb the landing"),
            E("root_height_ratio_start", minimum=0.85, describes="starts high", severity=S.WARNING),
        ),
        typical_seconds=2.5,
    ),
    # -- lower body ---------------------------------------------------------
    ActionDefinition(
        key="squat",
        family="lower_body",
        summary="A bodyweight squat and return to standing.",
        template="A person {speed}performs a {depth}squat{arms}.",
        axes=(DEPTH, SPEED, ARMS),
        expectations=(
            E("root_height_ratio_min", maximum=0.80, describes="squat depth"),
            E(
                "root_height_ratio_end",
                minimum=0.88,
                describes="returns to standing",
                severity=S.WARNING,
                terminal_only=True,
            ),
            *STATIONARY,
            *GROUNDED,
        ),
        conditional={
            ("depth", "deep"): (
                E("root_height_ratio_min", maximum=0.58, describes="deep squat depth"),
                E("knee_flexion_min_deg", maximum=80, describes="knee bend"),
            ),
            ("depth", "shallow"): (
                E("root_height_ratio_min", minimum=0.62, maximum=0.90, describes="shallow squat depth"),
            ),
        },
        typical_seconds=4.0,
    ),
    ActionDefinition(
        key="lunge",
        family="lower_body",
        summary="A forward lunge onto one leg.",
        template="A person steps forward into a lunge with the {side} leg{arms}.",
        axes=(BODY_SIDE, ARMS),
        expectations=(
            E("root_height_ratio_min", maximum=0.82, describes="lunge depth"),
            E("knee_flexion_min_deg", maximum=110, describes="front knee bend"),
            E("travel_m", maximum=1.2, describes="one step, not walking"),
        ),
        typical_seconds=3.5,
    ),
    ActionDefinition(
        key="sit_to_stand",
        family="lower_body",
        summary="Rising from a seated position to standing.",
        template="A person {speed}stands up from a seated position{arms}.",
        axes=(SPEED, ARMS),
        expectations=(
            E("root_height_ratio_start", maximum=0.72, describes="starts seated"),
            E("root_height_ratio_end", minimum=0.85, describes="ends standing"),
            E("root_height_ratio_gain", minimum=0.18, describes="net rise"),
        ),
        typical_seconds=4.0,
    ),
    ActionDefinition(
        key="stand_to_sit",
        family="lower_body",
        summary="Lowering from standing to seated.",
        template="A person {speed}sits down{arms}.",
        axes=(SPEED, ARMS),
        expectations=(
            E("root_height_ratio_start", minimum=0.85, describes="starts standing"),
            E("root_height_ratio_end", maximum=0.75, describes="ends seated"),
            E("root_height_ratio_gain", maximum=-0.15, describes="net descent"),
        ),
        typical_seconds=4.0,
    ),
    ActionDefinition(
        key="kneel",
        family="lower_body",
        summary="Lowering onto one or both knees.",
        template="A person kneels down on both knees{arms}.",
        axes=(ARMS,),
        expectations=(
            E("root_height_ratio_min", maximum=0.68, describes="lowers to kneeling"),
            *STATIONARY,
        ),
        typical_seconds=4.0,
    ),
    ActionDefinition(
        key="crouch",
        family="lower_body",
        summary="Dropping into a low crouch and holding it.",
        template="A person crouches down low and stays there{arms}.",
        axes=(ARMS,),
        expectations=(
            E("root_height_ratio_min", maximum=0.62, describes="crouch depth"),
            E("root_height_ratio_end", maximum=0.75, describes="stays down"),
            *STATIONARY,
        ),
        typical_seconds=3.5,
    ),
    ActionDefinition(
        key="calf_raise",
        family="lower_body",
        summary="Rising onto the toes.",
        template="A person rises up onto the toes and lowers back down{arms}.",
        axes=(ARMS,),
        expectations=(
            E("root_height_ratio_max", minimum=0.95, describes="rises onto toes"),
            *STATIONARY,
            *UPRIGHT,
        ),
        typical_seconds=3.0,
    ),
    ActionDefinition(
        key="balance_one_leg",
        family="lower_body",
        summary="Standing on one leg.",
        template="A person stands balanced on the {side} leg{arms}.",
        axes=(BODY_SIDE, ARMS),
        expectations=(
            E("single_support_fraction", minimum=0.5, describes="one foot supports the body"),
            *STATIONARY,
            *UPRIGHT,
        ),
        typical_seconds=3.5,
    ),
    # -- bending and reaching ----------------------------------------------
    ActionDefinition(
        key="bend_forward",
        family="bend_reach",
        summary="Hinging forward at the hips.",
        template="A person bends forward at the waist{arms}.",
        axes=(ARMS,),
        expectations=(
            E("torso_pitch_max_deg", minimum=25, describes="bends forward"),
            E("torso_pitch_max_deg", minimum=45, describes="a full forward hinge", severity=S.WARNING),
            E("torso_pitch_start_deg", maximum=20, describes="starts upright"),
            E("torso_pitch_range_deg", minimum=20, describes="actually hinges during the clip"),
            E(
                "root_height_ratio_min",
                minimum=0.60,
                describes="hinges rather than squats",
                severity=S.WARNING,
            ),
            *STATIONARY,
        ),
        typical_seconds=3.5,
    ),
    ActionDefinition(
        key="pick_up_object",
        family="bend_reach",
        summary="Bending down to pick something off the floor.",
        template="A person {speed}bends down to pick up an object from the floor.",
        axes=(SPEED,),
        expectations=(
            E("hand_height_ratio_min", maximum=0.22, describes="hand reaches the floor"),
            E("root_height_ratio_min", maximum=0.85, describes="lowers the body"),
            E("root_height_ratio_end", minimum=0.80, describes="stands back up", severity=S.WARNING),
        ),
        typical_seconds=4.5,
    ),
    ActionDefinition(
        key="reach_overhead",
        family="bend_reach",
        summary="Reaching up above the head.",
        template="A person reaches up overhead with both arms.",
        expectations=(
            E("hand_height_ratio_max", minimum=1.02, describes="hands go above the head"),
            *STATIONARY,
            *UPRIGHT,
        ),
        typical_seconds=3.0,
    ),
    ActionDefinition(
        key="reach_forward",
        family="bend_reach",
        summary="Extending an arm forward to reach something.",
        template="A person reaches forward with the {side} arm to grab something.",
        axes=(BODY_SIDE,),
        expectations=(
            E("hand_reach_ratio_max", minimum=0.55, describes="arm extends away from the body"),
            *UPRIGHT,
        ),
        typical_seconds=3.0,
    ),
    ActionDefinition(
        key="side_bend",
        family="bend_reach",
        summary="Leaning the torso sideways.",
        template="A person bends the torso {side}{arms}.",
        axes=(TURN_SIDE, ARMS),
        expectations=(
            E("torso_roll_max_deg", minimum=15, describes="sideways lean"),
            *STATIONARY,
        ),
        typical_seconds=3.0,
    ),
    ActionDefinition(
        key="twist_torso",
        family="bend_reach",
        summary="Rotating the upper body while the feet stay planted.",
        template="A person twists the upper body {side} while keeping the feet planted.",
        axes=(TURN_SIDE,),
        expectations=(
            E("torso_twist_max_deg", minimum=20, describes="torso rotation"),
            *STATIONARY,
        ),
        typical_seconds=3.0,
    ),
    ActionDefinition(
        key="stretch_overhead",
        family="bend_reach",
        summary="A slow overhead stretch.",
        template="A person stretches slowly with both arms reaching overhead.",
        expectations=(
            E("hand_height_ratio_max", minimum=1.0, describes="arms reach overhead"),
            E("mean_joint_speed_mps", maximum=1.2, describes="slow, controlled movement", severity=S.WARNING),
        ),
        typical_seconds=4.0,
    ),
    # -- object interaction (mimed; no props in the scene yet) --------------
    ActionDefinition(
        key="lift_object",
        family="carry_lift",
        summary="Lifting a heavy object from the floor to waist height.",
        template="A person lifts a heavy box from the floor up to waist height.",
        expectations=(
            E("hand_height_ratio_min", maximum=0.28, describes="reaches down to the object"),
            E("hand_height_ratio_max", minimum=0.50, describes="raises the object"),
            E("root_height_ratio_min", maximum=0.85, describes="bends to lift"),
        ),
        typical_seconds=4.5,
    ),
    ActionDefinition(
        key="carry_object",
        family="carry_lift",
        summary="Walking while carrying something in both hands.",
        template="A person walks forward carrying a heavy box in both hands.",
        expectations=(
            E("mean_speed_mps", minimum=0.3, maximum=1.8, describes="walking speed"),
            E(
                "hand_height_ratio_max",
                maximum=0.85,
                describes="hands stay at carrying height",
                severity=S.WARNING,
            ),
        ),
        typical_seconds=4.0,
    ),
    ActionDefinition(
        key="push_object",
        family="carry_lift",
        summary="Pushing something forward with both hands.",
        template="A person pushes a heavy object forward with both hands.",
        expectations=(
            E("hand_reach_ratio_max", minimum=0.50, describes="arms extend forward"),
            E("torso_pitch_max_deg", minimum=10, describes="leans into the push", severity=S.WARNING),
        ),
        typical_seconds=3.5,
    ),
    ActionDefinition(
        key="pull_object",
        family="carry_lift",
        summary="Pulling something towards the body.",
        template="A person pulls a heavy object towards the body with both hands.",
        expectations=(E("hand_reach_ratio_max", minimum=0.45, describes="arms extend to grab"),),
        typical_seconds=3.5,
    ),
    ActionDefinition(
        key="throw",
        family="carry_lift",
        summary="Throwing an object overhand.",
        template="A person throws an object forward with the {side} arm.",
        axes=(BODY_SIDE,),
        expectations=(
            E("hand_height_ratio_max", minimum=0.85, describes="arm comes up to throw"),
            E("max_hand_speed_mps", minimum=3.0, describes="throwing arm accelerates"),
        ),
        typical_seconds=3.0,
    ),
    # -- upper body / gesture ----------------------------------------------
    ActionDefinition(
        key="wave",
        family="upper_body",
        summary="Waving a raised hand.",
        template="A person waves the {side} hand{amplitude}.",
        axes=(BODY_SIDE, AMPLITUDE),
        expectations=(
            E("hand_height_ratio_max", minimum=0.72, describes="hand is raised"),
            *STATIONARY,
            *UPRIGHT,
        ),
        typical_seconds=3.0,
    ),
    ActionDefinition(
        key="clap",
        family="upper_body",
        summary="Clapping the hands together.",
        template="A person claps both hands together repeatedly.",
        expectations=(
            E("hand_separation_min_m", maximum=0.20, describes="hands meet"),
            *STATIONARY,
        ),
        typical_seconds=3.0,
    ),
    ActionDefinition(
        key="punch",
        family="upper_body",
        summary="Throwing a straight punch.",
        template="A person throws a straight punch with the {side} arm.",
        axes=(BODY_SIDE,),
        expectations=(
            E("hand_reach_ratio_max", minimum=0.55, describes="arm extends"),
            E("max_hand_speed_mps", minimum=3.0, describes="punch speed"),
        ),
        typical_seconds=2.5,
    ),
    ActionDefinition(
        key="arm_circles",
        family="upper_body",
        summary="Swinging both arms in large circles.",
        template="A person swings both arms in large circles.",
        expectations=(
            E("hand_height_ratio_max", minimum=0.95, describes="arms pass overhead"),
            *STATIONARY,
        ),
        typical_seconds=4.0,
    ),
    ActionDefinition(
        key="point",
        family="upper_body",
        summary="Pointing at something in the distance.",
        template="A person points {direction} with the {side} arm.",
        axes=(DIRECTION, BODY_SIDE),
        expectations=(
            E("hand_reach_ratio_max", minimum=0.50, describes="arm extends to point"),
            *STATIONARY,
        ),
        typical_seconds=2.5,
    ),
    # -- posture ------------------------------------------------------------
    ActionDefinition(
        key="idle_stand",
        family="posture",
        summary="Standing still with small idle sway.",
        template="A person stands still{arms}.",
        axes=(ARMS,),
        expectations=(
            E("travel_m", maximum=0.35, describes="stays in place"),
            E("mean_joint_speed_mps", maximum=0.55, describes="little movement"),
            E("root_height_ratio_min", minimum=0.85, describes="stands upright"),
        ),
        typical_seconds=3.0,
    ),
    ActionDefinition(
        key="look_around",
        family="posture",
        summary="Standing and turning the head to look around.",
        template="A person stands and looks around, turning the head from side to side.",
        expectations=(
            E("travel_m", maximum=0.45, describes="stays in place"),
            E("root_height_ratio_min", minimum=0.82, describes="stands upright"),
        ),
        typical_seconds=3.5,
    ),
    # -- transitions and loss of balance ------------------------------------
    ActionDefinition(
        key="stumble",
        family="transition",
        summary="Losing balance mid-stride and recovering.",
        template="A person walks forward, stumbles, and recovers balance.",
        expectations=(
            E("mean_speed_mps", minimum=0.25, describes="is moving"),
            E("max_joint_accel", minimum=8.0, describes="abrupt loss of balance", severity=S.WARNING),
        ),
        typical_seconds=4.0,
    ),
    ActionDefinition(
        key="fall",
        family="transition",
        summary="Falling to the ground.",
        template="A person loses balance and falls to the ground.",
        expectations=(
            E("root_height_ratio_end", maximum=0.45, describes="ends on the ground"),
            E("root_height_ratio_gain", maximum=-0.30, describes="net drop to the floor"),
        ),
        typical_seconds=3.5,
    ),
    ActionDefinition(
        key="get_up",
        family="transition",
        summary="Getting up off the floor to standing.",
        template="A person gets up from the ground and stands upright.",
        expectations=(
            E("root_height_ratio_start", maximum=0.50, describes="starts on the ground"),
            E("root_height_ratio_end", minimum=0.82, describes="ends standing"),
            E("root_height_ratio_gain", minimum=0.35, describes="net rise"),
        ),
        typical_seconds=5.0,
    ),
    ActionDefinition(
        key="dodge",
        family="transition",
        summary="Ducking or stepping quickly aside.",
        template="A person quickly ducks {side} to dodge something.",
        axes=(TURN_SIDE,),
        expectations=(
            E("max_joint_speed_mps", minimum=1.8, describes="quick movement"),
            E("travel_m", maximum=1.5, describes="a dodge, not a run"),
        ),
        typical_seconds=2.5,
    ),
)

#: The catalog used everywhere unless a caller supplies its own.
DEFAULT_CATALOG = ActionCatalog(ACTIONS)
