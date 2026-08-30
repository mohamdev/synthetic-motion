"""SemanticMotionSpec, the taxonomy and corpus expansion."""

from __future__ import annotations

import pytest

from synthmotion.errors import ConfigurationError
from synthmotion.semantics import (
    DEFAULT_CATALOG,
    ActionCatalog,
    ActionDefinition,
    AttributeAxis,
    Expectation,
    MotionPhase,
    SemanticMotionSpec,
    Severity,
    build_corpus,
    composite_specs,
    preset_corpus,
)
from synthmotion.semantics.corpus import attribute_combinations

# ---------------------------------------------------------------- taxonomy ---

DEPTH = AttributeAxis(name="depth", phrases={"shallow": "shallow ", "deep": "deep "}, default="shallow")
ARMS = AttributeAxis(name="arms", phrases={"natural": "", "forward": " with arms forward"}, default="natural")


def demo_action(**overrides) -> ActionDefinition:
    defaults = dict(
        key="squat",
        family="lower_body",
        summary="A squat.",
        template="A person performs a {depth}squat{arms}.",
        axes=(DEPTH, ARMS),
        expectations=(Expectation("root_height_ratio_min", maximum=0.8, describes="depth"),),
        conditional={
            ("depth", "deep"): (Expectation("root_height_ratio_min", maximum=0.55, describes="deep depth"),)
        },
    )
    return ActionDefinition(**{**defaults, **overrides})


def test_render_fills_defaults_and_normalises_whitespace() -> None:
    assert demo_action().render({}) == "A person performs a shallow squat."


def test_render_applies_attributes() -> None:
    text = demo_action().render({"depth": "deep", "arms": "forward"})
    assert text == "A person performs a deep squat with arms forward."


def test_template_referencing_an_undeclared_axis_is_rejected_at_construction() -> None:
    with pytest.raises(ConfigurationError, match="not an axis"):
        demo_action(template="A person bends {direction}.", axes=(DEPTH,))


def test_declared_but_unused_axis_is_rejected() -> None:
    # An axis that never reaches the prompt would vary the label without varying
    # the motion, silently producing mislabelled data.
    with pytest.raises(ConfigurationError, match="never used"):
        demo_action(template="A person squats.", axes=(DEPTH,))


def test_unknown_attribute_name_is_rejected() -> None:
    with pytest.raises(ConfigurationError, match="has no attribute"):
        demo_action().render({"speed": "fast"})


def test_unknown_attribute_value_is_rejected() -> None:
    with pytest.raises(ConfigurationError, match="is not one of"):
        demo_action().render({"depth": "enormous"})


def test_conditional_expectations_apply_only_for_their_value() -> None:
    action = demo_action()
    assert len(action.expectations_for({"depth": "shallow"})) == 1
    deep = action.expectations_for({"depth": "deep"})
    assert len(deep) == 2
    assert min(e.maximum for e in deep) == 0.55


def test_conditional_on_unknown_axis_is_rejected() -> None:
    with pytest.raises(ConfigurationError, match="unknown axis"):
        demo_action(conditional={("speed", "fast"): ()})


def test_resolve_phase_fills_every_axis() -> None:
    catalog = ActionCatalog((demo_action(),))
    resolved = catalog.resolve_phase(MotionPhase("squat", {"depth": "deep"}))
    assert resolved.attributes == {"depth": "deep", "arms": "natural"}


def test_duplicate_action_keys_rejected() -> None:
    with pytest.raises(ConfigurationError, match="Duplicate action keys"):
        ActionCatalog((demo_action(), demo_action()))


def test_expectation_needs_at_least_one_bound() -> None:
    with pytest.raises(ConfigurationError, match="neither minimum nor maximum"):
        Expectation("x")


def test_expectation_bounds_must_be_ordered() -> None:
    with pytest.raises(ConfigurationError, match="exceeds maximum"):
        Expectation("x", minimum=5, maximum=1)


# -------------------------------------------------------------------- spec ---


def test_spec_derives_a_stable_id() -> None:
    spec = SemanticMotionSpec(phases=(MotionPhase("squat", {"depth": "deep"}),))
    assert spec.spec_id == "squat-deep"
    assert SemanticMotionSpec(phases=(MotionPhase("squat", {"depth": "deep"}),)).spec_id == spec.spec_id


def test_composite_spec_id_joins_phases() -> None:
    spec = SemanticMotionSpec(phases=(MotionPhase("squat"), MotionPhase("jump_vertical")))
    assert spec.spec_id == "squat__jump_vertical"
    assert spec.is_composite
    assert spec.actions == ("squat", "jump_vertical")


def test_empty_spec_rejected() -> None:
    with pytest.raises(ConfigurationError, match="at least one phase"):
        SemanticMotionSpec(phases=())


def test_spec_over_the_model_duration_limit_rejected() -> None:
    with pytest.raises(ConfigurationError, match="over the"):
        SemanticMotionSpec(phases=(MotionPhase("squat", duration_seconds=11.0),))


def test_composite_prompt_drops_the_repeated_subject() -> None:
    spec = SemanticMotionSpec(
        phases=(MotionPhase("idle_stand"), MotionPhase("squat"), MotionPhase("idle_stand"))
    )
    prompt = spec.prompt(DEFAULT_CATALOG)
    assert prompt.startswith("A person stands still, then performs a squat, then")
    assert prompt.count("A person") == 1


def test_to_request_produces_one_segment_per_phase() -> None:
    spec = SemanticMotionSpec(
        phases=(
            MotionPhase("squat", duration_seconds=2.0),
            MotionPhase("jump_vertical", duration_seconds=3.0),
        )
    )
    request = spec.to_request(DEFAULT_CATALOG, seed=7)
    assert len(request.segments) == 2
    assert request.segments[0].duration_seconds == 2.0
    assert request.seed == 7
    # Phase boundaries must be recoverable for the validator.
    assert request.segment_frame_bounds(30.0) == ((0, 60), (60, 150))


def test_prompt_override_is_sent_as_a_single_segment() -> None:
    spec = SemanticMotionSpec(
        phases=(
            MotionPhase("squat", duration_seconds=2.0),
            MotionPhase("jump_vertical", duration_seconds=2.0),
        ),
        prompt_override="A person does something unusual.",
    )
    request = spec.to_request(DEFAULT_CATALOG)
    assert len(request.segments) == 1
    assert request.segments[0].prompt == "A person does something unusual."
    assert request.segments[0].duration_seconds == 4.0


def test_spec_roundtrips_through_dict() -> None:
    spec = SemanticMotionSpec(
        phases=(MotionPhase("squat", {"depth": "deep"}, 3.0, note="pilot"),),
        tags=("lower_body",),
    )
    assert SemanticMotionSpec.from_dict(spec.to_dict()) == spec


def test_semantics_travel_into_the_request_labels() -> None:
    spec = SemanticMotionSpec(phases=(MotionPhase("squat", {"depth": "deep"}),))
    request = spec.to_request(DEFAULT_CATALOG)
    assert request.semantics["phases"][0]["attributes"] == {"depth": "deep"}


# ------------------------------------------------------------------ corpus ---


def test_attribute_combinations_is_the_full_cross_product() -> None:
    assert len(attribute_combinations(demo_action())) == 2 * 2


def test_attribute_combinations_can_be_restricted_to_axes() -> None:
    combos = attribute_combinations(demo_action(), axes=["depth"])
    assert len(combos) == 2
    assert all(set(c) == {"depth"} for c in combos)


def test_max_per_action_keeps_the_default_variant() -> None:
    catalog = ActionCatalog((demo_action(),))
    specs = build_corpus(catalog, max_per_action=1, include_composites=False)
    assert len(specs) == 1
    assert specs[0].phases[0].attributes == {"depth": "shallow", "arms": "natural"}


def test_corpus_is_deterministic_for_a_seed() -> None:
    a = build_corpus(DEFAULT_CATALOG, max_per_action=2, limit=20, seed=3)
    b = build_corpus(DEFAULT_CATALOG, max_per_action=2, limit=20, seed=3)
    assert [s.spec_id for s in a] == [s.spec_id for s in b]


def test_different_seeds_give_different_samples() -> None:
    a = build_corpus(DEFAULT_CATALOG, max_per_action=2, limit=20, seed=1)
    b = build_corpus(DEFAULT_CATALOG, max_per_action=2, limit=20, seed=2)
    assert [s.spec_id for s in a] != [s.spec_id for s in b]


def test_family_filter_restricts_actions() -> None:
    specs = build_corpus(DEFAULT_CATALOG, families=["jump"], max_per_action=2)
    actions = {a for s in specs for a in s.actions}
    assert actions <= {a.key for a in DEFAULT_CATALOG.in_family("jump")}


def test_unknown_family_is_rejected() -> None:
    with pytest.raises(ConfigurationError, match="Unknown families"):
        build_corpus(DEFAULT_CATALOG, families=["flying"])


def test_composites_stay_within_the_duration_limit() -> None:
    for spec in composite_specs(DEFAULT_CATALOG):
        assert spec.total_duration_seconds <= 10.0


def test_composite_templates_reference_known_actions() -> None:
    specs = composite_specs(DEFAULT_CATALOG)
    assert specs, "expected the shipped composites to resolve against the catalog"
    for spec in specs:
        for action in spec.actions:
            assert action in DEFAULT_CATALOG


@pytest.mark.parametrize("preset", ["smoke", "core", "full"])
def test_presets_build_and_render(preset: str) -> None:
    specs = preset_corpus(preset, DEFAULT_CATALOG)
    assert specs
    for spec in specs:
        assert spec.prompt(DEFAULT_CATALOG).startswith("A person")


def test_unknown_preset_is_rejected() -> None:
    with pytest.raises(ConfigurationError, match="Unknown corpus preset"):
        preset_corpus("enormous", DEFAULT_CATALOG)


# ------------------------------------------------------- shipped catalog -----


def test_every_shipped_action_renders_every_attribute_combination() -> None:
    for action in DEFAULT_CATALOG:
        for attributes in attribute_combinations(action):
            text = action.render(attributes)
            assert text.startswith("A person")
            assert "  " not in text, f"{action.key}: double space in {text!r}"
            assert " ." not in text and " ," not in text, f"{action.key}: {text!r}"


def test_every_shipped_action_has_at_least_one_check() -> None:
    # An action with no expectations cannot be validated, so it would silently
    # pass regardless of what the model produced.
    for action in DEFAULT_CATALOG:
        assert action.expectations, f"{action.key} has no expectations"


def test_shipped_expectations_use_known_severities() -> None:
    for action in DEFAULT_CATALOG:
        for expectation in action.expectations_for({}):
            assert isinstance(expectation.severity, Severity)
