"""Paraphrase rules and search ranking. No GPU, no weights."""

from __future__ import annotations

import pytest

from synthmotion.semantics.catalog import DEFAULT_CATALOG
from synthmotion.semantics.paraphrase import PromptVariant, paraphrase
from synthmotion.semantics.search import ActionSearchResult, VariantScore, _rank
from synthmotion.semantics.taxonomy import ActionDefinition, AttributeAxis, Expectation

# -- paraphrase -------------------------------------------------------------


def test_baseline_is_always_first_and_unmodified() -> None:
    text = "A person walks forward at a steady pace."
    variants = paraphrase(text)
    assert variants[0].text == text
    assert variants[0].is_baseline
    assert variants[0].label == "baseline"


def test_variants_are_unique() -> None:
    variants = paraphrase("A person drops into a deep squat and immediately jumps up.")
    assert len({v.text for v in variants}) == len(variants)


def test_sequencer_rule_replaces_the_phrasing_that_lost_the_jump() -> None:
    # The measured failure: "and immediately" reliably dropped the second verb.
    texts = {v.text for v in paraphrase("A person drops into a deep squat and immediately jumps up.")}
    assert "A person drops into a deep squat, then jumps up." in texts


def test_telic_cue_is_appended_before_the_period_not_after() -> None:
    texts = {v.text for v in paraphrase("A person jumps straight up.")}
    assert "A person jumps straight up into the air." in texts


def test_telic_cue_does_not_fire_twice() -> None:
    # Already explicit: appending again would produce "into the air into the air".
    for variant in paraphrase("A person jumps up into the air."):
        assert variant.text.count("into the air") <= 1


def test_no_rule_removes_a_modifier() -> None:
    """A variant that drops "deep" would raise the pass rate by asking for less.

    The whole search rests on variants being meaning-preserving, so this is the
    property that keeps it from laundering bad labels.
    """
    for variant in paraphrase("A person performs a deep squat with both arms extended forward."):
        assert "deep" in variant.text
        assert "arms extended forward" in variant.text


def test_hand_written_alternatives_are_kept_verbatim_and_survive_the_cap() -> None:
    alternative = "Someone lowers into a full squat and springs upward."
    variants = paraphrase(
        "A person drops into a deep squat and immediately jumps up.",
        extra=[alternative],
        max_variants=3,
    )
    assert len(variants) == 3
    catalog_variants = [v for v in variants if v.origin == "catalog"]
    assert [v.text for v in catalog_variants] == [alternative]


def test_max_variants_is_respected() -> None:
    assert len(paraphrase("A person turns to the left in place.", max_variants=4)) <= 4


def test_paraphrasing_a_prompt_with_no_hooks_yields_only_subject_rewrites() -> None:
    variants = paraphrase("A person stands still.")
    assert len(variants) >= 2
    assert all("stands still" in v.text for v in variants)


# -- ranking ----------------------------------------------------------------


def _score(label: str, passes: int, *, baseline: bool = False, rules: int = 1) -> VariantScore:
    variant = PromptVariant(
        text=label,
        rules=() if baseline else tuple(f"r{i}" for i in range(rules)),
        origin="baseline" if baseline else "rules",
    )
    return VariantScore(variant=variant, trials=3, passes=passes, suspects=0, fails=3 - passes)


def test_higher_score_ranks_first() -> None:
    ranked = _rank([_score("worse", 1), _score("better", 3)])
    assert ranked[0].variant.text == "better"


def test_ties_prefer_the_baseline_so_the_catalog_does_not_churn() -> None:
    ranked = _rank([_score("variant", 2), _score("base", 2, baseline=True)])
    assert ranked[0].variant.is_baseline


def test_ties_between_variants_prefer_fewer_rewrites() -> None:
    ranked = _rank([_score("three", 2, rules=3), _score("one", 2, rules=1)])
    assert ranked[0].variant.text == "one"


def test_improved_is_false_when_the_baseline_wins() -> None:
    result = ActionSearchResult(
        action="walk", attributes={}, scores=_rank([_score("base", 3, baseline=True), _score("v", 1)])
    )
    assert result.baseline is not None
    assert not result.improved


def test_improved_is_true_only_on_a_strict_gain() -> None:
    result = ActionSearchResult(
        action="jump_squat",
        attributes={},
        scores=_rank([_score("base", 0, baseline=True), _score("v", 3)]),
    )
    assert result.improved
    assert result.best is not None and result.best.variant.text == "v"


def test_suspects_score_half() -> None:
    score = VariantScore(variant=PromptVariant(text="x"), trials=4, passes=1, suspects=2, fails=1)
    assert score.score == pytest.approx((1 + 0.5 * 2) / 4)
    assert score.pass_rate == pytest.approx(0.25)


# -- alt_templates ----------------------------------------------------------


def test_alt_templates_are_validated_like_the_main_template() -> None:
    with pytest.raises(Exception, match="alt_templates"):
        ActionDefinition(
            key="bogus",
            family="test",
            summary="",
            template="A person squats {depth}.",
            alt_templates=("A person squats {nonexistent}.",),
            axes=(AttributeAxis(name="depth", phrases={"deep": "deeply"}, default="deep"),),
            expectations=(Expectation("root_height_ratio_min", maximum=0.5),),
        )


def test_alt_templates_render_with_the_same_attributes() -> None:
    definition = ActionDefinition(
        key="ok",
        family="test",
        summary="",
        template="A person squats {depth}.",
        alt_templates=("Someone lowers {depth} into a squat.",),
        axes=(AttributeAxis(name="depth", phrases={"deep": "deeply"}, default="deep"),),
    )
    assert definition.render({}) == "A person squats deeply."
    assert definition.render_alt(0, {}) == "Someone lowers deeply into a squat."


def test_every_shipped_action_can_be_paraphrased() -> None:
    """A rule that crashes on one of 47 templates would only show up mid-search."""
    for action in DEFAULT_CATALOG:
        variants = paraphrase(action.render({}))
        assert variants and variants[0].is_baseline
