"""Structured motion intent: the taxonomy, specs and corpus generation."""

from .catalog import ACTIONS, DEFAULT_CATALOG
from .corpus import PRESETS, build_corpus, composite_specs, preset_corpus, single_action_specs
from .spec import MotionPhase, SemanticMotionSpec
from .taxonomy import ActionCatalog, ActionDefinition, AttributeAxis, Expectation, Severity

__all__ = [
    "ACTIONS",
    "DEFAULT_CATALOG",
    "PRESETS",
    "ActionCatalog",
    "ActionDefinition",
    "AttributeAxis",
    "Expectation",
    "MotionPhase",
    "SemanticMotionSpec",
    "Severity",
    "build_corpus",
    "composite_specs",
    "preset_corpus",
    "single_action_specs",
]
