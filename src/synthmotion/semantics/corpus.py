"""Turning the catalog into a corpus of specs to generate.

The catalog defines what an action *is*; a corpus is a concrete, reproducible
list of clips to produce. Expansion is combinatorial over the attribute axes,
so breadth comes from the axes rather than from hand-written prompts: 47 actions
with their axes already yield thousands of distinct, fully-labelled clips.

Corpora are deterministic given a seed, so a dataset build is reproducible and
two runs can be diffed.
"""

from __future__ import annotations

import itertools
import random
from collections.abc import Iterable, Sequence

from ..errors import ConfigurationError
from .spec import MotionPhase, SemanticMotionSpec
from .taxonomy import ActionCatalog, ActionDefinition

#: Phases inside a composite are shortened so the clip fits the 10 s model limit.
COMPOSITE_PHASE_SECONDS = 2.5

#: Curated multi-phase templates. Hand-picked because not every ordering is a
#: motion a person would perform; these are the ones worth generating.
COMPOSITE_TEMPLATES: tuple[tuple[str, ...], ...] = (
    ("idle_stand", "squat", "idle_stand"),
    ("squat", "jump_vertical"),
    ("idle_stand", "jump_vertical", "idle_stand"),
    ("walk", "turn_in_place", "walk"),
    ("walk", "squat"),
    ("walk", "jump_forward"),
    ("idle_stand", "bend_forward", "idle_stand"),
    ("idle_stand", "pick_up_object", "carry_object"),
    ("walk", "stumble"),
    ("stand_to_sit", "sit_to_stand"),
    ("idle_stand", "wave", "idle_stand"),
    ("walk", "idle_stand", "wave"),
    ("crouch", "jump_vertical"),
    ("idle_stand", "reach_overhead", "idle_stand"),
    ("run", "jump_forward"),
    ("idle_stand", "fall", "get_up"),
    ("walk", "dodge", "run"),
    ("lift_object", "carry_object"),
    ("idle_stand", "lunge", "idle_stand"),
    ("jump_vertical", "land", "idle_stand"),
)


def attribute_combinations(
    action: ActionDefinition, *, axes: Sequence[str] | None = None
) -> tuple[dict[str, str], ...]:
    """Every attribute assignment for ``action``.

    Args:
        action: The action to expand.
        axes: Restrict the cross product to these axes; the rest take their
            defaults. ``None`` varies every axis.
    """
    chosen = [a for a in action.axes if axes is None or a.name in axes]
    if not chosen:
        return ({},)
    products = itertools.product(*[[(a.name, v) for v in a.values] for a in chosen])
    return tuple(dict(combo) for combo in products)


def single_action_specs(
    catalog: ActionCatalog,
    *,
    families: Iterable[str] | None = None,
    axes: Sequence[str] | None = None,
    max_per_action: int | None = None,
    rng: random.Random | None = None,
) -> tuple[SemanticMotionSpec, ...]:
    """One spec per attribute combination, for every selected action.

    Args:
        catalog: Actions to draw from.
        families: Restrict to these families. ``None`` uses all.
        axes: Restrict which axes are varied.
        max_per_action: Sample at most this many variants per action. Sampling
            is seeded, and always keeps the all-defaults variant so every action
            has a canonical example.
        rng: Seeded RNG for sampling.
    """
    wanted = set(families) if families is not None else None
    if wanted is not None:
        unknown = wanted - set(catalog.families)
        if unknown:
            raise ConfigurationError(f"Unknown families {sorted(unknown)}. Known: {list(catalog.families)}.")

    rng = rng or random.Random(0)
    specs: list[SemanticMotionSpec] = []
    for action in sorted(catalog, key=lambda a: a.key):
        if wanted is not None and action.family not in wanted:
            continue
        combos = list(attribute_combinations(action, axes=axes))
        if max_per_action is not None and len(combos) > max_per_action:
            defaults = {a.name: a.default for a in action.axes}
            rest = [c for c in combos if c != defaults]
            rng.shuffle(rest)
            combos = [defaults, *rest[: max_per_action - 1]]
        for attributes in combos:
            specs.append(
                SemanticMotionSpec(
                    phases=(
                        MotionPhase(
                            action=action.key,
                            attributes=attributes,
                            duration_seconds=action.typical_seconds,
                        ),
                    ),
                    tags=(action.family, "single"),
                )
            )
    return tuple(specs)


def composite_specs(
    catalog: ActionCatalog,
    *,
    templates: Sequence[Sequence[str]] = COMPOSITE_TEMPLATES,
    phase_seconds: float = COMPOSITE_PHASE_SECONDS,
) -> tuple[SemanticMotionSpec, ...]:
    """Specs for the curated multi-phase templates.

    Templates naming an action the catalog does not have are skipped rather than
    raising, so a catalog subset stays usable.
    """
    specs: list[SemanticMotionSpec] = []
    for template in templates:
        if any(action not in catalog for action in template):
            continue
        phases = tuple(MotionPhase(action=action, duration_seconds=phase_seconds) for action in template)
        spec = SemanticMotionSpec(phases=phases, tags=("composite", f"{len(phases)}-phase"))
        specs.append(spec)
    return tuple(specs)


def build_corpus(
    catalog: ActionCatalog,
    *,
    families: Iterable[str] | None = None,
    axes: Sequence[str] | None = None,
    max_per_action: int | None = None,
    include_composites: bool = True,
    limit: int | None = None,
    seed: int = 0,
) -> tuple[SemanticMotionSpec, ...]:
    """Build a reproducible corpus of specs.

    Args:
        limit: Truncate to this many specs after a seeded shuffle, so a subset
            still spans the whole catalog instead of stopping at the letter C.
    """
    rng = random.Random(seed)
    specs = list(
        single_action_specs(catalog, families=families, axes=axes, max_per_action=max_per_action, rng=rng)
    )
    if include_composites and families is None:
        specs.extend(composite_specs(catalog))

    if limit is not None and len(specs) > limit:
        rng.shuffle(specs)
        specs = specs[:limit]
    return tuple(specs)


#: Named corpora. `smoke` is for wiring checks, `core` for daily iteration,
#: `full` for a dataset build.
PRESETS: dict[str, dict] = {
    "smoke": {"max_per_action": 1, "include_composites": False, "limit": 8},
    "core": {"max_per_action": 3, "include_composites": True},
    "full": {"max_per_action": None, "include_composites": True},
}


def preset_corpus(
    name: str, catalog: ActionCatalog, *, limit: int | None = None, seed: int = 0
) -> tuple[SemanticMotionSpec, ...]:
    """Build one of the named corpora in :data:`PRESETS`."""
    if name not in PRESETS:
        raise ConfigurationError(f"Unknown corpus preset {name!r}. Available: {', '.join(sorted(PRESETS))}.")
    options = dict(PRESETS[name])
    if limit is not None:
        options["limit"] = limit
    return build_corpus(catalog, seed=seed, **options)
