"""``synthmotion-prompt-search`` -- find the phrasing an action responds to.

Generates every meaning-preserving variant of an action's prompt across several
seeds, scores each with that action's own expectations, and ranks them. Nothing
is written back to the catalog: the command prints what it found and leaves the
edit to a person, because a variant that wins on three seeds has not yet earned
a permanent place in the vocabulary.
"""

from __future__ import annotations

import argparse

from ..config import DEFAULT_MODEL_NAME
from ..generators.kimodo import KimodoMotionGenerator
from ..semantics.catalog import DEFAULT_CATALOG
from ..semantics.search import search_actions
from ._common import add_generation_args, config_from_args, run, setup_logging


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="synthmotion-prompt-search",
        description="Search meaning-preserving prompt phrasings, ranked by the validator.",
        epilog=(
            "Example: synthmotion-prompt-search jump_squat march --seeds 0 1 2 3 -v\n"
            "Cost is variants x seeds generations, so start with one action."
        ),
    )
    parser.add_argument(
        "actions",
        nargs="*",
        help="Action keys to search. Default: every action in --families, else all of them.",
    )
    parser.add_argument("--families", nargs="*", default=None, help="Search whole families instead.")
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[0, 1, 2], help="Seeds per variant. Default: 0 1 2."
    )
    parser.add_argument(
        "--max-variants", type=int, default=8, help="Phrasings to try, baseline included. Default: 8."
    )
    parser.add_argument("--out", default="outputs/prompt_search.json", help="Where to write the report.")
    parser.add_argument("--dry-run", action="store_true", help="List the variants without generating.")
    add_generation_args(parser, prompt_required=False)
    return parser.parse_args()


def _resolve_actions(args: argparse.Namespace) -> list[str]:
    catalog = DEFAULT_CATALOG
    if args.actions:
        for key in args.actions:
            if key not in catalog:
                raise SystemExit(
                    f"synthmotion: unknown action {key!r}. "
                    f"See `synthmotion-corpus --actions` for the {len(catalog)} available."
                )
        return list(args.actions)
    if args.families:
        return [a.key for family in args.families for a in catalog.in_family(family)]
    return list(catalog.keys)


def _main() -> int:
    args = _parse_args()
    setup_logging(args.verbose)
    catalog = DEFAULT_CATALOG
    actions = _resolve_actions(args)

    if args.dry_run:
        from ..semantics.paraphrase import paraphrase

        for key in actions:
            definition = catalog.get(key)
            resolved = definition.resolve_attributes({})
            alternatives = [definition.render_alt(i, resolved) for i in range(len(definition.alt_templates))]
            variants = paraphrase(definition.render({}), extra=alternatives, max_variants=args.max_variants)
            print(f"\n{key}  ({len(variants)} variants x {len(args.seeds)} seeds)")
            for variant in variants:
                print(f"  {variant.label:34s} {variant.text}")
        total = sum(1 for _ in actions) * args.max_variants * len(args.seeds)
        print(f"\n{len(actions)} action(s), up to {total} generations.")
        return 0

    print(
        f"Searching {len(actions)} action(s) x up to {args.max_variants} variants "
        f"x {len(args.seeds)} seeds on {args.model or DEFAULT_MODEL_NAME}."
    )
    with KimodoMotionGenerator(config_from_args(args)) as generator:
        results = search_actions(
            generator,
            catalog,
            actions,
            seeds=tuple(args.seeds),
            max_variants=args.max_variants,
            out_path=args.out,
        )

    improved = [r for r in results if r.improved]
    for result in results:
        best, base = result.best, result.baseline
        if best is None or base is None:
            continue
        print(f"\n{result.action}   baseline {base.score:.2f} -> best {best.score:.2f}")
        for score in result.scores:
            mark = "*" if score is best else " "
            print(
                f" {mark} {score.score:4.2f}  {score.passes}p/{score.suspects}s/{score.fails}f  "
                f"{score.variant.label:30s} {score.variant.text}"
            )
        if result.improved:
            print(f"   suggested template rewrite for {result.action}:\n     {best.variant.text}")
            if best.variant.rules:
                print(f"   (rules: {', '.join(best.variant.rules)})")

    print(f"\n{len(improved)}/{len(results)} action(s) improved. Report: {args.out}")
    if improved:
        print(
            "Confirm on more seeds before editing the catalog: "
            f"synthmotion-prompt-search {' '.join(r.action for r in improved)} --seeds 0 1 2 3 4 5"
        )
    return 0


def main() -> int:
    return run(_main)


if __name__ == "__main__":
    raise SystemExit(main())
