"""``synthmotion-batch`` -- generate and validate a corpus of clips."""

from __future__ import annotations

import argparse

from ..batch import generate_batch
from ..semantics.catalog import DEFAULT_CATALOG
from ..semantics.corpus import PRESETS, build_corpus, preset_corpus
from ..validation.validator import MotionValidator
from ._common import add_generation_args, config_from_args, run, setup_logging


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="synthmotion-batch",
        description="Generate a corpus of clips, validate each, and write a reviewable batch.",
        epilog=(
            "Example:\n"
            "  synthmotion-batch --preset core --limit 40 --seeds 0 1 --out outputs/batch01\n"
            "  synthmotion-review outputs/batch01"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_generation_args(parser, prompt_required=False)
    parser.add_argument("--out", required=True, help="Batch directory to write.")
    parser.add_argument("--preset", default="core", choices=sorted(PRESETS))
    parser.add_argument("--families", nargs="*", default=None, help="Restrict to these families.")
    parser.add_argument("--limit", type=int, default=None, help="Cap the number of specs.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="Seeds per spec. Default: 0.")
    parser.add_argument("--corpus-seed", type=int, default=0, help="Corpus sampling seed.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing clips.")
    return parser.parse_args()


def _main() -> int:
    args = _parse_args()
    setup_logging(True)  # a batch is long-running; progress is the point

    from ..generators.kimodo import KimodoMotionGenerator

    catalog = DEFAULT_CATALOG
    if args.families:
        specs = build_corpus(
            catalog,
            families=args.families,
            limit=args.limit,
            seed=args.corpus_seed,
            max_per_action=3,
        )
    else:
        specs = preset_corpus(args.preset, catalog, limit=args.limit, seed=args.corpus_seed)

    total = len(specs) * len(args.seeds)
    print(f"{len(specs)} specs x {len(args.seeds)} seed(s) = {total} clips -> {args.out}")

    with KimodoMotionGenerator(config_from_args(args)) as generator:
        index = generate_batch(
            generator,
            specs,
            args.out,
            seeds=args.seeds,
            catalog=catalog,
            validator=MotionValidator(catalog),
            overwrite=args.overwrite,
        )

    counts = index.counts()
    print(f"\nWrote {len(index.clips)} clips to {index.root}")
    print(f"Validator: {counts}")
    print(f"\nReview them with:\n  synthmotion-review {index.root}")
    return 0


def main() -> int:
    return run(_main)


if __name__ == "__main__":
    raise SystemExit(main())
