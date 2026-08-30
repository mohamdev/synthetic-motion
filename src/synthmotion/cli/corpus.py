"""``synthmotion-corpus`` -- inspect the action catalog and prompt corpus."""

from __future__ import annotations

import argparse
import json

from ..semantics.catalog import DEFAULT_CATALOG
from ..semantics.corpus import PRESETS, build_corpus, preset_corpus
from ._common import run, setup_logging


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="synthmotion-corpus",
        description="List catalog actions or expand a prompt corpus.",
    )
    parser.add_argument(
        "--preset", default="core", choices=sorted(PRESETS), help="Named corpus. Default: core."
    )
    parser.add_argument("--families", nargs="*", default=None, help="Restrict to these families.")
    parser.add_argument("--limit", type=int, default=None, help="Cap the number of specs.")
    parser.add_argument("--seed", type=int, default=0, help="Sampling seed. Default: 0.")
    parser.add_argument("--actions", action="store_true", help="List actions instead of specs.")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of text.")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args()


def _main() -> int:
    args = _parse_args()
    setup_logging(args.verbose)
    catalog = DEFAULT_CATALOG

    if args.actions:
        rows = [
            {
                "key": a.key,
                "family": a.family,
                "summary": a.summary,
                "axes": {axis.name: list(axis.values) for axis in a.axes},
                "checks": len(a.expectations),
                "example": a.render({}),
            }
            for a in sorted(catalog, key=lambda a: (a.family, a.key))
        ]
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            family = None
            for row in rows:
                if row["family"] != family:
                    family = row["family"]
                    print(f"\n{family.upper()}")
                axes = " ".join(f"{k}({len(v)})" for k, v in row["axes"].items()) or "-"
                print(f"  {row['key']:18s} {row['checks']:>2d} checks  {axes}")
                print(f"  {'':18s} {row['example']}")
        print(f"\n{len(rows)} actions in {len(catalog.families)} families.")
        return 0

    if args.families:
        specs = build_corpus(
            catalog, families=args.families, limit=args.limit, seed=args.seed, max_per_action=3
        )
    else:
        specs = preset_corpus(args.preset, catalog, limit=args.limit, seed=args.seed)

    if args.json:
        print(json.dumps([s.to_dict() | {"prompt": s.prompt(catalog)} for s in specs], indent=2))
    else:
        for spec in specs:
            print(f"{spec.spec_id:56s} {spec.prompt(catalog)}")
    print(f"\n{len(specs)} specs.")
    return 0


def main() -> int:
    return run(_main)


if __name__ == "__main__":
    raise SystemExit(main())
