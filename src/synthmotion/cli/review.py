"""``synthmotion-review`` -- launch the interactive review app for a batch."""

from __future__ import annotations

import argparse

from ..batch import revalidate
from ..review.store import ReviewStore
from ._common import run, setup_logging


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="synthmotion-review",
        description="Review a generated batch in the browser: watch, judge, comment.",
    )
    parser.add_argument("batch", help="Batch directory written by synthmotion-batch.")
    parser.add_argument("--port", type=int, default=8765, help="Port. 0 picks a free one.")
    parser.add_argument("--host", default="127.0.0.1", help="Interface to bind.")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser.")
    parser.add_argument(
        "--revalidate",
        action="store_true",
        help="Re-run validation before serving, picking up catalog threshold changes.",
    )
    parser.add_argument(
        "--export",
        default=None,
        metavar="PATH",
        help="Write the collapsed review results to JSON and exit without serving.",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args()


def _main() -> int:
    args = _parse_args()
    setup_logging(args.verbose)

    if args.export:
        store = ReviewStore(args.batch)
        path = store.export_json(args.export)
        stats = store.stats()
        print(f"Exported {stats['reviewed']} review(s) to {path}")
        print(f"Verdicts: {stats['verdicts']}")
        print(f"Tags: {stats['tags']}")
        print(
            f"Validator agreement: {stats['validator_agree']} agree, {stats['validator_disagree']} disagree"
        )
        return 0

    if args.revalidate:
        index = revalidate(args.batch)
        print(f"Revalidated {len(index.clips)} clips: {index.counts()}")

    from ..review.server import serve

    serve(args.batch, host=args.host, port=args.port, open_browser=not args.no_browser)
    return 0


def main() -> int:
    return run(_main)


if __name__ == "__main__":
    raise SystemExit(main())
