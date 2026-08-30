"""``synthmotion-preflight`` -- report on everything generation depends on."""

from __future__ import annotations

import argparse
import sys

from ..preflight import Status, run_preflight
from ._common import run


def _main() -> int:
    parser = argparse.ArgumentParser(
        prog="synthmotion-preflight",
        description="Check that the environment can generate motion, without downloading weights.",
    )
    parser.parse_args()

    report = run_preflight()
    print(report.format())

    failed = [r for r in report.results if r.status is Status.FAIL]
    if failed:
        print(
            f"\n{len(failed)} check(s) failed: {', '.join(r.name for r in failed)}.",
            file=sys.stderr,
        )
        return 1
    print("\nAll required checks passed.")
    return 0


def main() -> int:
    return run(_main)


if __name__ == "__main__":
    raise SystemExit(main())
