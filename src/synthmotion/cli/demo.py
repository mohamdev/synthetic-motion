"""``synthmotion-demo`` -- generate a motion and view it in Rerun.

The manual test loop for prompt iteration::

    synthmotion-demo --prompt "A person performs a deep squat with arms forward." \\
        --duration 4 --seed 42
"""

from __future__ import annotations

import argparse

from ..motion.types import MotionGenerationRequest
from ._common import add_generation_args, config_from_args, run, setup_logging


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="synthmotion-demo",
        description="Generate a motion with Kimodo and display it in the Rerun viewer.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_generation_args(parser)
    parser.add_argument("--save-npz", default=None, help="Also save the generated motion as NPZ.")
    parser.add_argument("--save-rrd", default=None, help="Also save a .rrd Rerun recording.")
    parser.add_argument(
        "--connect",
        default=None,
        metavar="URL",
        help="Connect to a running Rerun viewer (e.g. rerun+http://127.0.0.1:9876/proxy) "
        "instead of spawning one.",
    )
    parser.add_argument(
        "--no-spawn", action="store_true", help="Do not spawn a viewer (use with --save-rrd)."
    )
    return parser.parse_args()


def _main() -> int:
    args = _parse_args()
    setup_logging(args.verbose)

    # Fail on a missing viewer before spending minutes generating.
    from ..preflight import require_rerun

    require_rerun()

    from ..generators.kimodo import KimodoMotionGenerator
    from ..visualization.rerun_viewer import show

    request = MotionGenerationRequest(prompt=args.prompt, duration_seconds=args.duration, seed=args.seed)
    with KimodoMotionGenerator(config_from_args(args)) as generator:
        motion = generator.generate(request)

    print(
        f"Generated {motion.num_frames} frames @ {motion.fps:g} fps "
        f"({motion.duration_seconds:.2f} s), {motion.num_joints} joints on {motion.skeleton.name}."
    )
    if args.save_npz:
        from ..io.npz import save_npz

        print(f"Saved {save_npz(motion, args.save_npz)}")

    show(
        motion,
        save_path=args.save_rrd,
        spawn=not args.no_spawn,
        connect_url=args.connect,
    )
    return 0


def main() -> int:
    return run(_main)


if __name__ == "__main__":
    raise SystemExit(main())
