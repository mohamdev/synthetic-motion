"""``synthmotion-generate`` -- headless generation to an NPZ file.

Goes through :class:`~synthmotion.generators.kimodo.KimodoMotionGenerator`
rather than shelling out to ``kimodo_gen``: the point is to exercise our own
abstraction, so a regression in the adapter shows up here.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ..motion.types import MotionGenerationRequest
from ._common import add_generation_args, config_from_args, run, setup_logging


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="synthmotion-generate",
        description="Generate a motion clip with Kimodo and save it as NPZ.",
        epilog=(
            "Example:\n"
            '  synthmotion-generate --prompt "A person jumps vertically." \\\n'
            "      --duration 3 --seed 42 --output outputs/jump_001.npz"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_generation_args(parser)
    parser.add_argument(
        "--output", "-o", default="outputs/motion.npz", help="Output NPZ path. Default: outputs/motion.npz"
    )
    parser.add_argument(
        "--num-samples", type=int, default=1, help="Samples to draw. >1 writes name_00.npz, name_01.npz, ..."
    )
    parser.add_argument("--bvh", action="store_true", help="Also write a SOMA BVH next to the NPZ.")
    return parser.parse_args()


def _main() -> int:
    args = _parse_args()
    setup_logging(args.verbose)

    from ..generators.kimodo import KimodoMotionGenerator
    from ..io.npz import save_npz

    request = MotionGenerationRequest(
        prompt=args.prompt,
        duration_seconds=args.duration,
        seed=args.seed,
        num_samples=args.num_samples,
    )
    output = Path(args.output)

    with KimodoMotionGenerator(config_from_args(args)) as generator:
        motions = generator.generate_many(request)

    for index, motion in enumerate(motions):
        path = output if len(motions) == 1 else output.with_name(f"{output.stem}_{index:02d}.npz")
        written = save_npz(motion, path)
        print(
            f"{written}  [{motion.num_frames} frames @ {motion.fps:g} fps, "
            f"{motion.num_joints} joints, {motion.skeleton.name}]"
        )
        if args.bvh:
            from ..io.bvh import save_bvh

            print(f"{save_bvh(motion, written.with_suffix('.bvh'))}")
    return 0


def main() -> int:
    return run(_main)


if __name__ == "__main__":
    raise SystemExit(main())
