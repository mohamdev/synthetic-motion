"""Argument and error handling shared by the command-line entry points."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable

from ..config import DEFAULT_DIFFUSION_STEPS, DEFAULT_MODEL_NAME, DEFAULT_TEXT_ENCODER_DEVICE, KimodoConfig
from ..errors import PreflightError, SynthMotionError


def add_generation_args(parser: argparse.ArgumentParser, *, prompt_required: bool = True) -> None:
    """Add the flags that map onto :class:`KimodoConfig` and the request.

    Args:
        prompt_required: False for commands that get their prompts from a
            corpus rather than the command line.
    """
    if prompt_required:
        parser.add_argument("--prompt", required=True, help="Text description of the motion to generate.")
    parser.add_argument(
        "--duration", type=float, default=4.0, help="Clip length in seconds (max 10). Default: 4."
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducible results.")
    parser.add_argument(
        "--model", default=DEFAULT_MODEL_NAME, help=f"Kimodo model name. Default: {DEFAULT_MODEL_NAME}."
    )
    parser.add_argument(
        "--diffusion-steps",
        type=int,
        default=DEFAULT_DIFFUSION_STEPS,
        help=f"DDIM denoising steps. Default: {DEFAULT_DIFFUSION_STEPS}. Use ~100 for final quality.",
    )
    parser.add_argument("--device", default=None, help="Device for the diffusion model. Default: auto.")
    parser.add_argument(
        "--text-encoder-device",
        default=DEFAULT_TEXT_ENCODER_DEVICE,
        help=(
            "Device for the 8B LLM2Vec text encoder. Default: "
            f"{DEFAULT_TEXT_ENCODER_DEVICE} (required on a 12 GB card; 'cuda' needs ~20 GB)."
        ),
    )
    parser.add_argument(
        "--text-encoder-url",
        default=None,
        help="Use a running `kimodo_textencoder` service at this URL instead of loading it in-process.",
    )
    parser.add_argument("--cfg-type", default="separated", choices=["separated", "regular", "nocfg"])
    parser.add_argument("--text-cfg-weight", type=float, default=2.0)
    parser.add_argument("--constraint-cfg-weight", type=float, default=2.0)
    parser.add_argument(
        "--no-postprocess",
        action="store_true",
        help="Disable Kimodo's foot-skate and constraint cleanup.",
    )
    parser.add_argument(
        "--stub-text-encoder",
        action="store_true",
        help=(
            "DIAGNOSTIC ONLY. Replace the gated Llama text encoder with deterministic noise "
            "to exercise the pipeline. Output is structurally valid but semantically meaningless."
        ),
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Log progress to stderr.")


def config_from_args(args: argparse.Namespace) -> KimodoConfig:
    """Build a :class:`KimodoConfig` from parsed generation arguments."""
    return KimodoConfig(
        model_name=args.model,
        device=args.device,
        text_encoder_device=args.text_encoder_device,
        text_encoder_mode="api" if args.text_encoder_url else "local",
        text_encoder_url=args.text_encoder_url,
        diffusion_steps=args.diffusion_steps,
        cfg_type=args.cfg_type,
        text_cfg_weight=args.text_cfg_weight,
        constraint_cfg_weight=args.constraint_cfg_weight,
        post_processing=not args.no_postprocess,
        allow_stub_text_encoder=args.stub_text_encoder,
    )


def setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    # httpx narrates every Hugging Face API call at INFO; not useful here.
    logging.getLogger("httpx").setLevel(logging.WARNING)


def run(main_fn: Callable[[], int]) -> int:
    """Run ``main_fn``, turning our own exceptions into readable messages.

    Only :class:`SynthMotionError` is caught. Anything else is a bug and keeps
    its traceback.
    """
    try:
        return main_fn()
    except PreflightError as exc:
        print(f"\nsynthmotion: {exc}\n", file=sys.stderr)
        return 2
    except SynthMotionError as exc:
        print(f"\nsynthmotion: {exc}\n", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
