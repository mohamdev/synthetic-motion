"""Interchange formats for motion clips (debug artifacts, not the dataset format)."""

from .npz import FORMAT_VERSION, load_npz, save_npz

__all__ = ["FORMAT_VERSION", "load_npz", "save_npz"]


def __getattr__(name: str) -> object:
    # save_bvh needs torch + kimodo; keep the NPZ path import-light.
    if name == "save_bvh":
        from .bvh import save_bvh

        return save_bvh
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
