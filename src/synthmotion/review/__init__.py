"""Human review of generated motion: a local viewer plus a verdict store."""

from .store import REVIEW_TAGS, TAG_KEYS, ReviewRecord, ReviewStore, ReviewVerdict

__all__ = ["REVIEW_TAGS", "TAG_KEYS", "ReviewRecord", "ReviewStore", "ReviewVerdict"]


def __getattr__(name: str) -> object:
    # The server pulls in the batch and validation stack; keep the store cheap.
    if name == "serve":
        from .server import serve

        return serve
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
