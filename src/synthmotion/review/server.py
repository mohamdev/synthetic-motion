"""Local HTTP server backing the motion review app.

Standard library only: no web framework, no build step, no new dependency. The
app is a single HTML file this server hands out, plus a small JSON API.

It binds to loopback by default and is a review tool for a trusted local batch,
not a service. It is not hardened for exposure to a network.
"""

from __future__ import annotations

import json
import logging
import threading
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from ..batch import BatchIndex, load_batch
from ..errors import ConfigurationError
from ..motion.types import MotionSequence
from ..semantics.catalog import DEFAULT_CATALOG
from ..validation.signals import compute_series, resolve_anatomy
from .store import REVIEW_TAGS, ReviewRecord, ReviewStore, ReviewVerdict

log = logging.getLogger(__name__)

APP_HTML = Path(__file__).with_name("app.html")

#: Joint positions are rounded before serialising. Millimetre precision is far
#: beyond what a review viewer can show and roughly halves the payload.
POSITION_DECIMALS = 3


def clip_payload(index: BatchIndex, clip_id: str) -> dict[str, Any]:
    """Everything the viewer needs to render and judge one clip.

    Finger joints are dropped: 50 of SOMA's 77 joints are fingers, which are
    noise at review scale and most of the payload.
    """
    record = index.clip(clip_id)
    motion = index.load_motion(clip_id)
    return {
        "clip_id": clip_id,
        "prompt": record.prompt,
        "seed": record.seed,
        "spec": record.spec.to_dict(),
        "report": record.report.to_dict() if record.report else None,
        "fps": motion.fps,
        "num_frames": motion.num_frames,
        "up_axis": motion.up_axis,
        **skeleton_payload(motion),
    }


def skeleton_payload(motion: MotionSequence) -> dict[str, Any]:
    """Reduced joint positions, bone topology and per-frame signal series."""
    keep = list(motion.skeleton.body_joints())
    remap = {joint: position for position, joint in enumerate(keep)}
    bones = [
        [remap[parent], remap[child]]
        for parent, child in motion.skeleton.bones()
        if parent in remap and child in remap
    ]
    positions = motion.joints_3d[:, keep].round(POSITION_DECIMALS)

    anatomy = resolve_anatomy(motion)
    series = compute_series(motion, anatomy)

    # Left/right colouring is derived from the hierarchy, not from joint names:
    # everything below the left hip or left shoulder is left, and likewise right.
    sides = ["c"] * len(keep)
    for label, roots in (
        ("l", (anatomy.left_hip, anatomy.left_shoulder)),
        ("r", (anatomy.right_hip, anatomy.right_shoulder)),
    ):
        for start in roots:
            if start is None:
                continue
            for joint in motion.skeleton.descendants(start):
                if joint in remap:
                    sides[remap[joint]] = label

    return {
        "joint_names": [motion.skeleton.joint_names[j] for j in keep],
        "bones": bones,
        "sides": sides,
        "root": remap.get(motion.skeleton.root_index, 0),
        "positions": positions.tolist(),
        "series": series.to_dict(),
    }


def index_payload(index: BatchIndex, store: ReviewStore) -> dict[str, Any]:
    """The clip list, with validator verdicts and any existing human review."""
    reviews = store.latest()
    clips = []
    for record in index.clips:
        review = reviews.get(record.clip_id)
        clips.append(
            {
                "clip_id": record.clip_id,
                "prompt": record.prompt,
                "seed": record.seed,
                "spec_id": record.spec.spec_id,
                "actions": list(record.spec.actions),
                "tags": list(record.spec.tags),
                "verdict": record.verdict,
                "summary": record.report.summary() if record.report else "",
                "review": review.to_dict() if review else None,
            }
        )
    return {
        "batch": str(index.root),
        "counts": index.counts(),
        "clips": clips,
        "tags": [{"key": key, "help": help_text} for key, help_text in REVIEW_TAGS],
        "stats": store.stats(),
        "actions": sorted(DEFAULT_CATALOG.keys),
    }


class ReviewHandler(BaseHTTPRequestHandler):
    """Request handler. The batch and store are attached to the server."""

    server_version = "synthmotion-review"
    # Narrowed from BaseServer: ReviewServer carries the batch and review store.
    server: ReviewServer

    # -- plumbing -----------------------------------------------------------

    def log_message(self, format: str, *args: Any) -> None:
        log.debug("%s - %s", self.address_string(), format % args)

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload: Any, status: int = 200) -> None:
        self._send(status, json.dumps(payload).encode("utf-8"), "application/json")

    def _error(self, status: int, message: str) -> None:
        self._send_json({"error": message}, status=status)

    # -- routes -------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        path = urlparse(self.path).path
        try:
            if path in ("/", "/index.html"):
                self._send(200, _app_html(), "text/html; charset=utf-8")
            elif path == "/api/index":
                self._send_json(index_payload(self.server.batch, self.server.store))
            elif path.startswith("/api/clip/"):
                clip_id = unquote(path[len("/api/clip/") :])
                self._send_json(clip_payload(self.server.batch, clip_id))
            elif path == "/api/stats":
                self._send_json(self.server.store.stats())
            else:
                self._error(404, f"No route {path}")
        except KeyError as exc:
            self._error(404, str(exc))
        except Exception as exc:  # noqa: BLE001 - one bad clip must not kill the server
            log.exception("Error handling %s", path)
            self._error(500, f"{type(exc).__name__}: {exc}")

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        path = urlparse(self.path).path
        if path != "/api/review":
            self._error(404, f"No route {path}")
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length) or b"{}")
            record = ReviewRecord(
                clip_id=str(data["clip_id"]),
                verdict=ReviewVerdict(data["verdict"]),
                tags=tuple(data.get("tags") or ()),
                comment=str(data.get("comment", "")),
                reviewer=str(data.get("reviewer", "")),
                validator_verdict=data.get("validator_verdict"),
                spec_id=data.get("spec_id"),
            )
            self.server.store.append(record)
            self._send_json({"ok": True, "stats": self.server.store.stats()})
        except (KeyError, ValueError, ConfigurationError) as exc:
            self._error(400, f"{type(exc).__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            log.exception("Error saving review")
            self._error(500, f"{type(exc).__name__}: {exc}")


@lru_cache(maxsize=1)
def _app_html() -> bytes:
    if not APP_HTML.is_file():
        raise ConfigurationError(
            f"Review app is missing at {APP_HTML}. The package installation looks incomplete."
        )
    return APP_HTML.read_bytes()


class ReviewServer(ThreadingHTTPServer):
    """HTTP server carrying the batch and review store."""

    daemon_threads = True

    def __init__(self, address: tuple[str, int], batch: BatchIndex, store: ReviewStore) -> None:
        super().__init__(address, ReviewHandler)
        self.batch = batch
        self.store = store


def serve(
    batch_dir: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    """Serve the review app for a batch until interrupted.

    Args:
        batch_dir: Directory written by ``synthmotion-batch``.
        host: Interface to bind. Loopback by default.
        port: Port to bind. ``0`` picks a free one.
        open_browser: Open the app in the default browser once serving.
    """
    index = load_batch(batch_dir)
    if not index.clips:
        raise ConfigurationError(f"Batch {batch_dir} contains no clips to review.")
    store = ReviewStore(index.root)

    server = ReviewServer((host, port), index, store)
    url = f"http://{host}:{server.server_address[1]}/"
    reviewed = len(store.latest())

    print(f"Review app:  {url}")
    print(f"Batch:       {index.root}  ({len(index.clips)} clips, {reviewed} already reviewed)")
    print(f"Verdicts:    {index.counts()}")
    print("Ctrl-C to stop.")

    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        server.shutdown()
        server.server_close()
        stats = store.stats()
        print(f"Reviewed {stats['reviewed']} clip(s): {stats['verdicts']}")
        if stats["validator_disagree"]:
            print(
                f"{stats['validator_disagree']} disagreement(s) with the validator "
                "-- those are the ones worth acting on."
            )
