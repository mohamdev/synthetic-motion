"""The review app's projection math, checked with node when it is available.

The viewer's 3D projection is the one piece of non-trivial logic in the app, and
a sign error there mirrors the image and silently swaps the left and right
limbs -- which is precisely the defect the left/right colouring exists to expose.
That bug shipped once; this test is why it will not ship again.

Skipped when node is not installed. The app itself needs no runtime.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[2] / "src" / "synthmotion" / "review" / "app.html"
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")


def _inline_script() -> str:
    scripts = re.findall(r"<script>(.*?)</script>", APP.read_text(), re.S)
    assert len(scripts) == 1, "expected exactly one inline script in the review app"
    return scripts[0]


def _run(snippet: str) -> str:
    script = _inline_script()
    body = script[script.index("function project(") : script.index("function drawScene()")]
    result = subprocess.run([NODE, "-e", body + "\n" + snippet], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_app_script_is_valid_javascript(tmp_path: Path) -> None:
    path = tmp_path / "app.js"
    path.write_text(_inline_script())
    result = subprocess.run([NODE, "--check", str(path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_projection_is_right_handed_and_not_mirrored() -> None:
    """World +X must be screen-right while depth increases along -Z.

    Both together are what makes the view right-handed. Satisfying only one
    produces a mirrored figure that still looks plausible until you notice the
    left and right limbs are swapped.
    """
    out = _run(
        """
        const cam = {az: 0, el: 0, dist: 5, target: [0, 1, 0]};
        const W = 800, H = 600;
        const right = project([1, 1, 0], cam, W, H);
        const up = project([0, 2, 0], cam, W, H);
        const near = project([1, 1, 0], cam, W, H);
        const far = project([1, 1, -3], cam, W, H);
        console.log(JSON.stringify({
          xRight: right[0] > W / 2,
          yUp: up[1] < H / 2,
          minusZIsFurther: far[2] > near[2],
          shrinks: Math.abs(far[0] - W/2) < Math.abs(near[0] - W/2),
        }));
        """
    )
    import json

    assert json.loads(out) == {
        "xRight": True,
        "yUp": True,
        "minusZIsFurther": True,
        "shrinks": True,
    }


def test_target_projects_to_the_screen_centre() -> None:
    out = _run(
        """
        const p = project([0, 1, 0], {az: 0.7, el: 0.3, dist: 5, target: [0, 1, 0]}, 800, 600);
        console.log(JSON.stringify([Math.round(p[0]), Math.round(p[1])]));
        """
    )
    assert out == "[400,300]"


def test_points_behind_the_camera_are_culled() -> None:
    # Without the cull they project to a mirrored ghost in front of the viewer.
    out = _run(
        """
        const cam = {az: 0, el: 0, dist: 5, target: [0, 1, 0]};
        console.log(String(project([0, 1, 6], cam, 800, 600) === null));
        """
    )
    assert out == "true"
