#!/usr/bin/env bash
# Clone and install the pinned Kimodo revision.
#
# Kimodo stays a third-party dependency: it is cloned into third_party/ (which
# is gitignored) and pip-installed non-editable, so its source never mixes with
# ours but is still on disk for reading and debugging.
#
# Usage:  ./scripts/bootstrap_kimodo.sh [--no-demo]
#
#   --no-demo   skip the [demo] extra (viser), which pulls a large web bundle.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# shellcheck source=../kimodo.pin
source ./kimodo.pin

CLONE_DIR="third_party/kimodo"
EXTRAS="[demo]"
[[ "${1:-}" == "--no-demo" ]] && EXTRAS=""

echo "==> Kimodo ${KIMODO_GIT_REV} (${KIMODO_GIT_REV_DATE})"

for tool in git cmake g++; do
    command -v "$tool" >/dev/null || {
        echo "ERROR: '$tool' is required (Kimodo builds a C++ MotionCorrection extension)." >&2
        exit 1
    }
done

if [[ -d "$CLONE_DIR/.git" ]]; then
    echo "==> Updating existing clone in $CLONE_DIR"
    git -C "$CLONE_DIR" fetch --quiet origin
else
    echo "==> Cloning $KIMODO_REPO_URL into $CLONE_DIR"
    mkdir -p third_party
    git clone --quiet "$KIMODO_REPO_URL" "$CLONE_DIR"
fi

git -C "$CLONE_DIR" checkout --quiet "$KIMODO_GIT_REV"
echo "==> Checked out $(git -C "$CLONE_DIR" rev-parse HEAD)"

echo "==> pip install ./${CLONE_DIR}${EXTRAS}"
pip install "./${CLONE_DIR}${EXTRAS}"

echo
echo "==> Done. Verify with:"
echo "    synthmotion-preflight"
