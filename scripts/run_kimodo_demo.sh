#!/usr/bin/env bash
# Launch NVIDIA's own interactive Kimodo demo, as a reference implementation.
#
# Use this when our Rerun viewer shows something suspicious: it renders the same
# checkpoint through upstream's tested visualisation, so it tells you whether a
# problem is in the model or in our code.
#
# Serves on http://127.0.0.1:7860
#
# Usage:  ./scripts/run_kimodo_demo.sh [extra kimodo_demo args...]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# shellcheck source=../kimodo.pin
source ./kimodo.pin

command -v kimodo_demo >/dev/null || {
    echo "ERROR: kimodo_demo not found. Run ./scripts/bootstrap_kimodo.sh first." >&2
    exit 1
}

# The official demo loads the text encoder eagerly at startup and dies with a
# ~100-line traceback when the gated Llama repo is not accessible. Check first
# so the actual problem is the first thing you read. Set FORCE=1 to skip.
if [[ "${FORCE:-0}" != "1" ]]; then
    if ! python -c "
import sys
from synthmotion.preflight import Status, check_text_encoder_access
result = check_text_encoder_access()
if result.status is Status.FAIL:
    print(result.format(), file=sys.stderr)
    sys.exit(1)
"; then
        echo >&2
        echo "The official Kimodo demo loads this text encoder at startup and will" >&2
        echo "fail. Fix the access above, or re-run with FORCE=1 to try anyway." >&2
        exit 1
    fi
fi

# Keep the 8B text encoder off the GPU: mandatory on a 12 GB card, harmless on
# a big one. Override by exporting TEXT_ENCODER_DEVICE before calling this.
export TEXT_ENCODER_DEVICE="${TEXT_ENCODER_DEVICE:-cpu}"
export TEXT_ENCODER_MODE="${TEXT_ENCODER_MODE:-local}"

echo "==> Kimodo interactive demo"
echo "    checkpoint          ${KIMODO_CHECKPOINT_REPO}"
echo "    TEXT_ENCODER_DEVICE ${TEXT_ENCODER_DEVICE}"
echo "    URL                 http://127.0.0.1:7860"
echo
echo "    In the UI, pick dataset 'Rigplay' + skeleton 'SOMA Human Body' + version v1.1"
echo "    to match the checkpoint synthmotion uses."
echo "    NPZ files written by synthmotion-generate load directly in this demo."
echo

exec kimodo_demo "$@"
