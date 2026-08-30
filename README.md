# synthmotion

Synthetic human motion and perception dataset generation.

Structured intent -> [NVIDIA Kimodo](https://github.com/nv-tlabs/kimodo) motion
diffusion -> a canonical `MotionSequence` -> automatic validation -> human review.
Later stages (retargeting, rendering, dataset packaging) consume the same
`MotionSequence`.

Research context and rationale: **[PROJECT_CONTEXT.md](PROJECT_CONTEXT.md)**.
Module layout: [ARCHITECTURE.md](ARCHITECTURE.md).
Licences: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

---

## Requirements

| | |
| --- | --- |
| OS | Linux (developed on Ubuntu 24.04) |
| Python | 3.12 (3.10+ supported) |
| GPU | NVIDIA, >= 4 GB VRAM. Tested on RTX 4070 12 GB |
| System tools | `git`, `cmake`, `g++` (Kimodo builds a C++ extension) |
| Disk | ~15 GB: Kimodo checkpoint 1.2 GB, text encoder ~16 GB if used |
| RAM | 32 GB recommended — the text encoder runs on CPU by default |
| Hugging Face | an account with access to `meta-llama/Meta-Llama-3-8B-Instruct` |

## Setup

### 1. Environment

```bash
conda create -y -n synthetic-motion python=3.12
conda activate synthetic-motion
```

### 2. Install

`pip install -e .` first, then bootstrap Kimodo — the bootstrap installs a
suitable PyTorch as one of Kimodo's dependencies, so there is no separate torch
step.

```bash
cd /path/to/synthetic-motion
pip install -e ".[viz,dev]"
./scripts/bootstrap_kimodo.sh
```

`bootstrap_kimodo.sh` clones Kimodo at the revision pinned in
[`kimodo.pin`](kimodo.pin) into `third_party/kimodo` (gitignored) and installs
it. Kimodo stays a third-party dependency; its source never mixes with ours.

Verify CUDA:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# torch 2.13.0+cu130 True NVIDIA GeForce RTX 4070
```

If PyTorch comes up without CUDA, install a build matching your driver:

```bash
pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu124
```

### 3. Hugging Face

Kimodo's text encoder (LLM2Vec) loads its base weights from the **gated**
`meta-llama/Meta-Llama-3-8B-Instruct`.

1. Open <https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct> and accept
   the Llama 3 Community License. Grants are usually near-instant.
2. Log in with the account that was granted access:

```bash
hf auth login          # or: export HF_TOKEN=hf_...
hf auth whoami         # confirm it is the right account
```

Never commit a token. `.env` is gitignored; `.env.example` lists variable names
only.

### 4. Check

```bash
synthmotion-preflight
```

```
[ ok ] python: Python 3.12.14
[ ok ] cuda: NVIDIA GeForce RTX 4070, 11.6 GB VRAM, torch 2.13.0+cu130 (cuda 13.0) -- keep TEXT_ENCODER_DEVICE=cpu (the default) on this card.
[ ok ] kimodo: importable from .../site-packages/kimodo/__init__.py @ 1aece8c124d7
[ ok ] hf-auth: authenticated as <you>
[ ok ] text-encoder-access: meta-llama/Meta-Llama-3-8B-Instruct readable
[ ok ] checkpoint: nvidia/Kimodo-SOMA-RP-v1.1 @ 6c9233af1180
[ ok ] rerun: rerun-sdk 0.36.3
```

Every failure prints what to do about it. Model weights download automatically
on first generation (1.13 GB checkpoint, plus ~16 GB text encoder).

---

## Usage

### Interactive demo (Rerun)

```bash
synthmotion-demo \
    --prompt "A person performs a deep squat with both arms extended forward." \
    --duration 4 \
    --seed 42
```

Opens the Rerun viewer with the animated skeleton, bones, root trajectory, a
floor grid, foot-contact markers and a metadata panel. Scrub the `frame`
timeline to step through.

```bash
# save a shareable recording, and the motion itself
synthmotion-demo --prompt "A person walks forward." --duration 4 \
    --save-rrd outputs/walk.rrd --save-npz outputs/walk.npz

# headless (CI, remote box)
synthmotion-demo --prompt "..." --no-spawn --save-rrd outputs/walk.rrd

# attach to a viewer you already have open
synthmotion-demo --prompt "..." --connect rerun+http://127.0.0.1:9876/proxy
```

Equivalent to `python -m synthmotion.cli.demo`.

### Headless generation

```bash
synthmotion-generate \
    --prompt "A person jumps vertically and lands on both feet." \
    --duration 3 \
    --seed 42 \
    --output outputs/jump_001.npz
```

```bash
synthmotion-generate --prompt "..." --num-samples 4 --output outputs/walk.npz  # walk_00.npz ...
synthmotion-generate --prompt "..." --bvh                                      # also write BVH
synthmotion-generate --prompt "..." --diffusion-steps 100                      # final quality
```

This goes through `KimodoMotionGenerator`, not through Kimodo's CLI — the point
is to exercise our own abstraction.

### Python

```python
from synthmotion import KimodoConfig, MotionGenerationRequest
from synthmotion.generators import KimodoMotionGenerator
from synthmotion.io import save_npz

# The model loads once and is reused for every prompt.
with KimodoMotionGenerator(KimodoConfig(diffusion_steps=30)) as generator:
    for prompt in ["A person walks forward.", "A person sits down."]:
        motion = generator.generate(MotionGenerationRequest(prompt=prompt, duration_seconds=4.0, seed=42))
        print(motion.joints_3d.shape)  # (120, 77, 3)
        print(motion.foot_contacts.shape)  # (120, 6)
        print(motion.metadata.model_revision)  # checkpoint commit sha
        save_npz(motion, f"outputs/{prompt[:20]}.npz")
```

`motion` exposes `joints_3d`, `local_rotations`, `global_rotations`,
`root_positions`, `smooth_root_positions`, `foot_contacts`, `root_heading`,
`skeleton` and `metadata`. Shapes are documented in
`src/synthmotion/motion/types.py`.

### Useful flags

| Flag | Default | Notes |
| --- | --- | --- |
| `--duration` | 4.0 | seconds; Kimodo's maximum is 10 |
| `--diffusion-steps` | 30 | 30 for iteration, ~100 for final quality |
| `--seed` | none | required for reproducible clips |
| `--text-encoder-device` | `cpu` | **keep `cpu` on a 12 GB card**; `cuda` needs ~20 GB |
| `--text-encoder-url` | none | use a running `kimodo_textencoder` service |
| `--no-postprocess` | off | disables Kimodo's foot-skate cleanup |
| `-v` | off | progress logging to stderr |

---

## Generating a dataset batch

The loop this repository exists for: describe motions structurally, generate
them, let the validator flag the ones that did not come out right, and review
what it flags.

### 1. See what the catalog can ask for

```bash
synthmotion-corpus --actions          # 47 actions, their axes and checks
synthmotion-corpus --preset core      # the prompts a corpus expands to
synthmotion-corpus --preset full | wc -l
```

Actions live in [`semantics/catalog.py`](src/synthmotion/semantics/catalog.py).
Each one owns its attribute axes, its prompt template, and the measurable
expectations a correct performance must satisfy. Adding an action is data.

### 2. Generate and validate a batch

```bash
synthmotion-batch --preset core --limit 40 --seeds 0 1 --out outputs/batch01
```

Each clip is generated, validated and indexed. Multi-phase specs
(`squat → jump → idle`) are generated as **separate prompt segments**, and each
phase is checked over the frames it was asked to occupy. Re-running skips clips
that already exist, so an interrupted batch resumes.

```
[1/13] FAIL     jump_squat-deep__s0
[2/13] pass     squat-forward-deep__s0
...
Validator: {'fail': 3, 'pass': 6, 'suspect': 4}
```

### 3. Review what it flagged

```bash
synthmotion-review outputs/batch01
```

Opens a local browser app: 3D skeleton with orbit and scrub, a phase-banded
timeline plotting root height, foot contacts and airborne frames, the validator's
findings per phase, and a verdict form.

| key | action |
| --- | --- |
| `space` | play / pause |
| `←` `→` | step a frame (`shift` for 10) |
| `j` `k` | previous / next clip |
| `1` `2` `3` | clean / poor / unusable |
| `ctrl+enter` | save and advance |
| `r` | reset the camera |

Two tags matter most, because they point at different fixes:

- **`mislabelled`** — the motion is fine, the validator is wrong. Move a
  threshold in the catalog, then re-check the whole batch without regenerating:
  `synthmotion-review outputs/batch01 --revalidate`
- **`missing_action` / `wrong_action`** — the motion is genuinely wrong. Change
  the prompt phrasing in the catalog and regenerate.

### 4. Export the review data

```bash
synthmotion-review outputs/batch01 --export outputs/batch01/reviews.json
```

Reports verdict counts, tag counts, and how often the human and the validator
disagreed. Disagreements are the signal worth acting on.

### 5. Search for a better phrasing

When review says the model did the wrong thing (`missing_action`, `wrong_action`)
rather than that the check was wrong (`mislabelled`), the fix is usually the
prompt, not the threshold:

```bash
synthmotion-prompt-search jump_squat --seeds 0 1 2 --dry-run   # what it would try
synthmotion-prompt-search jump_squat march --seeds 0 1 2 -v
```

It generates every meaning-preserving rewrite of the action's own prompt, scores
each with that action's own expectations, and ranks them. Nothing is written back
to the catalog — it prints the winner and leaves the edit to you.

Two rules keep this honest:

- **Variants never drop a modifier.** A rewrite that turned "deep squat" into
  "squat" would raise the pass rate by asking for less, which is label
  corruption, not prompt repair.
- **Run it after fixing sampling, never before.** At 30 denoising steps `march`
  and `turn_in_place` looked like prompt failures; at 100 they score 3/3 on every
  phrasing. Searching first would have "fixed" prompts that were never broken.

Confirm a winner over at least six seeds before promoting it to `template` in
[catalog.py](src/synthmotion/semantics/catalog.py). Weaker candidates belong in
that action's `alt_templates`, which the search tries alongside the generated
ones.

### Validation, briefly

Verdicts are **PASS / SUSPECT / FAIL**:

- **FAIL** — the defining event is absent. No flight phase in a jump, no depth in
  a squat, no travel in a walk.
- **SUSPECT** — right action, debatable degree; or something could not be
  measured. This is the review queue.
- Signals are ratios and rates (`root_height_ratio`, `mean_speed_mps`), never
  raw metres or totals, so a bound holds across body sizes and clip lengths.

Thresholds are provisional and meant to be corrected by review data.

---

## Testing

```bash
# unit — no GPU, no weights, no network (~2 s)
pytest

# integration — downloads the checkpoint, uses the GPU
pytest -m integration -v

# lint, format, types
ruff check . && ruff format --check . && mypy
```

Integration tests come in two tiers: pipeline tests that run with a stub text
encoder, and semantic tests that need the gated Llama grant and skip themselves
with a reason when it is missing. See `tests/integration/README.md`.

---

## Reference: the official Kimodo demo

When our viewer shows something suspicious, render the same checkpoint through
NVIDIA's own tested UI to find out whether the problem is the model or our code:

```bash
./scripts/run_kimodo_demo.sh      # http://127.0.0.1:7860
```

In the UI select dataset **Rigplay**, skeleton **SOMA Human Body**, version
**v1.1** to match what synthmotion uses. NPZ files written by
`synthmotion-generate` load directly in that demo — we write Kimodo's own array
names.

The demo loads the text encoder eagerly at startup, so it needs the Llama grant
even to open. The launcher checks that first and prints the six-line reason
instead of upstream's ~100-line traceback; `FORCE=1 ./scripts/run_kimodo_demo.sh`
skips the check.

---

## Troubleshooting

**`no access to the gated base model meta-llama/Meta-Llama-3-8B-Instruct`**
Accept the licence at the URL in step 3 and confirm `hf auth whoami` shows the
account that was granted access.

**CUDA out of memory**
Ensure `--text-encoder-device cpu` (the default). The 8B text encoder needs
~17 GB on GPU; the diffusion model alone uses ~1.2 GB.

**Working without the Llama grant**
`--stub-text-encoder` replaces the text encoder with deterministic noise. It
exercises the whole pipeline but the output does **not** follow the prompt, and
is tagged `stub_text_encoder: True`. Diagnostics only.

**`kimodo_demo` / `kimodo_gen` not found**
Run `./scripts/bootstrap_kimodo.sh`.

**Kimodo fails to build**
It compiles a C++ extension: `sudo apt install cmake g++`.

**A tqdm bar appears without `-v`**
Upstream gap at the pinned revision: `Kimodo._multiprompt` does not forward its
`progress_bar` argument. Cosmetic.

## Layout

```
src/synthmotion/
  motion/        canonical types: MotionSequence, SkeletonDefinition
  semantics/     SemanticMotionSpec, action catalog, corpus expansion
  validation/    kinematic signals, MotionValidator, reports
  review/        review store, local server, browser app
  generators/    the Kimodo adapter (the only module that imports kimodo)
  io/  visualization/  cli/
tests/unit/          fast, no GPU        tests/integration/  opt-in, GPU
scripts/             bootstrap + official demo launcher
third_party/kimodo/  pinned external dependency (gitignored)
outputs/             generated artifacts (gitignored)
kimodo.pin           the exact tested Kimodo revision and checkpoint
```
