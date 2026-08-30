# ARCHITECTURE

Software architecture and internal interfaces. For *why* the project exists and
why these choices were made, see [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md).

## The one rule

```
                                    ┌─ everything below this line is
  Kimodo ──▶ KimodoMotionGenerator ─┤  Kimodo-agnostic and torch-free
                                    │
                                    ▼
                            MotionSequence  (NumPy, validated)
                                    │
        ┌───────────────┬───────────┼───────────────┬────────────────┐
        ▼               ▼           ▼               ▼                ▼
   MotionValidator  Retargeting  Renderer      NPZ / BVH        Rerun viewer
     (future)        (future)   (future)      (implemented)    (implemented)
```

`generators/kimodo.py` is the **only** module on the generation path that
imports `kimodo`. Everything downstream consumes `MotionSequence`.

Two corollaries, both load-bearing:

- A future Omniverse renderer never imports Kimodo. It takes a `MotionSequence`.
- Swapping the motion model means writing one new `MotionGenerator`.

## Layout

```
src/synthmotion/
├── __init__.py              public surface; lazy KimodoMotionGenerator import
├── config.py                KimodoConfig
├── errors.py                exception hierarchy
├── pins.py                  reads kimodo.pin
├── preflight.py             environment checks
├── batch.py                 generate + validate + index a corpus of clips
├── motion/                  ── the contract ──
│   ├── types.py             MotionSequence, MotionGenerationRequest, PromptSegment
│   ├── skeleton.py          SkeletonDefinition (+ hierarchy queries)
│   └── generator.py         MotionGenerator (ABC)
├── semantics/               ── what we asked for ──
│   ├── spec.py              SemanticMotionSpec, MotionPhase
│   ├── taxonomy.py          ActionDefinition, AttributeAxis, Expectation, ActionCatalog
│   ├── catalog.py           the 47-action catalog (data)
│   ├── corpus.py            combinatorial expansion into specs
│   ├── paraphrase.py        meaning-preserving prompt rewrites
│   └── search.py            rank phrasings by validator score
├── validation/              ── did we get it? ──
│   ├── signals.py           Anatomy, SignalSeries, compute_signals
│   ├── report.py            Finding, PhaseReport, ValidationReport, Verdict
│   └── validator.py         MotionValidator
├── review/                  ── ask a human ──
│   ├── store.py             ReviewRecord, ReviewStore (append-only JSONL)
│   ├── server.py            stdlib HTTP server + JSON API
│   └── app.html             the browser review app (self-contained)
├── generators/              ── backends ──
│   ├── kimodo.py            KimodoMotionGenerator  (the adapter)
│   ├── kimodo_skeleton.py   Kimodo skeleton -> SkeletonDefinition
│   └── text_encoder.py      StubTextEncoder (diagnostics)
├── io/
│   ├── npz.py               save_npz / load_npz
│   └── bvh.py               save_bvh (delegates to Kimodo)
├── visualization/
│   └── rerun_viewer.py      log_motion / show
└── cli/
    ├── _common.py           shared args and error handling
    ├── preflight.py  generate.py  demo.py
    ├── corpus.py     batch.py     review.py
    └── prompt_search.py
```

Import direction: `semantics/` knows nothing about `validation/` (only the
signal *names* it references); `validation/` depends on `semantics/` for the
expectations; `review/` depends on both plus `batch`. Nothing below `motion/`
imports upward.

Import direction is strictly downward: `motion/` imports nothing from
`generators/`, `io/`, `visualization/` or `cli/`.

## Core types

### `MotionSequence`

Frozen dataclass, all arrays `float32` NumPy, validated in `__post_init__`.

| Field | Shape | |
| --- | --- | --- |
| `joints_3d` | `[T, J, 3]` | world-space positions, metres |
| `local_rotations` | `[T, J, 3, 3]` | parent-relative |
| `global_rotations` | `[T, J, 3, 3]` | world-space |
| `root_positions` | `[T, 3]` | actual root joint |
| `smooth_root_positions` | `[T, 3]` | optional; model's smoothed root |
| `foot_contacts` | `[T, C]` | optional |
| `root_heading` | `[T, 2]` | optional |
| `skeleton` | | `SkeletonDefinition` |
| `metadata` | | `GenerationMetadata` |
| `up_axis` | | `"y"` for Kimodo/SOMA |

Derived: `num_frames`, `num_joints`, `fps`, `duration_seconds`, `timestamps`,
`joints_for(group)`.

Validation rejects wrong rank, wrong trailing dimensions, mismatched frame
counts, joint counts that disagree with the skeleton, contact-channel counts
that disagree with the skeleton, NaN/Inf, and metadata that contradicts the
arrays. Constructing an invalid motion is impossible, so no consumer needs
defensive checks.

### `SkeletonDefinition`

`name`, `joint_names`, `parents` (`-1` for root), `groups`, `contact_channels`.

**Resolve joints through this, never by index literal.**

```python
skeleton.index("LeftFoot")  # name -> index
skeleton.group("left_foot")  # semantic group -> indices
skeleton.bones()  # (parent, child) pairs
skeleton.bone_segments(joints)  # [B, 2, 3] for one frame
```

Canonical group keys live in `motion/skeleton.py`: `root`, `left_foot`,
`right_foot`, `feet`, `left_hand`, `right_hand`, `hands`, `hips`, `head`.
Adapters populate what applies; consumers must tolerate a missing group
(`group()` returns `()`).

This is the mechanism that stops validation, retargeting, keypoint conversion
and rendering from each growing their own joint map.

### `MotionGenerationRequest`

`prompt`, `duration_seconds`, `seed`, `num_samples`, `semantics`. Validated:
non-empty prompt, positive finite duration within the model's 10 s limit,
`num_samples >= 1`, uint32 seed. `num_frames(fps)` does the conversion.

`semantics` is an inert pass-through today; it is where `SemanticMotionSpec`
attaches later.

### `GenerationMetadata`

Full provenance (see PROJECT_CONTEXT §6). **Extend via `extra`, not new
fields** — `with_extra()` merges without mutating, and unknown keys survive a
serialization round-trip. That is what keeps old NPZ files readable when the
renderer and scene stages start adding their own provenance.

### `MotionGenerator` (ABC)

```python
class MotionGenerator(ABC):
    @property
    @abstractmethod
    def fps(self) -> float: ...

    @abstractmethod
    def generate(self, request) -> MotionSequence: ...

    def generate_many(self, request) -> list[MotionSequence]: ...
    def close(self) -> None: ...

    # context manager
```

Implementations load lazily and keep the model alive across calls. Downstream
code depends on this ABC, never on a concrete backend.

## The Kimodo adapter

`KimodoMotionGenerator` is where every Kimodo-specific fact is quarantined.

**Loading.** `load()` runs preflight, sets the environment variables Kimodo
reads (`TEXT_ENCODER_DEVICE`, `TEXT_ENCODER_MODE`, `TEXT_ENCODER_URL`,
`HF_HOME`) — which must happen *before* `kimodo.load_model`, because Kimodo
builds its text encoder from `os.environ` at construction time — then loads
once and caches. `close()` drops the model and empties the CUDA cache.

**Generation.** Calls `model(...)` with `multi_prompt=True`, matching what
`kimodo_gen` does, so our path and the reference CLI stay comparable.

**Output mapping.**

| Kimodo key | `MotionSequence` field |
| --- | --- |
| `posed_joints` | `joints_3d` |
| `local_rot_mats` | `local_rotations` |
| `global_rot_mats` | `global_rotations` |
| `root_positions` | `root_positions` |
| `smooth_root_pos` | `smooth_root_positions` |
| `foot_contacts` | `foot_contacts` |
| `global_root_heading` | `root_heading` |

Kimodo squeezes the sample axis away for a single unbatched sample; the adapter
re-adds it so the ambiguity never leaks. Missing required keys raise a typed
error naming the pinned revision, because that is what a changed upstream output
format looks like.

**Skeleton.** `kimodo_skeleton.py` builds `SkeletonDefinition` from the live
Kimodo object — `bone_order_names`, `joint_parents`, `root_idx`, the
`*_joint_names` group attributes. Nothing is transcribed. It reads
`model.output_skeleton` (the 77-joint variant the model emits), not
`model.skeleton` (the 30-joint variant it works in internally).

Contact channels are named after the joints they belong to, derived as
`left_foot_joint_names + right_foot_joint_names`, which is exactly the order
Kimodo emits. That works for both the 4-channel (30-joint) and 6-channel
(77-joint) skeletons without a special case, and lets consumers map a contact
back to a joint via `skeleton.index(channel)`.

**Provenance.** The checkpoint revision recorded is the sha of the snapshot
*actually on disk* — Kimodo downloads from `main` without pinning, so recording
`kimodo.pin`'s hoped-for value would be a lie.

## Configuration

`KimodoConfig` is a frozen dataclass. No config framework, no YAML layer; add
one when a second backend needs it.

Notable fields: `model_name` (defaults to the pinned checkpoint),
`device`, `text_encoder_device` (kept separate because it dominates VRAM),
`text_encoder_mode` (`local` | `api`), `text_encoder_url`, `diffusion_steps`,
`cfg_type` / `text_cfg_weight` / `constraint_cfg_weight`, `post_processing`,
`cache_dir`, `allow_stub_text_encoder`.

`cfg_weights` returns the shape Kimodo expects per `cfg_type`: two floats for
`separated`, one for `regular`, `None` for `nocfg`.

## Errors and preflight

```
SynthMotionError
├── ConfigurationError      bad request or config
├── ValidationError         array shape / dtype / finiteness
└── PreflightError          missing precondition; carries `remediation`
    ├── KimodoNotInstalledError
    ├── CheckpointUnavailableError
    ├── TextEncoderAccessError
    └── VisualizationUnavailableError
```

`preflight.py` runs independent checks (python, cuda, kimodo, hf-auth,
text-encoder-access, checkpoint, rerun), each returning `ok` / `warn` / `fail`
plus remediation. `run_preflight()` never raises; `require_generation_ready()`
escalates a failure to the matching typed error and is called on the load path.

The CLIs catch only `SynthMotionError`. Anything else is a bug and keeps its
traceback.

## I/O

NPZ is **interchange and debugging, not the dataset format**. Keep the three
levels distinct:

1. runtime — `MotionSequence`
2. interchange — NPZ, BVH
3. dataset — not designed yet, deliberately

Our NPZ uses Kimodo's array names plus `synthmotion_metadata`,
`synthmotion_skeleton` (JSON strings) and `synthmotion_format_version`. Kimodo
ignores the extras, so our files open in the official demo; `load_npz` rejects a
plain Kimodo NPZ rather than inventing provenance it does not have.

BVH export delegates to `kimodo.exports.bvh.save_motion_bvh` (SOMA only). We do
not reimplement rest-pose conventions.

## Visualisation

`visualization/rerun_viewer.py` consumes only canonical types. Entity paths:

```
motion/metadata                    generation parameters (static)
motion/world/floor                 ground grid (static)
motion/world/root_trajectory       path travelled so far
motion/skeleton/joints             points, coloured by semantic group
motion/skeleton/bones              line segments
motion/skeleton/contacts           markers on joints in contact
motion/plots/contacts/<channel>    per-channel contact signal
motion/plots/root_height           root height over time
```

Left limbs blue, right orange, root yellow, head green — mirrored-limb bugs are
the most common retargeting failure and this makes them visible immediately.
The floor grid is not decoration: without a static world reference you cannot
tell root translation from camera drift.

## Reference tooling

`scripts/run_kimodo_demo.sh` launches NVIDIA's own demo against the same
checkpoint, for deciding whether a suspicious result is ours or the model's. It
runs `check_text_encoder_access()` first, because upstream loads the text
encoder eagerly at startup and fails with ~100 lines of traceback when the gated
repo is unavailable.

## The semantic loop

```
   catalog (action + axes + expectations)
        │
        ├──▶ corpus ──▶ SemanticMotionSpec ──▶ PromptSegment per phase ──▶ Kimodo
        │                      │                                             │
        │                      │                            MotionSequence ◀─┘
        │                      │                                   │
        │                      └──── expectations ────▶ MotionValidator
        │                                                          │
        │                                              ValidationReport
        │                                              │           │
        │                          prompt search ◀─────┘     review app
        │                                    │                     │
        └── phrasing changes ◀───────────────┘   threshold changes ─┘
                                                     ◀── ReviewRecord
```

Two feedback edges, and they are not interchangeable. The **prompt search** edge
is automatic and closes on the validator alone: it can tell that a phrasing is
not being followed, but never that a *check* is wrong. The **review** edge needs
a human, because only a person can say "the motion is fine, your threshold is
wrong" — which is what the `mislabelled` tag means and why it exists.

**Phase windows.** `MotionGenerationRequest.segments` carries one prompt segment
per phase; the generator records each segment's `start_frame`/`end_frame` in
`metadata.extra["segments"]`. `MotionValidator` reads those bounds and measures
each phase only over its own frames. Without a recorded layout it falls back to
a proportional split and says so in `report.notes`.

**Signals.** `validation/signals.py` produces named scalars. An `Expectation`
in the catalog names a signal and a bound; `evaluate()` compares them. A signal
that cannot be computed produces an *unmeasurable* finding rather than a pass —
that is what keeps a missing measurement out of the "clean" pile.

**Anatomy resolution** uses `SkeletonDefinition.chain_to_root` and
`descendants`, so a knee is found positionally on the ankle→root chain and the
chest as the deepest common ancestor of the wrists. Adding a skeleton means
populating the semantic groups, not editing the signals.

## Prompt search

`semantics/paraphrase.py` rewrites a rendered prompt; `semantics/search.py`
scores each rewrite by generating it over several seeds and validating with the
action's own expectations.

The invariant that makes it safe is **meaning preservation**. Variants may
change the subject, make sequencing explicit, or append an outcome the verb
already entails; no rule removes a modifier. If a variant could drop "deep" from
"deep squat" it would score better by asking for less, and the search would
become a way to launder bad labels rather than repair prompts. A unit test
asserts this directly.

`ActionDefinition.alt_templates` holds hand-written alternatives for rewrites the
regex rules cannot reach — a different verb, a restructured clause. They take
the same placeholders and are validated at construction exactly like `template`,
so an alternative cannot quietly ask for something different.

Ranking prefers the baseline on a tie, then fewer rewrites, so noise alone never
proposes catalog churn. `ActionSearchResult.improved` requires a strict gain.

## Review app

`synthmotion-review <batch>` starts `review/server.py` (stdlib
`ThreadingHTTPServer`, loopback) which serves `review/app.html` plus:

| route | purpose |
| --- | --- |
| `GET /api/index` | clip list with validator verdicts and existing reviews |
| `GET /api/clip/<id>` | reduced joint positions, bones, per-frame series, report |
| `POST /api/review` | append a `ReviewRecord` |

The payload drops finger chains (`skeleton.body_joints()`, 77 → 29 joints) and
rounds positions to millimetres: ~175 KB per clip. The app renders with canvas
2D and hand-written perspective projection — no library, no CDN, no build step.

## Adding things

**A new motion backend** — subclass `MotionGenerator` in `generators/`, return
`MotionSequence`, build its `SkeletonDefinition` by introspecting whatever the
model exposes. Nothing else changes.

**A validator** — take `MotionSequence`, resolve joints via
`skeleton.group(...)`, return findings. Do not import Kimodo.

**A renderer** — define the interface in a new `rendering/` package taking
`MotionSequence` (probably plus scene and camera specs). Convert the up axis
explicitly: `motion.up_axis` is `"y"`, USD/Omniverse is Z-up. Record renderer
version and scene parameters in `metadata.extra`.

**A dataset writer** — when the format is decided. Until then NPZ is the
interchange artifact and carries no commitment.

## Dependency policy

Kimodo is pinned by commit in [`kimodo.pin`](kimodo.pin), which is the single
source of truth read by both `scripts/bootstrap_kimodo.sh` (shell `source`) and
`synthmotion.pins` (Python). `pyproject.toml` carries the same sha in its
`kimodo` extra for container builds; `tests/unit/test_pins.py` asserts all three
agree, so they cannot drift silently.

To update: bump `kimodo.pin`, re-run the bootstrap, run `pytest -m integration`,
then record the date in `THIRD_PARTY_NOTICES.md`.

## Testing

| | |
| --- | --- |
| `pytest` | 99 unit tests, no GPU / weights / network, ~1.5 s |
| `pytest -m integration` | real checkpoint, real GPU inference |

Integration tests are two-tier: `stub_generator` (runs today) and
`real_generator` (needs the gated Llama grant, skips with a reason otherwise).
The unit tests double as executable specification of the shape and validation
contract.
