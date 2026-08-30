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
├── motion/                  ── the contract ──
│   ├── types.py             MotionSequence, MotionGenerationRequest, GenerationMetadata
│   ├── skeleton.py          SkeletonDefinition
│   └── generator.py         MotionGenerator (ABC)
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
    ├── preflight.py         synthmotion-preflight
    ├── generate.py          synthmotion-generate
    └── demo.py              synthmotion-demo
```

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
