# PROJECT_CONTEXT

**Persistent context for this repository. Read this first.**

This file is the long-term memory of the project. It exists so that a developer
or coding agent arriving months from now, with no access to the conversation
that started the work, can understand *what* we are building, *why* the choices
were made, and *what is safe to change*.

Keep it current. When you make a decision that a future reader would otherwise
have to reverse-engineer, record it here.

- Last substantive update: **2026-08-30** (iteration 2)
- Status: **iteration 2 complete** — semantic spec, action taxonomy, motion
  validator and human review tool on top of the verified Kimodo integration.
  See [What is implemented](#what-is-implemented).

---

## 1. The research problem

We want to pre-train a **human-centric video perception model** that jointly
learns human *geometry* and human *motion semantics*:

| Axis | What the model should learn |
| --- | --- |
| Geometry | 2D pose, 3D pose, plausibly body-model / mesh parameters, temporal motion |
| Semantics | squat, jump, walk, run, sit-to-stand, landing, bending, reaching, lifting, ... |
| Rich semantics | free-form text, attributes (speed, amplitude, direction), temporal phase, object/environment interaction |

Real-world data cannot supply all of this jointly. Getting accurate 3D pose,
depth, segmentation, occlusion and camera calibration on real video at scale is
expensive, and getting *aligned semantic labels* on top of that is worse. So we
generate the data instead.

### Pose vs. motion vs. semantics

These three are routinely conflated, and keeping them apart is load-bearing for
the whole design:

- **Pose** — a single configuration of the body at one instant. Joint positions
  and/or joint rotations for one frame.
- **Motion** — a *temporally coherent sequence* of poses, plus the properties
  that only exist over time: velocity, acceleration, root trajectory, ground
  contacts, phase structure (e.g. a jump is *crouch -> takeoff -> flight ->
  landing -> recovery*).
- **Semantics** — what the motion *means*: an action label at minimum, and
  ideally structured attributes and free-form text. "A person slowly performs a
  deep squat with both arms extended forward" is semantics; the 4-second
  sequence of 77 joint transforms it maps to is motion.

The target is a dataset where all three are present and mutually consistent for
every clip, together with rendered pixels and their annotations.

### What a finished clip should eventually contain

Original sentence; structured semantic attributes; the 3D motion sequence; joint
rotations; root trajectory; ground contacts; rendered RGB frames/video; 2D and
3D keypoints; camera intrinsics and extrinsics; depth; instance and semantic
segmentation; occlusion/visibility; bounding boxes; person identifiers; and full
provenance for all of it.

**Scope boundary: this repository is the synthetic data generation pipeline
only.** The pose estimator and the video-understanding model that consume the
dataset live elsewhere. Do not add training code for them here.

---

## 2. Target pipeline

```
SemanticMotionSpec              (IMPLEMENTED — structured intent, 47 actions)
        |
        v
Kimodo motion generation        (IMPLEMENTED — multi-segment, one segment per phase)
        |
        v
Canonical MotionSequence        (IMPLEMENTED — the pipeline's central contract)
        |
        v
Motion semantic / kinematic validation      (IMPLEMENTED — MotionValidator + review tool)
        |
        v
Retargeting to a renderer-compatible avatar (not implemented)
        |
        v
Synthetic scene generation                  (not implemented)
        |
        v
Rendering                                   (not implemented — Omniverse Replicator)
        |
        v
Ground-truth annotation generation          (not implemented)
        |
        v
Dataset packaging / manifests               (not implemented)
```

The single most important architectural rule:

> **Motion generation is completely decoupled from rendering.**
> Not `Kimodo -> Omniverse`, but `Kimodo -> MotionSequence -> renderer interface`.

Everything downstream consumes `MotionSequence` and never imports Kimodo. This
is what lets us change motion model, change renderer, or run the two on
different machines, without a rewrite. See `ARCHITECTURE.md`.

---

## 3. Kimodo, and why SOMA

### What Kimodo is

[Kimodo](https://github.com/nv-tlabs/kimodo) (**Ki**nematic **Mo**tion
**D**iffusi**o**n) is NVIDIA's text-and-constraint-driven motion diffusion
model, released 2026-03-16. It generates 3D skeletal motion from a text prompt,
optionally steered by kinematic constraints (keyframe poses, end-effector
targets, 2D paths, waypoints). 282 M parameters, 30 fps output, maximum clip
length 10 s (300 frames).

It is our **motion source**: the stage that turns a semantic intent into
geometry. It is not a renderer and not a perception model.

### Model variants, and which one we use

| Model | Skeleton | Training data | Weight licence | Us |
| --- | --- | --- | --- | --- |
| **Kimodo-SOMA-RP-v1.1** | SOMA | Bones Rigplay 1 (700 h) | NVIDIA Open Model | **selected** |
| Kimodo-SOMA-SEED-v1.1 | SOMA | BONES-SEED (288 h) | NVIDIA Open Model | benchmark comparisons only |
| Kimodo-G1-RP-v1 | Unitree G1 | Bones Rigplay 1 | NVIDIA Open Model | robot skeleton, not our target |
| Kimodo-SMPLX-RP-v1 | SMPL-X | Bones Rigplay 1 | **NVIDIA R&D (non-commercial)** | **excluded** |

**We use `nvidia/Kimodo-SOMA-RP-v1.1`. This is a first-order decision, and it is
driven by licensing, not by quality.**

Why SOMA and not SMPL-X:

1. **Commercial viability.** `Kimodo-SMPLX-RP-v1` is released under the *NVIDIA
   Internal Scientific Research and Development Model License*, which does not
   permit commercial use. `Kimodo-SOMA-RP-v1.1` is released under the *NVIDIA
   Open Model License* and its model card states plainly: "This model is ready
   for commercial use."
2. **SMPL-X itself is separately encumbered.** The SMPL-X body model and its
   assets carry their own non-commercial research licence from MPI. Adopting an
   SMPL-X skeleton would drag that dependency into a pipeline that must stay
   commercially usable. This is why the instruction "do not introduce SMPL/SMPL-X
   because it seems convenient" exists — it is convenient, and it is a trap.
3. **RP over SEED for quality.** Bones Rigplay 1 is 700 h of mocap versus
   BONES-SEED's 288 h. The SEED models exist mainly so that published results
   are comparable on the open benchmark; RP is the better generator.

Do not switch checkpoints without a documented reason and an update to
`THIRD_PARTY_NOTICES.md`.

### The SOMA skeleton — and a stale model card

Kimodo works internally on a 30-joint SOMA skeleton (`somaskel30`), but since
the **2026-03-19 breaking change** its public inputs and outputs use the
**77-joint** `somaskel77` skeleton: full finger chains, toe ends, jaw and eyes.

**The Hugging Face model card still says "30-joint" and `[num_frames, 30, 3, 3]`.
It is out of date.** What the model actually returns is `J = 77`. Verified
directly against the pinned revision; the integration test asserts it.

Consequences:
- `joints_3d` is `[T, 77, 3]`, rotations are `[T, 77, 3, 3]`.
- Foot contacts have **6** channels, not 4:
  `LeftFoot, LeftToeBase, LeftToeEnd, RightFoot, RightToeBase, RightToeEnd`
  (heel, toe, toe-end per side). The 30-joint variant has 4; the conversion
  duplicates the toe contact into toe-end.
- 50 of the 77 joints are fingers. For pose-estimation supervision you will
  almost certainly want a subset. Select it through
  `SkeletonDefinition.group(...)`, never by hardcoding indices.

### The text encoder is the awkward part

Kimodo conditions on text embeddings from **LLM2Vec**, which is a LoRA adapter
stack over **`meta-llama/Meta-Llama-3-8B-Instruct`**. This has three practical
consequences that shape the whole setup:

1. **It is gated.** The McGill-NLP LLM2Vec repos are MIT and ungated, but they
   contain *only adapters* — the 8B base weights come from Meta's gated repo,
   which requires per-account acceptance of the Llama 3 Community License.
2. **It dominates VRAM.** The 8B encoder needs ~17 GB on GPU; the Kimodo
   diffusion model itself needs barely 1.2 GB. Hence `TEXT_ENCODER_DEVICE=cpu`
   by default (see [Compute](#5-compute-constraints)).
3. **It is a licensing consideration in its own right.** Llama 3's licence is
   permissive-ish but conditional. See `THIRD_PARTY_NOTICES.md`.

Kimodo also ships a **text encoder service** (`kimodo_textencoder`, a Gradio
endpoint) so several workers can share one encoder instance. We do not run it
yet, but `KimodoConfig.text_encoder_mode="api"` already routes to it — the
architecture must not foreclose this, because at dataset scale loading an 8B
model per worker is untenable.

---

## 4. Why Omniverse Replicator is the renderer target

Not implemented in this iteration, and deliberately so. Recorded here so the
intent survives:

- It is built for exactly this job — synthetic data generation with ground truth
  — rather than being a film renderer we bolt annotations onto.
- It emits the annotation set we need natively: RGB, depth, instance and
  semantic segmentation, 2D/3D bounding boxes, motion vectors, camera
  intrinsics/extrinsics, and per-instance visibility.
- Randomisation (lighting, materials, camera placement, scene layout) is a
  first-class concept, which is most of what makes synthetic pre-training data
  actually transfer.
- It is commercially licensable, consistent with the constraint above.

**Do not start implementing Omniverse.** The only requirement on the current
code is that adding it later is a matter of writing a renderer that consumes
`MotionSequence`, not of unpicking a Kimodo dependency from rendering code.

---

## 5. Compute constraints

| Machine | GPU | VRAM | Role |
| --- | --- | --- | --- |
| Primary dev | NVIDIA GeForce RTX 4070 | 12 GB (11.6 GB usable) | day-to-day development, manual prompt testing |
| Secondary | NVIDIA RTX A6000 | 48 GB | larger runs, GPU text encoder, future batch generation |

Measured on the RTX 4070 at the pinned revision:

- Kimodo diffusion model on CUDA: **~1.2 GB VRAM peak**.
- Generation: **~0.4 s** for 60 frames at 8 denoising steps; ~1 s at 30 steps.
- Checkpoint: 1.13 GB on disk.
- LLM2Vec text encoder on CPU: **16.4 GB system RAM** measured, bfloat16 (the
  machine has 31 GB, so this fits, but not alongside much else).
- First load of model + encoder: **205 s** (reading 16 GB of Llama weights from
  disk). Subsequent generations reuse it — this is paid once per process.
- Full generation, 4 s clip at 30 denoising steps, real text encoder on CPU:
  **~3.3 s**, of which roughly 2.3 s is text encoding and ~1 s is diffusion.

**Default: `TEXT_ENCODER_DEVICE=cpu`.** This is why the 12 GB card works at all.
Encoding is slower but it happens once per prompt, not once per denoising step,
so it is a small fraction of wall-clock for a batch. On the A6000, set
`--text-encoder-device cuda`; nothing else changes. The split is a config field
(`KimodoConfig.text_encoder_device`) precisely so this stays a one-flag change.

---

## 6. Data conventions

Defined in `src/synthmotion/motion/types.py`; that docstring is authoritative.

```
T  frames        J  joints        C  contact channels

joints_3d              [T, J, 3]      world-space joint positions, metres
local_rotations        [T, J, 3, 3]   parent-relative rotation matrices
global_rotations       [T, J, 3, 3]   world-space rotation matrices
root_positions         [T, 3]         actual root joint trajectory
smooth_root_positions  [T, 3]         model's smoothed root trajectory
foot_contacts          [T, C]         per-channel contact in [0, 1]
root_heading           [T, 2]         heading direction
```

- **dtype is `float32` everywhere.** Enforced on construction.
- **NumPy, not torch.** No `torch.Tensor` crosses the generator boundary. The
  Kimodo adapter converts before returning. Downstream code must not need a CUDA
  build to read a motion.
- **Units are metres. FPS is 30** (Kimodo's rate), carried in the metadata
  rather than assumed.
- **Up axis is `+Y`** for Kimodo/SOMA, recorded in `MotionSequence.up_axis`.
  Do not assume it — Omniverse/USD is Z-up by default, so the retargeting or
  rendering stage will need an explicit conversion. Read the field.
- **The ground plane is y = 0**; generated figures stand on it (measured: min
  joint height ~3 mm).
- Rotation matrices are proper rotations; the integration test asserts
  `R Rᵀ = I` and `det R = 1`.
- Validation is not optional: shapes, joint counts, contact-channel counts,
  finiteness and metadata/array agreement are all checked in
  `MotionSequence.__post_init__`. Constructing an inconsistent motion raises.

### Provenance

Every clip carries a `GenerationMetadata` recording prompt, seed, frame count,
fps, skeleton, model name, HF repo id, **resolved checkpoint commit sha**,
**Kimodo git revision**, diffusion steps, CFG type and weights, post-processing
flag, text-encoder mode and device, and a UTC timestamp.

`GenerationMetadata.extra` is the designated extension point. Later stages add
semantic labels, renderer version, avatar id, scene and camera parameters
*there*, not as new dataclass fields, so old files stay readable. `with_extra()`
merges without mutating.

---

## 7. What is implemented

As of 2026-08-30 (iteration 1):

- **Canonical types** — `MotionSequence`, `MotionGenerationRequest`,
  `GenerationMetadata`, `SkeletonDefinition`, with validation.
- **`MotionGenerator` ABC** — the interface downstream stages program against.
- **`KimodoMotionGenerator`** — the only module that knows Kimodo exists. Lazy
  single load, reused across prompts, `close()` frees VRAM, context-manager
  support.
- **Skeleton adapter** — builds `SkeletonDefinition` by *introspecting* the live
  Kimodo skeleton object. No joint index or name is hardcoded anywhere.
- **Preflight** — per-component environment diagnosis with copy-pasteable
  remediation, so a missing Llama grant produces one paragraph rather than a
  300-line traceback.
- **NPZ I/O** — round-trips a full `MotionSequence`. Written with Kimodo's own
  array names, so our files load directly in the official demo.
- **BVH export** — delegated to Kimodo's writer (SOMA only).
- **Rerun viewer** — animated skeleton, bones, root trajectory, floor grid,
  contact markers, contact/root-height plots, metadata panel.
- **Three CLIs** — `synthmotion-preflight`, `synthmotion-generate`,
  `synthmotion-demo`.
- **Reference-tool launchers** — `scripts/bootstrap_kimodo.sh` (clone + install
  at the pinned revision) and `scripts/run_kimodo_demo.sh` (NVIDIA's own demo,
  guarded by our text-encoder-access check because upstream loads the encoder
  eagerly and fails with ~100 lines of traceback).
- **Tests** — 99 unit tests (no GPU, no weights, ~1.5 s); 15 integration tests
  behind `-m integration`.
- **Pinned Kimodo** — `kimodo.pin` is the single source of truth, consumed by
  both the bootstrap script and the Python package, cross-checked by a test.

### The environment as actually built

Conda env **`synthetic-motion`**, Python 3.12.14. PyTorch **2.13.0+cu130**,
which arrives as a Kimodo dependency — an explicit cu124 pre-install was
overwritten by it, so the documented order is "install synthmotion, then run the
bootstrap, then verify CUDA". Kimodo pins `transformers==5.1.0`, which is why
this project must not share an environment with the other projects on this
machine (`sam3d_video_312` has transformers 5.7.0).

Kimodo compiles a C++ `MotionCorrection` extension at install time, so `cmake`
and `g++` are hard requirements, not conveniences.

### Verified on this machine

Real Kimodo weights downloaded (1.13 GB), real diffusion inference run on the
RTX 4070, output parsed into `MotionSequence`, geometry checked numerically
(rigid bones to 1.4e-6, 1.72 m figure, feet on the floor, valid rotations), NPZ
and BVH written, Rerun recording produced.

**Full semantic verification completed 2026-08-30** with the real LLM2Vec text
encoder, once the Llama grant landed. The three smoke prompts produce
measurably distinct and physically correct motion (4 s clips, 30 steps, seed 42):

| prompt | root height | horizontal travel | foot contact | reading |
| --- | --- | --- | --- | --- |
| "walks forward at a normal pace" | 0.93–0.99 m (bobbing) | **6.72 m** | 38 % | ≈1.7 m/s, alternating feet |
| "deep squat, arms extended forward" | **0.99 → 0.29 m** | 0.07 m | 100 % | 70 cm descent, feet planted |
| "jumps vertically, lands on both feet" | **0.73 → 1.43 m** | 0.08 m | 83 % | crouch, ~17 % of frames airborne |

These are the numbers to regenerate if you ever need to confirm the text encoder
is actually wired up: a walk that does not travel, or a squat whose root does not
drop, means the conditioning is broken.

---

## 7b. Semantics, validation and review (iteration 2)

The problem this solves: a prompt string alone cannot be checked, varied or used
as a label. Asking for a "jump squat" and receiving a squat with no jump was a
silent failure — the clip looked fine and would have poisoned the dataset.

### The one idea worth keeping

The catalog defines each action *and* the measurable expectations a correct
performance must satisfy, in the same place:

```
    SemanticMotionSpec ──▶ prompt text        (what Kimodo receives)
                       ──▶ expectations       (what MotionValidator checks)
                       ──▶ semantic labels    (what the dataset stores)
```

Because "how we ask for a jump" sits next to "how we know we got one", a missing
jump is a detectable defect rather than something a human must notice. Adding an
action is data (`semantics/catalog.py`), not code.

### Phases are separate generation segments

A composite spec (`squat → jump → idle`) is generated as *separate Kimodo prompt
segments*, not one run-on sentence. The generator records each segment's frame
window in the clip's provenance, so the validator checks each phase over the
frames that were asked to contain it.

This is not a detail. In testing, `walk → turn_in_place → walk` produced a clip
where the model kept walking 5.8 m during the "turn in place" phase. A whole-clip
check would have passed it — there was walking, and there was turning. Only
per-phase windows catch it.

### Severity policy

Deliberate and worth preserving:

* **ERROR** — the defining event is absent. No flight phase in a jump, no depth
  in a squat, no travel in a walk. The clip does not show what was asked for.
* **WARNING** — the right action, performed to a debatable degree. Speed above
  the expected band, a shallow-ish forward hinge. A human should look.
* An **unmeasurable** check never passes silently; it downgrades to SUSPECT.

Verdicts: PASS / SUSPECT / FAIL. SUSPECT is the review queue.

### Signals are ratios and rates, never metres and totals

`root_height_ratio` is pelvis height over leg length, so "deep squat ≤ 0.58"
holds for any skeleton. `mean_speed_mps` rather than displacement, so a bound
holds for a 2 s and a 6 s phase alike. Joints are resolved through hierarchy
queries (`chain_to_root`, `descendants`) — the knee is "the joint between the
ankle and the hip", the chest is "the deepest common ancestor of the wrists" —
so nothing breaks if the skeleton changes.

### The human is in the loop to fix the pipeline, not to grade clips

`synthmotion-review` serves a local browser app: 3D skeleton with orbit and
scrub, a phase-banded timeline plotting root height, contacts and airborne
frames, the validator's findings, and a verdict form. Reviews are append-only
JSONL.

The two tags that close the loop:

* **`mislabelled`** — the motion is fine, the validator is wrong. Move a
  threshold in the catalog, then `synthmotion-review --revalidate` re-checks the
  whole batch without regenerating anything.
* **`missing_action` / `wrong_action`** — the motion is genuinely wrong. Change
  the prompt phrasing.

Telling those two apart is the entire reason a human is in the loop.
`ReviewRecord.agrees_with_validator` makes disagreement countable, and the review
app has a "Disagreements" filter.

### What a first real batch found

13 clips, one seed. 6 pass, 4 suspect, 3 fail — and every failure was genuine:

| clip | finding |
| --- | --- |
| `jump_squat` (deep) | flight_time 0.0 — **the originally reported bug, caught automatically** |
| `idle_stand → squat → idle_stand` | third phase never stands back up (root ratio 0.516) |
| `walk → turn_in_place → walk` | travelled 5.8 m during "turn in place" |

Two bugs in our own code surfaced from that batch and are fixed:

1. **Kimodo can emit an all-zero foot-contact track.** Taken at face value it
   claims the figure was airborne for the whole clip, zeroing every
   contact-derived signal. Signals now fall back to foot-height geometry when a
   contact track contains no contact anywhere.
2. **A floating figure passed every check.** The floor level is estimated from
   the 5th percentile of foot height, which follows the figure — so a walk
   hovering 14 cm above the ground looked perfectly grounded. Added
   `ground_offset_m`, measured against absolute world Y.

**Thresholds are provisional.** They were sanity-checked against measured
baselines from a real walk, deep squat and vertical jump — enough to reject
bounds that separate nothing — but they are not fitted to a labelled corpus.
The review disagreements are what should drive them.

## 7c. Why the first batches were bad — three causes, measured (iteration 3)

Human review of the 13-clip batch came back mostly `poor` or `unusable` on
*basic* movements. Three hypotheses were on the table: bad prompting, a weak
model, or a broken pipeline. All three were tested. **The evidence says: mostly
our pipeline, partly prompting, and not the model.**

### Cause 1 — `diffusion_steps` was 30. This was the big one.

Our default was 30; Kimodo's own CLI default is 100. Under-stepping DDIM does
not degrade a motion gracefully — it produces confident nonsense that still
looks like a skeleton.

Same prompt ("A person walks forward at a steady pace."), same 4 s, 30 steps:

| seed | travel | steps | foot skate | ground offset | airborne |
| --- | --- | --- | --- | --- | --- |
| 0 | 10.25 m | 0 | 2.02 m/s | +0.105 m | 72.5 % |
| 1 | 6.65 m | 7 | 0.03 m/s | −0.007 m | 0 % |

Seed 0 is a 2.6 m/s glide with straight legs, 10 cm off the floor. At 100 steps
all four walk cells (two phrasings × two seeds) were clean 7–8 step walks with
0.03 m/s skate. Under-stepping also *attenuates* actions, which is where the
"march with no knee lift" and other `too_subtle` reviews came from: march knee
lift 0.63 at 30 steps versus 0.84 at 100.

Cost is under 2× wall clock (~4 s → ~5 s per 4 s clip on the 4070), because
CPU text encoding dominates the fixed cost. There is no reason to run below 100
for dataset work.

### Cause 2 — phrasing, for *some* actions. Real, but narrower than it looks.

Held at 100 steps, seeds 0 and 1:

| prompt | flight time |
| --- | --- |
| "A person drops into a deep squat and immediately jumps up." | **0.00 s in 4/4** |
| "a person squats down then jumps up into the air." | **0.43–0.50 s in 4/4** |
| "a person jumps." | 0.30–0.50 s in 4/4 |

The model jumps reliably when asked plainly. The catalog's own phrasing never
jumped. `"and immediately"` is read as simultaneity often enough that the second
verb is dropped. This is what :mod:`synthmotion.semantics.paraphrase` and
`synthmotion-prompt-search` exist for.

But the search also showed how *not* to over-apply this: `march` and
`turn_in_place` scored 3/3 on every variant at 100 steps. They were never
phrasing problems — they were step-count problems. **Search prompts only after
fixing sampling, or you will "fix" prompts that were never broken.**

### Cause 3 — not the model. ARDY is not yet justified.

Kimodo performs every basic action asked of it in isolation. What it will not do
is *compose*: asked for a deep squat and a jump in one 3 s prompt, it does one or
the other. Across 8 phrasings × 3 seeds, the best `jump_squat` variant scored
1/3, and the failures alternate between "no jump out of the squat" and "no squat
before the jump". Expressed as two phases instead, the same content works — the
`squat → jump_vertical` composite passes its jump phase cleanly at 100 steps.

So the composition limit has a structural answer inside Kimodo (phases, and the
constraint API), and switching models should be justified by a measured ceiling,
not by frustration with a mis-tuned pipeline. See §9 for when ARDY *would* be the
right call.

### Four validator bugs that human review exposed

Every one was a check that could not fail:

1. **"returns to standing" used `root_height_ratio_max`** over the phase window,
   which the *initial* standing pose already satisfies. Vacuous for any clip
   that starts upright. Now `root_height_ratio_end`.
2. **"bends forward" used only a peak pitch**, which a clip that begins already
   folded over reaches just as well. Added `torso_pitch_start_deg` and
   `torso_pitch_range_deg`, and a "starts upright" check.
3. **march's knee-lift floor was 0.60**, but a *standing* pose reads 0.506 and a
   walk 0.52. The check sat barely above doing nothing. A real high-knee march
   reads 0.84; the bound is now 0.75.
4. **Nothing bounded jump amplitude**, so a hard knee tuck (feet up to 0.93 ×
   leg length) passed a prompt that said "lands on both feet". Added
   `apex_clearance_ratio` with a 0.55 warning bound.

Re-validating the *same 13 motions* with the corrected catalog moved
validator/human agreement from **10/13 to 13/13**. That number is a fit, not a
generalisation estimate — the thresholds were set on those clips. It does show
the loop works: a reviewer's sentence became a measurable bound.

### A fifth, structural: some expectations are about the phase *boundary*

`squat` requires "returns to standing", which is right when the squat ends the
clip and wrong in `squat → jump_vertical`, where standing back up first is
exactly what was *not* asked. `Expectation.terminal_only` now marks checks that
apply only to the last phase. Expect more of these as composites grow.

---

## 8. The text encoder

**Resolved 2026-08-30.** Access to `meta-llama/Meta-Llama-3-8B-Instruct` was
granted; `synthmotion-preflight` passes all seven checks and the full integration
suite runs. Each developer must accept the Llama 3 licence individually — this is
a per-account grant, so it is a setup step on every new machine and for every new
team member, not a one-time repository fix.

### Why the encoder is this large, and what to do about it

Kimodo conditions on a single 4096-d LLM2Vec embedding — an 8B model producing
16 KB per prompt. It cannot be swapped for something smaller without retraining:
the denoiser's text projection is `Linear(4096 → 1024)` trained against that
embedding distribution, and `config.yaml` hard-codes `llm_shape: [1, 4096]`.

The saving grace is that the mapping from prompt string to vector is
**deterministic and runs once, outside the diffusion loop**. Three escalating
mitigations, in the order they will matter:

1. **Reuse the generator** (already the default) — one process, many prompts, one
   205 s load.
2. **Text encoder service** — `kimodo_textencoder` on port 9550, workers point at
   it via `KimodoConfig(text_encoder_mode="api", text_encoder_url=...)`. Config
   path exists, untested.
3. **Embedding cache** — Kimodo ships a disk-backed one keyed by prompt hash
   (`kimodo/demo/embedding_cache.py`). For dataset generation this is the one that
   matters: a fixed vocabulary of a few thousand semantic prompts is ~50 MB of
   vectors, after which the 8B model never needs loading again and generation is
   purely the 282 M diffusion model at ~1 s per clip.

**Do not use the ungated third-party Llama re-uploads on the Hub.** They are
redistributions by parties without the right to redistribute, and they destroy
the provenance chain the commercial constraint exists to protect.

### The stub encoder is still useful

`--stub-text-encoder` remains, and remains correct to keep: it exercises the
whole pipeline in ~2 s without 16 GB of RAM, which makes it the right tool for CI
and for testing changes to serialization, the viewer or the adapter. Clips it
produces are tagged `stub_text_encoder: True` and follow no prompt.

## 9. What remains

Ordered by evidence, not by ambition. §7c is the input to this list.

### Now — cheap, and each one is measured

1. **Re-run the corpus at 100 steps and re-review.** Every human label so far
   was collected on 30-step clips, so the review store describes a pipeline that
   no longer exists. This is the prerequisite for everything below: current
   labels are the only way to know what is still broken.
2. **Prompt search on the actions that still fail.** `synthmotion-prompt-search
   <action> --seeds 0 1 2 3 4 5`. Run it *after* step 1, never before — it will
   otherwise attribute sampling defects to phrasing. Promote a winner to
   `template` only when it holds over ≥6 seeds; park weaker candidates in
   `alt_templates`.
3. **Threshold tuning from review disagreements.** `mislabelled` means move the
   bound; `missing_action` / `wrong_action` means fix the prompt. Four bounds
   were already corrected this way (§7c) — the mechanism works, the sample is
   just tiny.
4. **Generate-many, keep-the-best.** Walking at 30 steps was a coin flip per
   seed, and even at 100 steps composites are not deterministic wins. The
   validator is an accept/reject oracle, so yield matters more than per-sample
   quality: generate N seeds per spec, keep those that pass, record the yield per
   action. Yield is also the honest measure of whether a model change is needed.

### Next — the structural fix for composition

5. **Wire up Kimodo's constraints.** `KimodoMotionGenerator` still passes
   `constraint_lst=[]`. The API offers `Root2DConstraintSet` (root x/z path, and
   optionally heading, per frame), `FullBodyConstraintSet` (keyframe poses) and
   `EndEffectorConstraintSet`. This is the answer to the composition limit and to
   several review complaints at once:
   * "turn in place" drifting across the floor → pin root x/z.
   * "turns left but keeps walking in the old direction" → constrain heading.
   * clips that *start* already squatting or bent → keyframe frame 0 to a
     standing pose.
   Poses for keyframes should be harvested from clips the validator *and* a human
   accepted, which keeps provenance clean and needs no external assets.
   Note two upstream footguns: `constraint_lst` is a **flat** list (not nested
   per sample) despite the transition code building nested lists internally, and
   `Root2DConstraintSet` takes `[0, 1]` of a 3-vector — pass an already-2D
   `(x, z)` tensor rather than the full `smooth_root_pos`.

   Probed directly against the loaded model ("A person turns to the left in
   place.", 3 s, 100 steps, root x/z pinned to the origin on every frame):

   | seed | travel free → pinned | turn free → pinned |
   | --- | --- | --- |
   | 0 | 0.042 → 0.002 m | 99.6° → 87.8° |
   | 1 | 0.106 → 0.028 m | 97.4° → 92.5° |
   | 2 | 0.188 → 0.044 m | 101.0° → 80.5° |

   The constraint holds and the semantic content survives, at a small cost in
   turn magnitude. This is a mechanical proof that the API works through our
   skeleton — not a rescue, since `turn_in_place` already behaves at 100 steps.
   The case worth constraining is the composite (`walk → turn → walk`), which is
   still untested.
6. **Composition-aware expectations.** `Expectation.terminal_only` exists; the
   general problem does not stop there. Checks about how a phase *enters* (start
   pose matching the previous phase's end) are still unwritten.

### Later — unchanged from before

7. **Retargeting** — SOMA 77 to a renderer-compatible avatar rig. Expect an
   up-axis change (Y-up to Z-up) here or at the renderer.
8. **Renderer interface + Omniverse Replicator.**
9. **Ground-truth extraction** — RGB, depth, segmentation, 2D/3D pose,
   visibility, calibration, motion vectors.
10. **Dataset writer** — format still undecided, deliberately.
11. **Text embedding cache / encoder service** — needed before any dataset-scale
    run. The service config path (`text_encoder_mode="api"`) exists but is
    untested. Note that the search and batch loops re-encode the same prompt for
    every seed, which a cache would make free.
12. **Catalog breadth.** 47 actions is a base, not a foundation-model taxonomy.
    Grow it from what the validator shows Kimodo can actually perform.

### When to switch models

ARDY (`nv-tlabs/ardy`) is the natural successor and the same lab: Apache-2.0
code, NVIDIA Open Model Agreement weights (same commercial terms as Kimodo), the
same LLM2Vec/Llama-3 text encoder, and an output format we already handle. Its
draw is autoregressive generation with **long-horizon kinematic constraints and
online prompting**, which targets exactly the composition limit measured in §7c.
Two reasons it is not the move today: its SOMA skeleton is listed as upcoming
(the released variants are Core and Unitree G1), and no measured Kimodo ceiling
justifies the port yet.

**The trigger to revisit:** after steps 1–5, if per-action yield for composites
stays low with constraints applied, that is a real ceiling and ARDY becomes the
right call. The generator interface exists precisely so this is a backend swap
rather than a rewrite — `MotionSequence` and the whole validation stack are
backend-agnostic, and the skeleton abstraction resolves anatomy by hierarchy
rather than joint names, so a different skeleton should port.

---

## 10. Architectural decisions, and why

| Decision | Reasoning |
| --- | --- |
| `MotionSequence` is NumPy, never torch | Downstream (validation, renderer, dataset) must not require a CUDA build. Cheap to slice, memory-map and serialize. |
| Kimodo lives behind one adapter module | The only file that imports `kimodo` on the generation path is `generators/kimodo.py`. Swapping motion models touches one file. |
| Kimodo is an external pinned dependency | Cloned into gitignored `third_party/`, installed non-editable. Its source is readable for debugging but never mixes with ours. `kimodo.pin` records the exact tested commit. |
| Skeleton is introspected, not transcribed | Joint names, parents and groups are read from the live Kimodo object. A skeleton change upstream is picked up automatically instead of silently mismatching. |
| Semantic groups, not indices | `skeleton.group("left_foot")` everywhere. Prevents each future stage from growing its own hardcoded joint map. |
| Contact channels named after joints | Makes the 6-channel SOMA-77 ordering explicit and machine-checkable, and lets the viewer resolve contacts back to joints without a lookup table. |
| Our NPZ uses Kimodo's array names | A file we write loads directly in the official demo, so "is this our bug or the model's?" is answerable in one command. |
| Preflight before anything expensive | Turns credential and environment problems into one actionable paragraph. |
| Stub text encoder as an explicit, tagged flag | Lets the pipeline be validated under a credential blocker without ever letting garbage masquerade as a real clip. |
| Two test tiers | Unit tests need no GPU and no weights (~1.5 s) so they can gate every commit; integration tests are opt-in via `-m integration`. |
| `metadata.extra` for future fields | Later stages extend provenance without breaking old files or churning the dataclass. |
| Expectations live beside the action that defines them | "How we ask for a jump" and "how we know we got one" cannot drift apart. Adding an action is data, not code. |
| Phases are separate generation segments | The only way to know which frames were meant to contain which action. Catches right-actions-wrong-order, which whole-clip checks pass. |
| Presence is an ERROR, degree is a WARNING | Keeps FAIL meaning "this clip does not show what was asked for" rather than "a number is outside a guessed band". |
| Review store is append-only | A changed mind is a second observation, not an overwrite. The history is the tuning signal. |
| Review app is stdlib + one HTML file | No web framework, no build step, no new dependency; a debug tool should not carry a toolchain. |
| Dedicated conda env | Kimodo pins `transformers==5.1.0`; sharing an env with other projects on this machine would break them. |

### Things that look like bugs but are not

- **77 joints, not 30.** The model card is stale. See section 3.
- **A tqdm bar appears even when not verbose.** At the pinned revision,
  `Kimodo._multiprompt` accepts `progress_bar` but does not forward it to
  `_generate`. Upstream gap; cosmetic.
- **Stub-encoder clips barely move.** Correct behaviour: no semantic
  conditioning means no commanded motion.
- **`conda: Error while loading conda entry point: conda-libmamba-solver`.**
  Pre-existing condition of this machine's anaconda install, unrelated to us,
  harmless.

---

## 11. Ground rules

- **Commercial usability is a first-order requirement.** Before adding any
  dependency, model, or asset: check the licence of the *code* and separately of
  the *weights/assets* — they differ more often than not. Record findings in
  `THIRD_PARTY_NOTICES.md` with a verification date. An open-source repo does
  not imply commercially usable weights.
- **Never commit secrets.** No HF tokens, no API keys, in code or logs.
  `.env` is gitignored; `.env.example` holds names only.
- **Never commit weights, caches or bulk outputs.** Already gitignored.
- **Do not build for hypothetical futures.** Add the abstraction when the second
  implementation arrives, not before.
- **Record the "why" here** whenever a future reader would otherwise have to
  guess.

## 12. Related documents

- `README.md` — setup and commands. Keep it practical; research context belongs here.
- `ARCHITECTURE.md` — module layout, interfaces, extension points.
- `THIRD_PARTY_NOTICES.md` — provenance, licences, obligations.
- `kimodo.pin` — the pinned Kimodo revision and checkpoint.
