# THIRD_PARTY_NOTICES

Provenance and licensing for the third-party code, model weights and assets this
project depends on.

> **This is a factual record, not legal advice, and not a legal conclusion.**
> It exists so that a lawyer — or a future engineer — can see exactly what we
> depend on, under which terms, and when that was last checked. **A formal legal
> review is required before any commercial redistribution or deployment.**

**All entries verified: 2026-08-30.**

Two rules this table exists to enforce:

1. **Code licence and weight licence are different things.** An Apache-2.0
   repository routinely ships weights under a restrictive model licence. Record
   both, separately, every time.
2. **Check before adding.** Do not introduce a dependency, checkpoint or 3D
   asset with unclear licensing. If it is unclear, say so here rather than
   assuming.

---

## Summary

| Component | Role | Code licence | Weights/asset licence | Commercial use |
| --- | --- | --- | --- | --- |
| Kimodo | motion generation | Apache-2.0 | n/a | yes |
| Kimodo-SOMA-RP-v1.1 | our checkpoint | n/a | NVIDIA Open Model | **yes** — card says "ready for commercial use" |
| Kimodo-SMPLX-RP-v1 | *excluded* | n/a | NVIDIA Internal R&D | **no** — not used |
| LLM2Vec (code + adapters) | text encoder | MIT | MIT | yes |
| Meta-Llama-3-8B-Instruct | text encoder base | n/a | Llama 3 Community | **conditional** — see below |
| Rerun | debug viewer | MIT OR Apache-2.0 | n/a | yes |
| PyTorch, NumPy, transformers, PEFT, Hydra, trimesh, ... | runtime | BSD / Apache-2.0 / MIT | n/a | yes |

The two entries needing attention before commercial deployment are
**Kimodo-SOMA-RP-v1.1 weights** and **Meta Llama 3**.

---

## Kimodo (source code)

| | |
| --- | --- |
| Component | `kimodo` |
| How we use it | Motion generation. Installed as an external pinned dependency; we call its Python API from `generators/kimodo.py` and reuse its BVH writer. We do not vendor or fork it. |
| Upstream | <https://github.com/nv-tlabs/kimodo> |
| Source licence | **Apache-2.0** (repository `LICENSE`) |
| Tested revision | `1aece8c124d73d255ceff5086d983b844c9f4e94` (2026-07-13) |
| Version string | `kimodo 1.0.0` |
| Verified | 2026-08-30 |

Obligations: retain the Apache-2.0 licence text and attribution if we
redistribute Kimodo source. We currently do not — the bootstrap script fetches
it from upstream.

Kimodo bundles third-party code of its own, recorded in its `ATTRIBUTIONS.MD`:
LLM2Vec (MIT, McGill NLP) and Unitree MuJoCo assets (BSD-3-Clause). Its
`MotionCorrection` C++ extension fetches **pybind11** (BSD-3-Clause) and
**Eigen** (MPL-2.0) at build time.

---

## Kimodo-SOMA-RP-v1.1 (model weights) — **primary checkpoint**

| | |
| --- | --- |
| Component | `nvidia/Kimodo-SOMA-RP-v1.1` |
| How we use it | The text-to-motion checkpoint. Downloaded to the local Hugging Face cache at runtime; not redistributed. |
| Upstream | <https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.1> |
| Weight licence | **NVIDIA Open Model License Agreement** — <https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/> |
| Tested revision | `6c9233af1180b8151e3c4703477104af5dce9dd5` |
| Size / gating | 1.13 GB, **not gated** |
| Verified | 2026-08-30 |

**Commercial-use considerations** (read from the `LICENSE` shipped with the
checkpoint; section numbers are that document's):

- The model card states: *"This model is ready for commercial use."*
- **§1.1 — outputs are not derivative models.** *"An output is not a Derivative
  Model."* This matters directly: the motions we generate are not themselves
  governed as derivatives of the model. Confirm with counsel before relying on
  it.
- **§2.4** — NVIDIA owns the Model; we own Derivative Models we create, subject
  to NVIDIA's underlying rights.
- **§2.3** — use is subject to NVIDIA's **Trustworthy AI terms**
  (<https://www.nvidia.com/en-us/agreements/trustworthy-ai/terms/>). Review
  these; they are a live obligation, not boilerplate.
- **§3 — redistribution.** If we ever redistribute the model or a derivative, we
  must include a copy of the Agreement and a `Notice` text file containing:
  *"Licensed by NVIDIA Corporation under the NVIDIA Open Model License"*.
  We currently do not redistribute.
- Training data (Bones Rigplay 1, 700 h of mocap) is **proprietary to NVIDIA**
  and not distributed. We consume only the trained weights.

### Why not Kimodo-SMPLX-RP-v1

`nvidia/Kimodo-SMPLX-RP-v1` is released under the **NVIDIA Internal Scientific
Research and Development Model License**, which does not permit commercial use.
Separately, the SMPL-X body model carries its own non-commercial research
licence from the Max Planck Institute. **Both are out of scope.** Do not
introduce SMPL/SMPL-X into this pipeline without an explicit, documented
licensing decision.

The SOMA skeleton itself comes from
[NVlabs/SOMA-X](https://github.com/NVlabs/SOMA-X) (`py-soma-x`), an optional
Kimodo extra used for skinned-mesh visualisation. **We do not install it**; our
viewer draws joints and bones only. Verify its licence before adding it.

---

## LLM2Vec — text encoder adapters

| | |
| --- | --- |
| Component | `McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp` and `-mntp-supervised` |
| How we use it | Kimodo's text conditioning. LoRA adapters applied over a Llama 3 base. Loaded by Kimodo; downloaded to the HF cache. |
| Upstream | <https://github.com/McGill-NLP/llm2vec> · <https://huggingface.co/McGill-NLP> |
| Source licence | **MIT** (Copyright (c) 2024 McGill NLP) |
| Adapter weight licence | **MIT** (per Hugging Face model card metadata) |
| Gating | **not gated** |
| Verified | 2026-08-30 |

**These repositories contain adapters only — no base model weights.** The 8B
base is pulled from Meta's gated repository, below. The MIT licence on the
adapters does *not* extend to the base weights.

---

## Meta-Llama-3-8B-Instruct — text encoder base weights ⚠

| | |
| --- | --- |
| Component | `meta-llama/Meta-Llama-3-8B-Instruct` |
| How we use it | Transitively. LLM2Vec loads it as the base model for Kimodo's text encoder. Never redistributed; downloaded per-machine from Meta's repository. |
| Upstream | <https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct> |
| Weight licence | **Meta Llama 3 Community License** |
| Gating | **Gated — manual per-account approval** |
| Verified | 2026-08-30 |

**Commercial-use considerations.** The Llama 3 Community License is *not* a
non-commercial licence, but it is not a standard OSI licence either. Known
obligations, to be confirmed by counsel against the current licence text:

- **Attribution.** Displaying *"Built with Meta Llama 3"* and including the
  required notice in distributed materials.
- **Naming.** Derivative model names must begin with `Llama 3`.
- **The 700 M MAU threshold.** Products with more than 700 million monthly
  active users at the time of the Llama 3 release require a separate licence
  from Meta.
- **Acceptable Use Policy.** Applies to use of the model and its outputs.
- **The "improve other LLMs" restriction.** The licence restricts using Llama
  outputs to improve other large language models (Llama derivatives excepted).
  **Our use is text *embeddings* conditioning a motion diffusion model, not
  training an LLM** — very likely outside that restriction, but this is exactly
  the kind of judgement that needs a lawyer, not an engineer. Flagged
  deliberately.
- **Per-account gating.** Each developer must accept the licence individually.
  This is a build-reproducibility consideration as much as a legal one.

**Current status on this machine: access has NOT been granted.** The gated
repository returns `GatedRepoError` for the authenticated account. See
PROJECT_CONTEXT §8.

**Unauthorised re-uploads.** Ungated third-party copies of these weights exist
on the Hub, and would make the blocker disappear immediately. **We do not use
them.** They are redistributions of licensed weights by parties without the
right to redistribute, which destroys the provenance chain this document exists
to maintain.

**Possible future mitigation.** Text embeddings are computed once per prompt and
are fully deterministic. Pre-computing and caching them (Kimodo already ships an
embedding cache and a `kimodo_textencoder` service) would confine the Llama
dependency to a single controlled step rather than every worker — worth
evaluating both operationally and legally.

---

## Rerun

| | |
| --- | --- |
| Component | `rerun-sdk` 0.36.3 |
| How we use it | Debug visualisation only. Optional: not required to generate motion, and not part of any shipped artifact. |
| Upstream | <https://github.com/rerun-io/rerun> |
| Licence | **MIT OR Apache-2.0** (dual) |
| Verified | 2026-08-30 |

---

## Other runtime dependencies

Standard permissive licences; pulled in transitively by Kimodo and by us.

| Package | Version | Licence |
| --- | --- | --- |
| PyTorch | 2.13.0+cu130 | BSD-3-Clause |
| NumPy | 2.5.2 | BSD-3-Clause |
| transformers | 5.1.0 (pinned by Kimodo) | Apache-2.0 |
| PEFT | 0.20.0 | Apache-2.0 |
| Hydra / OmegaConf | 1.3.6 / 2.3.1 | MIT / BSD-3-Clause |
| trimesh | 4.12.2 | MIT |
| scenepic | 1.1.2 | MIT |
| bvhio | 1.5.4 | MIT |
| viser (`nv-tlabs/kimodo-viser`) | 1.0.16 | MIT |
| gradio | 6.26.0 | Apache-2.0 |

`viser` and `gradio` are needed only by Kimodo's own interactive demo
(`scripts/run_kimodo_demo.sh`), not by our pipeline.

NVIDIA CUDA runtime libraries arrive as PyTorch wheel dependencies under the
**NVIDIA CUDA Toolkit EULA**; redistribution terms differ from the Python
packages around them, and matter if we ever ship a container.

---

## 3D assets

**None.** No 3D assets, avatars, environments or scene content have been
introduced. The renderer stage will need them, and every one must be recorded
here with its source and licence *before* it is added to the repository.

---

## Maintaining this file

When adding any dependency, checkpoint or asset, add a row with: component, how
we use it, upstream, source licence, weight/asset licence if different, known
commercial-use considerations, verification date, tested version or commit.

Re-verify when bumping a pinned revision — licences do change between releases.
