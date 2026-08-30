"""A stand-in for Kimodo's LLM2Vec text encoder, for pipeline diagnostics only.

Kimodo's text encoder is LLM2Vec on top of ``meta-llama/Meta-Llama-3-8B-Instruct``,
whose weights are gated on Hugging Face.  Until that grant is in place, this
stub lets us still exercise everything else end to end: checkpoint download,
model construction, the diffusion loop on the GPU, output parsing, shape
validation, NPZ round-trips and the Rerun viewer.

What it does NOT do is encode meaning.  Motion generated with the stub is
structurally valid and semantically arbitrary -- it tells you the plumbing
works, and nothing about whether a prompt was followed.  Every sequence
produced this way is tagged ``stub_text_encoder: True`` in its metadata so a
garbage clip can never be mistaken for a real one downstream.
"""

from __future__ import annotations

import hashlib

import torch

#: LLM2Vec-Meta-Llama-3-8B hidden size; the Kimodo denoiser's text projection
#: is built for exactly this width.
LLM2VEC_EMBEDDING_DIM = 4096


class StubTextEncoder:
    """Deterministic pseudo-embeddings with the same call contract as LLM2Vec.

    Kimodo calls ``text_encoder(texts) -> (features, lengths)`` where
    ``features`` is ``[B, L, D]`` and ``lengths`` is a per-item token count.

    Args:
        dim: Embedding width. Must match the checkpoint's expected text dim.
        device: Device for the returned tensor. Kimodo moves it again anyway.
        scale: Standard deviation of the generated features.
    """

    def __init__(self, dim: int = LLM2VEC_EMBEDDING_DIM, device: str = "cpu", scale: float = 0.02) -> None:
        self.dim = dim
        self.device = device
        self.scale = scale

    def to(self, device: str | torch.device) -> StubTextEncoder:
        self.device = str(device)
        return self

    def eval(self) -> StubTextEncoder:
        return self

    def _embed_one(self, text: str) -> torch.Tensor:
        # Hash the prompt so the same text always yields the same vector: two
        # runs with the same seed stay reproducible, and different prompts stay
        # distinguishable (even though the difference carries no meaning).
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "little") % (2**63)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randn(self.dim, generator=generator) * self.scale

    def __call__(self, texts: str | list[str]) -> tuple[torch.Tensor, list[int]]:
        if isinstance(texts, str):
            texts = [texts]
        features = torch.stack([self._embed_one(t) for t in texts]).unsqueeze(1)
        return features.to(self.device), [1] * len(texts)
