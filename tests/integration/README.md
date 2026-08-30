# Integration tests

Opt in explicitly -- these download ~1.2 GB of weights and use the GPU:

```bash
pytest -m integration -v
```

Two tiers:

* **Plumbing** (`stub_generator`): runs today. Loads the real Kimodo checkpoint
  and runs real diffusion on the GPU, with a stub text encoder in place of the
  gated Llama one. Validates shapes, provenance and serialization. It cannot
  validate whether a prompt was followed.
* **Semantic** (`real_generator`): needs read access to
  `meta-llama/Meta-Llama-3-8B-Instruct`. Automatically skipped otherwise, with
  the reason printed. Also loads the 8B text encoder on CPU (~16 GB RAM,
  a minute or so on first run).
