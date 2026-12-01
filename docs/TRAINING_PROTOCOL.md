# Training protocol

## EXP-001 and technical acceptance

EXP-001 asks whether execution-verified supervised fine-tuning improves the pinned Spark base model on held-out coding tasks. The baseline is the unmodified `XHToken/Spark-X2.6-4B` at `dd52a1a7b18996b0cece79bdbd41a4404e12d00f`. Use original Hugging Face Safetensors and hold the generation settings fixed when testing an adapter against the base. [Base-model revision](https://huggingface.co/XHToken/Spark-X2.6-4B/tree/dd52a1a7b18996b0cece79bdbd41a4404e12d00f)

The proposed baseline uses single-GPU QLoRA on the RTX 3090 with frozen NF4 weights, double quantization, BF16 compute, gradient checkpointing, rank 32 and alpha 64. Use batch size one, accumulation eight, dropout 0.05, learning rate 0.00002, cosine scheduling, 0.03 warmup, one epoch and seed 42. The target context is 8192 tokens. `configs/training/exp-001.json` describes the research plan. Its empty module list records that architecture-specific LoRA targets still require verification. [LoRA paper](https://arxiv.org/abs/2106.09685) · [QLoRA paper](https://arxiv.org/abs/2305.14314)

```powershell
uv run --locked mcl train validate configs/training/exp-001.json
uv run --locked mcl train validate-mask configs/training/synthetic-mask.json
uv run --locked mcl experiment create configs/experiments/exp-001.json
uv run --locked mcl experiment list
```

Run these commands from the project root after committing the code. The first two commands check the local plan and an offline label fixture. Experiment creation writes a planned manifest. Training remains gated on a pinned dataset manifest and a verified backend path.

## Phase 003 technical experiment

1. Review the pinned Spark source and map the backend and supported module types. Record the precise versions, provenance checksums and device assignment. Use the native Desktop training path once verified for this architecture.
2. Use the Phase 002 synthetic smoke fixture. It contains 16 examples, 746 input tokens, 296 supervised tokens and a tool recovery trajectory. Keep the 1,024-token per-example cap. The separate long fixture contains exactly 8,192 input tokens with three supervised tokens. Record both prepared dataset fingerprints. [Verified fixtures and reproduction](../reports/spark-training-compatibility.md#reproduction-and-next-run)
3. Inspect the actual tool serialization and labels from a prepared batch. Capture the full token IDs and labels alongside independently reviewed spans and validate the capture. Verify a multi-turn trajectory, reasoning mode, EOS handling, padding and truncation.
4. After approval and batch verification, use the RTX 3090 exclusively. Plan two short optimizer updates with batch one and accumulation eight. After the short run is stable, probe 8,192 tokens with one separate update and accumulation one. The combined cap is 10 optimizer steps. Monitor peak device allocation and reserved memory, host RAM, temperature and power.
5. Save the adapter, hash its files, reload it on a clean base instance at the same pinned revision, and run a plain generation check and a harmless tool-call check. Capture trainable parameter count and per-step loss and gradient norm. Accept the technical experiment only if labels match, training and gradients remain finite, saved artifacts are readable and reload preserves native generation formatting. Report the 8192 probe separately if it is blocked.

Full precision raw weights for a nominal four billion parameters at two bytes each account for about 7.45 GiB. A theoretical four-bit lower bound is about 1.86 GiB before higher-precision tensors, quantization state, adapters, temporary buffers and activations. These bounds describe weight storage alone. Peak VRAM at 1024 and 8192 remains unmeasured. Record CUDA peak reserved and device peak usage at each context. Estimate full-run wall time by dividing processed input tokens by sustained post-warmup throughput from the verified run, then add measured setup, checkpoint and evaluation durations. Estimate energy from sampled power integrated over elapsed time. Report device-only energy separately from a wall-meter measurement.

The installed Studio data components preserved the explicit labels in CPU checks. The launch procedure depends on authenticated model admission and a guarded first-batch inspection before GPU training. [Studio integration](UNSLOTH_SPARK_TRAINING.md)

## Label capture format

`configs/training/synthetic-mask.json` shows pre-shift causal-LM `input_ids`, `labels`, and zero-based half-open `spans` with `role` and `supervise` flags. Reviewed spans cover every position and distinguish templating, tool outputs, assistant targets and padding. An assistant span may be excluded deliberately. The first token is always excluded because the shifted objective has no preceding token. The validator checks that target labels equal their input token IDs and masked labels are `-100`. Use labels exported from the active collator and independently inspect the native template when annotating the spans. Hidden leakage, template drift and cases dropped during preprocessing require this additional inspection.

## Experiment manifests

Create a run from a committed checkout with `mcl experiment create`. The experiment spec references a training config and an optional dataset object containing a revision, a SHA-256 fingerprint of normalized records and a dataset manifest path. Check the training provenance against that data manifest before recording a start. Paths in the spec are resolved relative to the spec. Record sanitized hardware details and exact backend package versions.

`mcl experiment record RUN_ID RECORD.json` reads a document with `status` and optional `metrics`. Checkpoints, evaluation outputs and error logs are files resolved relative to the record path. The manifest stores filenames and digests. Keep the files in the local artifact store and retain the manifest for aborted, failed and invalidated runs. Manifest writes are atomic. A concurrent record operation fails fast while the manifest lock is present. After a crashed writer, confirm no process owns the run before removing a stale lock. Review any manifest and its linked files for privacy before external publication.
