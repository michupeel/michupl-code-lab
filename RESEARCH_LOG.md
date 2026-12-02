# Research log

## 2026-12-01 — Host discovery and CPU foundation

**Baseline.** Empty project workspace. The primary candidate and reference are pinned in [technical discovery](docs/TECHNICAL_DISCOVERY.md). No training, model-quality inference or official benchmark run took place.

**Verification.** Real hardware telemetry and the managed Studio health and OpenAPI worked. The default Hugging Face cache had no original Spark weights. The pinned Spark template rendered tool exchanges in a CPU tokenizer check. Its stock assistant mask selected zero tokens in the checked conversation. The offline label validator caught synthetic user and tool target leakage.

**Controlled diagnostic.** Dataset preparation took five synthetic rows, rejected one failed execution record and one overlapping reference record, and returned two training rows and one development row. The fixture evaluator compared three paired synthetic task outcomes, including a timeout on each side. It retained all attempts in timing totals of 17 and 14 seconds.

**Software checks.** The locked Windows Python 3.12.9 environment passed 48 CPU tests with two upstream Typer/Click deprecation warnings. The suite covers dataset preparation, masking, experiment tracking, outcome reporting, host report generation and simulated Studio failures. Hardware checks were read-only GPU telemetry and live Studio discovery.

**Decision.** Keep Spark selected. Validate exact snapshot admission through Studio, inspect actual token labels, and use the RTX 3090 alone when the prerequisites are satisfied. Record the backend error if admission fails. [Training protocol](docs/TRAINING_PROTOCOL.md)

**Reproduction.** The native template check is now reproducible with two pinned tokenizer assets. The tool diagnostic selected 0/105 or 0/156 tokens depending on thinking mode. An end-to-end CPU check created and reloaded a planned EXP-001 manifest bound to the first Git commit. GitHub Actions completed the initial CPU checks. [Tokenizer check](docs/TECHNICAL_DISCOVERY.md#reproduce-the-tokenizer-diagnostic) · [Initial CI](https://github.com/michupeel/michupl-code-lab/actions/runs/46741992738)

## Phase 002 — Spark training compatibility

The stock Spark template emitted no assistant generation spans. Two local Jinja annotations preserved rendered bytes and input IDs across the tested cases while supervising assistant content, calls and EOS. Reasoning is context. The installed Studio pre-tokenized loader and TRL collator preserved 296 target labels in the short fixture and three in the exact 8,192-token fixture. Downloaded and verified the approved original BF16 snapshot. The actual GPU trainer batch and optimizer steps remain pending. The bounded SI2CA pilot admitted zero records. EvalPlus benchmark data and run settings are pinned. [Compatibility report](reports/spark-training-compatibility.md)

Phase 002 was merged in [PR #1](https://github.com/michupeel/michupl-code-lab/pull/1) at `5b5050672dbb0d27a7c8de8aed4eeb402df4a7fd`. Version 0.1.1 closes the CPU compatibility phase. EXP-001 remains `PLANNED`. Phase 003 starts with model admission, exact first-batch inspection and separately authorized GPU execution. [Training protocol](docs/TRAINING_PROTOCOL.md)

## 2026-12-02 — Phase 003 Spark GPU technical smoke

**Blockers and controlled changes.** The managed Studio stack (Torch 2.10.0+cu130, Transformers 5.5.4, PEFT 0.18.1, bitsandbytes 0.50.1) loaded the pinned architecture but failed on a Transformers 5 tied-weight API change. An isolated Python 3.13 environment pinned Transformers 4.57.1 while reusing Desktop Torch/CUDA, PEFT and bitsandbytes. Its first NF4 forward exposed a Spark remote-code cast from BF16 activations to the quantized weight's `uint8` storage dtype. A versioned local overlay unwraps PEFT's `base_layer` and uses its `compute_dtype`; model weight shards are hard-linked and the pinned snapshot is unchanged. The backend's `/api/train/status` returned 401 and the approved token path was absent, so training used the isolated runner rather than Studio's authenticated API.

**Measurement.** The actual Trainer batches matched prepared IDs, labels and attention masks before each forward. EXP-001A completed two optimizer steps at length 1024 using all 16 synthetic rows (746 input tokens, 296 supervised). EXP-001B completed two separate one-step updates at exactly 8192 tokens: one with three supervised tokens, one with 279. All losses and gradients were finite; 64,899,072 LoRA parameters across 216 target modules were on the RTX 3090 and changed. The saved adapter passed SHA-256/tensor checks, was reloaded on CUDA, and generated a syntactically valid harmless tool call. Its greedy plain-text sample matched the base output, so this smoke makes no quality claim. Peak `nvidia-smi` sampled use was 24,303 MiB at 67.69 C and 348.2 W. CUDA allocator reserved-memory reporting exceeded physical card capacity and is flagged as unreliable in the report.

**Decision.** Mark the technical smoke complete, not full SFT or EXP-001 quality evaluation. Keep the existing native model snapshot and Desktop install untouched. Use shorter contexts for the first dataset SFT until the dense eager-attention implementation is improved or a lower-risk sequence policy is tested. Official EvalPlus remains unrun because candidate code cannot be graded safely without the unavailable Linux sandbox. SI2CA still admits 0/32. Open-R1 CodeForces accepted Python solutions are the leading short-task pilot candidate, but conflicting license metadata (CC-BY tag vs ODC-By in the card) must be resolved before download. [Phase 003 report](reports/phase-003-spark-gpu-training.md)

**Release state.** Prepare v0.2.0 notes on this branch for review; do not publish weights, an adapter, a dataset, a release tag or a benchmark claim from this smoke. Full execution-verified SFT and paired evaluation are the next research experiment.
