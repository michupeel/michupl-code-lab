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

**Release state.** Version 0.2.0 was subsequently merged and released as an annotated tag; it contains no model weights, adapter or benchmark claim. The smoke used an isolated runner, not native Unsloth Studio.

## 2026-12-02 — Phase 004 baseline, pilot and memory profile

**Baseline.** Using pinned EvalPlus v0.3.1 and llama.cpp b12777 on one RTX 3090, Spark Q4_K_M scored 117/164 HumanEval+ and 243/378 MBPP+. Qwen3.8-27B UD-Q4_K_XL scored 147/164 and 291/378. Spark generated 183,313 completion tokens in 1,149.18 task seconds (159.52 tok/s); Qwen generated 105,782 in 2,864.88 seconds (36.92 tok/s). Spark was 2.49x faster by summed request time, with a 18.29-point HumanEval+ and 12.69-point MBPP+ score gap. This deployment-first result does not show the quality target is achieved. No timeout or generation error occurred. Peak sampled VRAM was 5,242 MiB Spark and 23,898 MiB Qwen. Full setup and status-pair counts are in the [baseline report](reports/phase-004-baseline-evaluation.md).

**Sandbox.** The pinned EvalPlus Docker image graded candidate outputs offline as non-root, with read-only root/mounts, dropped capabilities, no-new-privileges, process, CPU and memory limits, and temporary writable storage. No candidate code ran on the host. Both full official suites completed.

**Data.** A private 139-example pilot was prepared from `rmems/execution-verified-repair-trajectories` at revision `6fbad1985168ec17a0e3ed40c9a2f3a0088bfaa3`, Apache-2.0, with MIT TheAlgorithms/Python provenance. All 243 available source examples passed a local visible doctest replay (mutants failed, repairs passed); hidden tests were metadata only. The pilot contains 116 train, 11 dev and 12 holdout unique programs. It is short single-file algorithm repair, not repository-agent data. CoderForge trajectory sampling showed that preserving full preceding context leaves no assistant turn prefix under 4,096 tokens; no mechanical truncation was used. See [dataset discovery](reports/phase-004-dataset-discovery.md).

**Memory.** Backward-only profiling with 211 supervised tokens measured eager reserved memory at 4.88, 6.13, 9.25, 16.15 and 21.26 GiB for lengths 512, 1,024, 2,048, 4,096 and 6,144. The 6,144 run left 678 MiB system-reported free; 8,192 remains unsafe as a training default. A temporary SDPA substitution lowered reserved memory by about 1.92 GiB at 6,144, but is not yet validated as a supported Spark/Unsloth path. Proposed EXP-002 uses 2,048 context and the 116-record train split; it has not been approved or launched. Full measurements and caveats are in the [memory report](reports/phase-004-memory-profile.md).

**Decision.** Do not claim benchmark superiority. Keep benchmark tasks evaluation-only. Start with the small pilot only after reviewing EXP-002; separately build repository/tool data because this pilot does not cover those capabilities. No full SFT ran in Phase 004.
