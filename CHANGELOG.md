# Changelog

## 0.2.0 — Technical training smoke (released)

- Run Spark QLoRA on RTX 3090 for two short-context optimizer steps and two exact 8,192-token probes.
- Verify the real trainer batch, assistant-only labels, CUDA placement, NF4 double quantization, BF16 compute, finite loss and gradients, and a saved/reloaded adapter.
- Add a pinned Transformers 4.57.1 isolated runner and local Spark NF4 activation-dtype overlay. The original model snapshot and Desktop environment remain unchanged.
- Record 0 official benchmark runs and no demonstrated quality improvement. See the [Phase 003 report](reports/phase-003-spark-gpu-training.md).

Version 0.2.0 was published with an annotated Git tag and GitHub Release. The runner was isolated and reused Desktop training components; native Unsloth Studio training was not verified.

## Unreleased - Phase 005 research (PR pending)

- Complete EXP-002: three-epoch Spark QLoRA on RTX 3090 with 45 optimizer steps, per-epoch checkpoints and actual-batch supervision verification.
- Select E2 using the frozen 11-example dev split only; retain all checkpoints and report the E1 failure.
- Evaluate E2 on the independent 12-record within-repository holdout and full HumanEval+/MBPP+ suites in an offline Docker sandbox.
- Report no significant public benchmark gain: +3 HumanEval+ passes and -2 MBPP+ passes versus matched Spark Q4 baseline, with paired confidence intervals crossing zero.
- Document the accepted function/module-level single-repository split limitation; make no unseen-repository or Qwen-superiority claim.
- Keep adapter, merged weights, GGUF, dataset rows and raw generations local; publish no model or dataset.

No v0.3.0 tag or GitHub Release was created; the research change is pending PR review.

## Phase 004 research

- Complete paired, full HumanEval+ and MBPP+ deployment-first baselines for Spark and Qwen on one RTX 3090 using the pinned EvalPlus and llama.cpp revisions.
- Record the quality gap, generation speed, GPU telemetry, full Docker sandbox limits, dataset pilot validation and backward-only memory profile.
- Prepare a private 139-example execution-reproduced pilot; no full SFT or model-quality claim.
- Document the EXP-002 proposal and dataset/attention limitations. See the [Phase 004 reports](reports/).

## 0.1.1 — Spark training compatibility

- Add a revision-pinned Spark training template patch that preserves rendered UTF-8 bytes and token IDs across the tested conversations.
- Export explicit assistant-only labels and validate the installed Studio data path with short and exact 8,192-token synthetic examples.
- Publish the bounded SI2CA pilot findings and pin the deployment-first EvalPlus inputs and run settings.
- Include the pinned Spark tokenizer suite in CPU CI.

The Phase 002 results are extended by the Phase 003 GPU report; no official benchmark scores were produced.
