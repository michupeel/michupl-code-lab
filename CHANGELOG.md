# Changelog

## 0.2.0 — Technical training smoke (unreleased)

- Run Spark QLoRA on RTX 3090 for two short-context optimizer steps and two exact 8,192-token probes.
- Verify the real trainer batch, assistant-only labels, CUDA placement, NF4 double quantization, BF16 compute, finite loss and gradients, and a saved/reloaded adapter.
- Add a pinned Transformers 4.57.1 isolated runner and local Spark NF4 activation-dtype overlay. The original model snapshot and Desktop environment remain unchanged.
- Record 0 official benchmark runs and no demonstrated quality improvement. See the [Phase 003 report](reports/phase-003-spark-gpu-training.md).

## 0.1.1 — Spark training compatibility

- Add a revision-pinned Spark training template patch that preserves rendered UTF-8 bytes and token IDs across the tested conversations.
- Export explicit assistant-only labels and validate the installed Studio data path with short and exact 8,192-token synthetic examples.
- Publish the bounded SI2CA pilot findings and pin the deployment-first EvalPlus inputs and run settings.
- Include the pinned Spark tokenizer suite in CPU CI.

The Phase 002 results are extended by the Phase 003 GPU report; no official benchmark scores were produced.
