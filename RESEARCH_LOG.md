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
