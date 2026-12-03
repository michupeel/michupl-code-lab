# Phase 004 — deployment-first baseline

## Result

This is a full, paired, greedy deployment-first baseline, not a quality-first comparison. Both models used `llama.cpp` b12777 (`caea914e9d05153aa32b96a846dca543e7cb16be`), one RTX 3090, context 4,096, parallelism 1, temperature 0, top-p 0.95, seed 42, one sample, 1,024-token completion cap, thinking disabled and a 120-second request timeout. Each official task was sent once. The models retained their own pinned native chat templates and different published Q4 variants: Spark Q4_K_M (3.54 GB) and Qwen UD-Q4_K_XL (17.56 GB). These are practical deployment artifacts, not matched quantization algorithms or a controlled architecture-only comparison. See [the complete run manifest](../configs/benchmarks/exp-001-deployment.json).

Candidate code was never executed on the host. EvalPlus v0.3.1 at `e5d0ed0bab96280b60b637ec7f15b5e4841b0cb2` scored the pinned HumanEval+ v0.1.10 (164 tasks) and MBPP+ v0.2.0 (378 tasks) inside the existing image `sha256:26b118098bef281fe8dfe999bf05f1d5b45374b4e6c00161ec0f30592aef4740`. Grading had no network, a read-only root filesystem, UID 65532, dropped capabilities, `no-new-privileges`, 64-process limit, 2 CPU, 4 GiB RAM, a 4 GiB temporary filesystem and read-only mounts for the test data, candidate samples and grading script. The benchmark tasks were not used for training, adaptive selection or prompt tuning.

## Full scores and generation measurements

| Suite | Model | Base pass | Plus pass (tasks) | Plus rate | Generation time | Completion tokens | Completion tok/s | Timeouts / errors |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HumanEval+ (164) | Spark 4B Q4_K_M | 121 | 117 | 71.34% | 369.80 s | 58,638 | 158.57 | 0 / 0 |
| HumanEval+ (164) | Qwen 27B UD-Q4_K_XL | 153 | 147 | 89.63% | 1,193.35 s | 43,460 | 36.42 | 0 / 0 |
| MBPP+ (378) | Spark 4B Q4_K_M | 275 | 243 | 64.29% | 779.38 s | 124,675 | 159.97 | 0 / 0 |
| MBPP+ (378) | Qwen 27B UD-Q4_K_XL | 340 | 291 | 76.98% | 1,671.53 s | 62,322 | 37.28 | 0 / 0 |

On the 542 paired tasks, Spark solved 360 and Qwen solved 438 under the Plus suite: Spark is 18.29 percentage points lower on HumanEval+ and 12.69 points lower on MBPP+. Spark's summed generation time was 1,149.18 seconds versus Qwen's 2,864.88 seconds (2.49x less elapsed generation time), while it emitted 183,313 versus 105,782 completion tokens. Aggregate completion throughput was 159.52 versus 36.92 tokens/s (4.32x). The timing covers task requests, not model startup, Docker grading, or total experiment setup. The speed result therefore does not compensate for the observed quality gap; it is a deployment trade-off, not evidence the project objective is met.

EvalPlus base and Plus status pairs are retained because the suites are not strict supersets. Spark HumanEval+: 116 pass/pass, 42 fail/fail, 5 pass/fail, 1 fail/pass. Spark MBPP+: 236, 96, 39 and 7 in those same pair categories. Qwen HumanEval+: 147, 11, 6, 0; Qwen MBPP+: 289, 36, 51, 2. Generation completed for every task. No request timed out or errored. `finish_reason=length` occurred on 6/164 Spark HumanEval, 16/378 Spark MBPP, 5/164 Qwen HumanEval and 2/378 Qwen MBPP completions. AST inspection found one syntax-invalid answer in each model's MBPP output; all other answers parsed. These are observed failure signals, not a full semantic failure taxonomy.

The preliminary 8-task diagnostic subset scored 6/8 and 6/8 for Spark HumanEval+/MBPP+, and 8/8 and 7/8 for Qwen. Those same tasks are contained in the full benchmark and the subset is not an independent evaluation. Neither the diagnostic nor full results were used to choose pilot examples.

## GPU and deployment

Both sessions ran the model only on the RTX 3090. Session telemetry reported Spark peak 5,242 MiB, 87% utilization, 75.25 °C and 349.19 W; Qwen peak 23,898 MiB, 100%, 77.28 °C and 351.63 W. The RTX 5060 Ti remained at 127 MiB and 0% utilization during Spark, and peaked at 240 MiB / 6% during Qwen (background display activity). Telemetry is sampled system-wide during each server session; VRAM includes the loaded runtime and sampling can miss short transients. Qwen Q8 (31.46 GB file) was not evaluated because full GPU placement exceeds the card before runtime allocation. The comparison is deployment-first and each model used a different Q4 scheme.

## Readiness and limitations

- The pinned generation harness and both official scorers completed all 1,084 model/task outputs (542 tasks per model) with no generation timeouts or errors.
- The Qwen full run was completed before Spark, sequentially on the same GPU and harness settings.
- Tool-call diagnostics verified schema-shaped harmless function calls but did not execute tools. They are not benchmark scores.
- No LiveCodeBench version was run. No repository-level diagnostic was completed: the selected 139-record pilot is single-file algorithm repair data, not repository tasks, and was not treated as a proxy.
- These public benchmark results cannot be used for adaptive training selection. Use a separate dev set and preserve the benchmark as evaluation-only.
- Quantization, context handling and native templates are model-specific. This does not isolate model size, architecture or training method.
- Benchmark contamination in the foundation models cannot be ruled out; upstream pretraining corpora are not fully known.

Reproduce assets, checksums, Docker limits and exact requests from the [run manifest](../configs/benchmarks/exp-001-deployment.json) and [EvalPlus run guide](../docs/SPARK_EVALPLUS.md). Local generations and graded raw files remain ignored and are not part of the public repository.

## Repository verification

The locked CPU suite collected 73 tests: 53 passed, 20 skipped, 0 failed. The skipped Spark masking integration cases require Transformers, which is intentionally absent from the lightweight CPU environment; two masking tests that do not require it passed. Ruff lint and format checks both passed. The GPU measurements and EvalPlus runs above are separate from these CPU tests.
