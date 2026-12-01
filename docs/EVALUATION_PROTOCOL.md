# Evaluation protocol

The initial comparison uses HumanEval+ and MBPP+, a repository diagnostic subset and harmless tool-call smoke tests. The official model comparison fixes the reference at `Qwen/Qwen3.8-27B`, revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`. The model revision is a verified identity. Local inference engine, quantization, reasoning mode and resource fit still need to be measured and recorded. [Qwen model revision](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0)

## Harnesses

The [benchmark catalog](../configs/benchmarks/catalog.json) records official harness links and revisions observed on 2026-12-01. Catalog entries indicate that upstream sources were located. First execution requires pinned benchmark data, a pinned image or resolved environment and an isolation review.

| Suite | Verified reference | Run requirement |
| --- | --- | --- |
| HumanEval+ and MBPP+ | EvalPlus v0.3.1, commit `e5d0ed0bab96280b60b637ec7f15b5e4841b0cb2` | Use the official plus tests and record benchmark data checksums. |
| LiveCodeBench | `release_v6`, harness commit `28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24` | Fix scenario and dates. Release v6 ends in April 2025, so it offers limited evidence of freshness for later models. |
| SWE-bench Verified | `princeton-nlp/SWE-bench_Verified` at `c104f840cc67f8b6eec6f759ebc8b2693d585d4a` | Pin both dataset and evaluator. Document infrastructure failures and isolate the verifier. |
| SWE-bench Pro | v2.0.0, public V2 at dataset revision `2d52cb3df914a3fcf80c7f66738b3a88ae37fc50` | Use the locked offline agent phase and separate re-grading. HARD-51 is a subset. |
| SWE-rebench | Public SWE-bench fork and dated upstream task sets | Freeze the evaluation period and exclude overlapping repositories and commits from training. |
| Terminal-Bench 2 | Official 2.0 Harbor dataset | Pin the 2.0 tasks and exact Harbor environment. The current homepage promotes 4.1. |
| Aider Polyglot | Official leaderboard with 225 Exercism exercises | Pin harness, exercises, environment, edit mode and retry policy. |
| BFCL | Official V4 leaderboard | Report category-level validity and the exact native or text-based function call method. |
| Project repository holdout | Task assembly planned | Publish auditable results and controls once the protocol permits disclosure. |

The two EvalPlus suites cover separate task sets within a shared harness and task family. Include independent contest and repository benchmarks before drawing conclusions about broader engineering capability. [EvalPlus](https://github.com/evalplus/evalplus/tree/v0.3.1) · [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench/tree/28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24) · [SWE-bench](https://www.swebench.com/) · [SWE-bench Pro V2](https://github.com/scaleapi/SWE-bench_Pro-os/tree/v2.0.0/v2) · [SWE-rebench](https://github.com/SWE-rebench) · [Terminal-Bench 2.0](https://hub.harborframework.com/orgs/terminal-bench/datasets/terminal-bench-2) · [Aider](https://aider.chat/docs/leaderboards/) · [BFCL](https://gorilla.cs.berkeley.edu/leaderboard.html)

## Execution and reporting

Prepare dependencies and approved harness assets separately. During evaluation use a temporary workspace, no network, a non-root user, dropped capabilities, no privileged mode, no Docker socket, no host secrets or home directories, CPU and memory ceilings, bounded process and file limits and effective timeouts. Keep the verifier isolated from generated code and confirm the external harness enforces these conditions in the installed container runtime. Prefer audited images pinned by digest. Resolve network-dependent steps before loading any candidate code.

With dependencies and benchmark data already prepared, the pinned EvalPlus harness grades a JSONL file of candidate completions using these commands inside the isolated verifier. Check the pinned harness's input schema and retain its raw output. [EvalPlus CLI source](https://github.com/evalplus/evalplus/blob/e5d0ed0bab96280b60b637ec7f15b5e4841b0cb2/docs/cli.md)

```text
evalplus.evaluate --dataset humaneval --samples humaneval-samples.jsonl
evalplus.evaluate --dataset mbpp --samples mbpp-samples.jsonl
```

The local reporting code consumes externally graded task outcomes. It executes neither samples nor tests. Export scores from the official grader and record wall time measured from request through task termination. Keep the official result and its SHA-256 alongside the processed report. Use one task row per attempted task and record `passed`, `failed`, `timeout` or `error` with its observed duration. Use `diagnostic` or `subset` for partial results. Full official claims require independent verification of complete task membership and adherence to upstream scoring.

```text
uv run --locked mcl benchmark list configs/benchmarks/catalog.json
uv run --locked mcl benchmark summarize configs/benchmarks/synthetic-baseline.json
uv run --locked mcl benchmark compare configs/benchmarks/synthetic-baseline.json configs/benchmarks/synthetic-candidate.json
```

Reports contain success rate with a Wilson 95% interval, outcome counts, median and summed duration across all tasks and a digest of the task IDs. Comparison requires the same IDs and control settings and reports discordant counts and time differences on tasks both models solve. All-task speedup must be read with success and timeout rates. A sum of per-task durations represents total task time across attempts. For concurrent runs record elapsed wall time independently.

## Comparison controls

- In the quality-first track, compare high-quality feasible configurations with matched precision labels. State the hardware limits and record any unresolved mismatch in inference engine, reasoning behavior or kernels.
- In the deployment-first track, use each model's practical local setup. Pin quantization, model revision, engine, reasoning mode and a digest of the native chat template. Describe the comparison as a deployment outcome.
- Use the same task IDs, harness and dataset revisions, environment record, tools, file access, per-task token budget, timeout, number of attempts and common sampling parameters. Record hardware utilization and resource contention. Freeze the development and final evaluation settings before viewing final holdout outcomes.
- Report TTFT, prompt and generation throughput, generated tokens, peak memory, energy where reliable, and failure taxonomy separately. The current comparison schema covers a single attempt per task. Multiple-attempt pass@k, uncertainty on paired effects, and detailed efficiency metrics require additional instrumentation. Predeclare pairing and repeated runs if testing statistical significance.
