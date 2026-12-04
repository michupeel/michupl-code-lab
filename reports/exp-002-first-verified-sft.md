# EXP-002 — first verified supervised fine-tuning

**Status:** completed, technical success; no demonstrated general coding-quality gain
**Selected checkpoint:** `EXP-002-E2`
**Evaluation date:** 2026-12-04
**Project version:** 0.2.0 (Phase 005 changes are pending review; no release was published)

## Summary

EXP-002 completed three epochs of QLoRA on the approved Spark snapshot, using only the RTX 3090. All 45 optimizer steps ran with finite losses and gradients. The first actual trainer batch was inspected before training, and its labels matched the prepared assistant-only supervision. The selected adapter was saved, checksum-verified, reloaded on CUDA and merged into a private BF16 model. A private Q4_K_M GGUF was created with the same per-tensor quantization layout as the Spark baseline.

Checkpoint choice was frozen before either holdout or public benchmark evaluation. E2 and E3 tied at 2/11 dev tasks with valid syntax on all 11; the predeclared earliest-checkpoint tie-break selected E2. The independent 12-record holdout scored 0/12 for both base and E2 under the same repair prompt and visible doctests. On full public EvalPlus Plus tests, E2 scored 120/164 HumanEval+ and 241/378 MBPP+, versus 117/164 and 243/378 for the matched Spark baseline. The paired differences were small, uncertain and not statistically significant. E2 remains below Qwen3.8-27B on both suites.

This phase establishes that the small training pipeline works. It does not demonstrate an overall quality improvement, broad repository generalization or the project hypothesis.

## Data and split policy

The dataset is `rmems/execution-verified-repair-trajectories` at revision `6fbad1985168ec17a0e3ed40c9a2f3a0088bfaa3`, dataset license Apache-2.0. Its source programs are from `TheAlgorithms/Python` at commit `2067ce6dfb3b0426a88c7a40531e355a5c703cff`, MIT-licensed. The private 139-row prepared file has SHA-256 `0f721bb0ceace38ccad7569b4a05a0c9378a6d232a38226cdc4156bca8f2b310`.

The accepted pilot policy keeps **116 train / 11 dev / 12 holdout** unchanged. Every split comes from the same repository. Source functions and modules are separated across splits, and existing exact/near-duplicate and benchmark-contamination checks were retained. This is an explicit pilot exception to repository-level isolation: dev and holdout measure within-repository generalization, not generalization to unseen repositories. Repository-level isolation remains required for future multi-repository experiments.

The fixed train split contains 80,990 rendered input tokens and 35,726 supervised assistant tokens per epoch, with no invalid or truncated training completion. Its exact prepared-file fingerprint and source provenance remain local; no dataset rows were added to Git. The 11-row dev split and its `2/11` base score were frozen before training. HumanEval+ and MBPP+ tasks and solutions were not used for training or checkpoint selection. The source-reported hidden tests are not claimed as locally reproduced.

## Training method and verification

| Setting | Value |
| --- | --- |
| Base | `XHToken/Spark-X2.6-4B` @ `dd52a1a7b18996b0cece79bdbd41a4404e12d00f` |
| Method | QLoRA, NF4, double quantization |
| Compute | BF16 on NVIDIA RTX 3090; no CPU offload; RTX 5060 Ti not used |
| Sequence limit | 2,048; packing disabled |
| LoRA | rank 16, alpha 32, dropout 0.05 |
| Optimizer | AdamW 8-bit; learning rate 1e-5; cosine schedule; 3% warmup |
| Batch | 1 per device; gradient accumulation 8; gradient checkpointing |
| Other | seed 42; max grad norm 0.3; 3 epochs |
| Software | Torch 2.10.0+cu130, Transformers 4.57.1, PEFT 0.18.1, bitsandbytes 0.50.1 |

The first real batch had 540 input tokens, 229 supervised tokens and no padding. Model parameters, batch tensors and the 32,449,536 trainable LoRA parameters were on CUDA. NF4 was present in 216 adapted modules: `q_k_v_proj`, `g_proj`, `out_proj`, `gate_proj`, `up_proj` and `down_proj`. Trainer token counts were checked across accumulation windows: the 42 full eight-microbatch windows and three four-microbatch final windows had supervised-token denominators equal to the sum of their actual labels. This preserves token-weighted loss with variable completion lengths.

With 116 one-example batches and accumulation 8, the final short group produces `ceil(116 / 8) = 15` optimizer steps per epoch, 45 total. The trainer completed all 45. It recorded 107,178 supervised-token presentations over the three epochs (35,726 per epoch). The final train loss was 0.04396. Pure training took 244.21 seconds across the three epochs; the 1,268.13-second Trainer wall time includes the three on-GPU development generation/evaluation callbacks.

| Checkpoint | Step | Mean training loss in epoch | Validation loss | Dev syntax-valid | Dev visible-test pass | Length hits | Adapter SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| E1 | 15 | 0.08058 | 0.05930 | 0/11 | 0/11 | 1 | `b6b1e8a725ed4124fc1c373200a368955cb15e7f59f825419d9ad174ac23f4b6` |
| E2 | 30 | 0.03365 | 0.02439 | 11/11 | 2/11 | 0 | `6858d68ba28f8bdf4f381e95c45b3abb0ec66e37a0f07720fdfcfc3029fd9006` |
| E3 | 45 | 0.01765 | 0.02347 | 11/11 | 2/11 | 0 | `342db4339d18b7f343f407889389fb107bdd10258c6e731650669135d8b5735f` |

E2 and E3 each passed the same two dev tasks as the base; neither introduced a new dev pass or regressed a base dev pass. Validation and training loss alone did not choose the checkpoint. Since E2 and E3 tied on the primary 11-example dev visible-test count and both had valid syntax with no length hit, the prespecified earliest-checkpoint rule selected E2. A one-task change on this small dev set is weak evidence.

All gradients and losses were finite; 432 trainable tensors changed. Across training, allocator peak was 6.816 GiB allocated and 10.25 GiB reserved. One-second system telemetry sampled 12,871 MiB peak GPU use, 100% peak utilization, 71.97 °C peak temperature and 347.43 W peak power during training. Allocator and system-wide telemetry measure different memory quantities. The isolated runner reused pinned components from Unsloth Desktop; this was **not native Unsloth Studio training**.

## Adapter and deployment artifact checks

The selected adapter contained 432 finite tensors and passed SHA-256 validation. It was reloaded on the RTX 3090 and generated successfully. A harmless native-format tool call parsed correctly for both base and adapted model; this is a single schema smoke test, not a broad tool-use benchmark. The selected adapter checksum is `6858d68ba28f8bdf4f381e95c45b3abb0ec66e37a0f07720fdfcfc3029fd9006`.

The adapter was merged into the pinned BF16 base and converted using `llama.cpp` revision `caea914e9d05153aa32b96a846dca543e7cb16be`. The private E2 Q4_K_M candidate SHA-256 is `6eb45d655280b751a9eadbb6afd347a036c15f161cefe59c0879e185fbb141a8`. Its 291 tensor names, shapes and per-tensor quantization types exactly match the baseline GGUF; candidate size is 3,543,442,144 bytes. This controls the output-head/tensor-layout discrepancy found in an initial generic Q4 conversion. Adapter, merged BF16 and GGUF artifacts remain local and are not published.

## Evaluation protocol

The base Spark and trained E2 used the same `llama.cpp` b12777 build (`caea914e9d05153aa32b96a846dca543e7cb16be`), RTX 3090, context 4,096, one parallel slot, native Spark chat template, greedy temperature 0, top-p 0.95, seed 42, one sample, 1,024 completion-token limit, thinking disabled and 120-second request timeout. EvalPlus v0.3.1 (`e5d0ed0bab96280b60b637ec7f15b5e4841b0cb2`) scored HumanEval+ v0.1.10 (164 tasks) and MBPP+ v0.2.0 (378 tasks). Each completion was generated once. Candidate code ran only in the pinned EvalPlus Linux image, offline, non-root, with read-only root/input mounts, dropped capabilities, no-new-privileges, 64-process limit, 2 CPUs and 4 GiB memory. MBPP+ needed a 2 GiB temporary filesystem for EvalPlus's expected-output cache; a 256 MiB attempt failed with `ENOSPC` before scoring, then the same scorer passed with the larger isolated tmpfs.

Spark base and E2 deployment artifacts are both Q4_K_M with the same verified per-tensor quantization map. The existing Qwen result is retained from Phase 004 and is a deployment comparison using its published UD-Q4_K_XL artifact, not a quantization-matched architecture experiment. Public benchmark results were not used to select E2 and should not be interpreted as an independent private holdout.

## Full public benchmark results

Pass@1 here means one greedy completion per task; reported scores are EvalPlus **Plus** passes. Time is summed generation request time, excluding server startup and sandbox scoring.

| Suite | Model | Plus passes | Score | Generation time | Completion tokens | Completion tok/s | Length finishes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HumanEval+ (164) | Spark base Q4_K_M | 117 | 71.34% | 369.80 s | 58,638 | 158.57 | 6 |
| HumanEval+ (164) | Spark EXP-002 E2 Q4_K_M | 120 | 73.17% | 533.44 s | 85,270 | 159.85 | 8 |
| HumanEval+ (164) | Qwen3.8-27B UD-Q4_K_XL | 147 | 89.63% | 1,193.35 s | 43,460 | 36.42 | 5 |
| MBPP+ (378) | Spark base Q4_K_M | 243 | 64.29% | 779.38 s | 124,675 | 159.97 | 16 |
| MBPP+ (378) | Spark EXP-002 E2 Q4_K_M | 241 | 63.76% | 1,021.97 s | 164,995 | 161.45 | 30 |
| MBPP+ (378) | Qwen3.8-27B UD-Q4_K_XL | 291 | 76.98% | 1,671.53 s | 62,322 | 37.28 | 2 |

### Paired E2 versus Spark base outcomes

| Suite | Pass→Pass | Pass→Fail | Fail→Pass | Fail→Fail | New passes | Regressions | Net | Absolute change | Relative change | Paired 95% bootstrap CI | Exact McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HumanEval+ | 108 | 9 | 12 | 35 | 12 | 9 | +3 | +1.83 pp | +2.56% | [−3.66, +7.32] pp | 0.664 |
| MBPP+ | 216 | 27 | 25 | 110 | 25 | 27 | −2 | −0.53 pp | −0.82% | [−4.23, +3.17] pp | 0.890 |

Differences are small and uncertain; both intervals include zero. Across the combined 542 tasks, the net difference is +1 task (+0.18 percentage points), with 37 fail→pass and 36 pass→fail transitions. The Qwen score remains 27 tasks above E2 on HumanEval+ and 50 tasks above on MBPP+; paired differences are −16.46 pp and −13.23 pp, respectively. E2's token generation rate is similar to the base, but its responses are longer: mean completion length grew from 358 to 520 tokens on HumanEval+ and from 330 to 436 on MBPP+. Request time increased 44% and 31%, and length-limit hits rose from 6 to 8 and 16 to 30. These observations do not establish why the output length changed.

The paired task outcomes against the existing Qwen baseline were:

| Suite | Pass→Pass | Pass→Fail (E2 regression) | Fail→Pass (E2 solves) | Fail→Fail | E2 difference | Paired 95% bootstrap CI | Exact McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HumanEval+ | 116 | 31 | 4 | 13 | −16.46 pp | [−23.17, −10.37] pp | 3.47×10⁻⁶ |
| MBPP+ | 230 | 61 | 11 | 76 | −13.23 pp | [−17.46, −8.99] pp | 1.55×10⁻⁹ |

Across both suites versus Spark base, the paired bootstrap 95% interval for the combined +0.18 pp change is [−2.95, +3.32] pp and the exact McNemar p-value is 1.00. Versus Qwen, E2 has 27 fewer HumanEval+ and 50 fewer MBPP+ passes. The Qwen comparison is a repeated public benchmark comparison, not independent evidence of unseen-task generalization.

The public benchmark result is not a clear quality gain. If mechanically divided by the 107,178 supervised training-token presentations, the net change is +28.0 HumanEval+ tasks and −18.7 MBPP+ tasks per million presentations; divided by 244.21 seconds of optimizer training time, the changes are +44.2 and −29.5 tasks per GPU-hour. These ratios are descriptive arithmetic on public benchmark outcomes, not causal efficiency estimates or evidence of generalization.

## Repository repair holdout and tool-call check

Base Spark and E2 each generated on the same 12 frozen heldout prompts, with the assistant reference solution withheld. Both achieved 0/12 locally reproduced visible-doctest passes. All 12 responses from each model were syntax errors when the raw completion was compiled; no candidate code was run on the host. E2 hit the 1,024-token limit on 6/12 answers, versus 1/12 for base. This is a within-`TheAlgorithms/Python` pilot evaluation, not hidden-test evidence or unseen-repository generalization.

The harmless native tool-call output passed the schema check for both models after adapter reload. It is only one deterministic smoke case; tool-call quality and regression rates need a larger independent test set.

## Limitations and decision

- The training data is 116 short single-function algorithm repairs from one MIT-licensed repository. The accepted function/module split does not demonstrate repository-level generalization and has no repository navigation, multi-file editing or real agent trajectories.
- Eleven dev tasks give a coarse checkpoint signal. E2 and E3 tied at 2/11; E2 selection follows the prespecified earliest-on-tie rule, not strong evidence that E2 is better.
- HumanEval+/MBPP+ are public comparison suites; unknown pretraining contamination in base models cannot be ruled out. Their outcomes were evaluation-only in this experiment.
- E2 did not improve MBPP+, the combined benchmark delta is one task, and paired uncertainty is wide. No claim of a quality improvement is supported.
- Qwen comparison retains its deployment Q4 type and is not a matched-quantization architecture comparison.
- Tool testing is a schema smoke, not a tool-use benchmark. Holdout outputs demonstrate a response-format/length failure for this repair prompt, not hidden test performance.
- Native Unsloth Studio training remains unverified. No adapter, merged model, GGUF or dataset was published.

**Decision:** mark the first supervised training experiment technically complete and preserve all outcomes. Do not automatically start another SFT or publish a model. A next experiment should first address long analysis before code and response-length behavior with a separate dev prompt study, then use a larger multi-repository train/dev/holdout split and pre-register its checkpoint rule. This pilot result alone does not justify adaptive sampling or a benchmark-improvement claim.

## Reproduction artifacts

The code/configuration and sanitized aggregate results are tracked. Raw data rows, checkpoints, model weights, generated code, per-task answer files and telemetry remain ignored local artifacts. Run details are in `configs/benchmarks/exp-002-finetuned-deployment.json`; training and conversion entry points are under `scripts/`. The selected adapter SHA-256 is recorded above; full local artifact manifests are not public weights.
