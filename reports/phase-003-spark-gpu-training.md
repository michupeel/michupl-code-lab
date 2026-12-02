# Phase 003 - Spark GPU training compatibility

Verification date: 2026-12-02. Branch: `research/spark-gpu-training`. This is a technical smoke, not a full SFT, quality evaluation, or benchmark result.

## Result

EXP-001A and both EXP-001B probes completed on one RTX 3090. The first diagnostic run used the existing 0.03 warmup ratio: the two-step short run logged learning rates 0 and 2e-5, and each one-step long probe logged 0. The long probes exercised forward, backward, and optimizer-step code but did not update parameters. This exposed a smoke-only scheduler issue. A controlled repeat set warmup to zero (the 0.03 full-training configuration remains unchanged) and reran the same two short updates and two long probes at nonzero learning rates. Across the diagnostic and corrected runs, 8 optimizer.step calls were made; the final adapter comes from the corrected four-step run. All actual batches were checked against the prepared input IDs, labels, and attention masks before every forward. Losses and gradients were finite, and all 432 adapter tensors changed in the corrected run.

| Corrected run | Actual input length | Supervised tokens | Optimizer steps | Learning rates | Loss | Raw gradient norm before clipping | Wall time | Supervised tokens/s |
| --- | ---: | ---: | ---: | --- | --- | --- | ---: | ---: |
| EXP-001A short, 16 rows | 34-146 | 296 | 2 | 2e-5, 1e-5 | 1.9094, 2.2346 | 6.5022, 8.0894 | 8.35 s | 35.44 |
| EXP-001B max-context, sparse target | 8,192 | 3 | 1 | 2e-5 | 1.3976 | 36.8724 | 26.66 s | 0.113 |
| EXP-001B representative synthetic completion | 8,192 | 279 | 1 | 2e-5 | 0.4454 | 1.5414 | 26.50 s | 10.53 |

EXP-001A processed 746 input tokens (89.32 input tokens/s); each long run processed 8,192 tokens (307.23 and 309.15 input tokens/s). The Trainer clipped gradients at 1.0; the table shows raw norms from step logs. A separate check observed finite post-clip gradients. The first inspected Trainer batch was `[1, 39]` with 18 supervised labels. Across the 16 short examples the Trainer verified 296 supervised and 450 ignored labels. The long rows had 3 and 279 supervised labels. Each actual batch was checked before model forward.

## GPU and memory

- Device: NVIDIA GeForce RTX 3090, compute capability 8.6. The process exposed only this GPU using `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES=0`. No model tensor was on CPU or RTX 5060 Ti.
- BF16 support was verified. 216 NF4 linear layers loaded with double quantization and BF16 compute. Gradient checkpointing was enabled.
- LoRA: rank 32, alpha 64, dropout 0.05 across `q_k_v_proj`, `g_proj`, `out_proj`, `gate_proj`, `up_proj`, and `down_proj` in 36 layers. Observed 216 target modules and 64,899,072 trainable parameters, all CUDA-resident. All 432 adapter tensors changed in the corrected run.
- PyTorch peak allocated: 4.543 GiB at 1024 and 23.170 GiB at 8192. PyTorch also reported 27.104 GiB peak reserved at 8192, above the card's 24 GiB physical capacity and inconsistent with external measurement; do not treat this allocator value as a hardware peak.
- One-second `nvidia-smi` polling during the corrected run measured 24,246 MiB peak used, 100% peak utilization (85.2% mean), 348.42 W peak board power (253.45 W mean), and 65.97 C peak temperature (60.15 C mean). The earlier warmup diagnostic sampled 24,303 MiB and 67.69 C; those are the maxima across both runs. Polling can miss shorter spikes.

Both exact 8,192-token probes completed without OOM. Spark's eager attention came close to filling VRAM, so this is a capacity smoke, not a recommended default context. Start real SFT at shorter context and measure before increasing it.

## Root cause and isolated correction

The running Studio environment reported Torch `2.10.0+cu130`, Transformers `5.5.4`, TRL `0.23.1`, PEFT `0.18.1`, and bitsandbytes `0.50.1`. Model loading failed because Spark's pinned Transformers 4.x `_tied_weights_keys` list conflicts with the Transformers 5 mapping API (`AttributeError: 'list' object has no attribute 'keys'`). The managed Desktop environment was not changed. An ignored Python 3.13 venv pinned Transformers `4.57.1` and reused the Desktop site packages for Torch/CUDA, PEFT, bitsandbytes, Accelerate, and TRL.

The first NF4 forward then exposed a model implementation issue. Spark casts activations to `gate_proj.weight.dtype`; after PEFT wraps a bitsandbytes 4-bit layer, this is the quantized weight storage dtype `uint8`. Torch raised `NotImplementedError: "fused_dropout" not implemented for 'Byte'`. The local ignored overlay unwraps PEFT's `base_layer` at the two decoder casts and selects its `compute_dtype`. Overlay `modeling_spark.py` SHA-256: `cf56154aca72aae5439b41b8e6df66bd95e27749deeed164d132f851d335da91`. Original revision file SHA-256: `9cf0d1ad2b54b9f7088792779ddd8b5cb4d4fe63bfea054da7f2dd16362bcaf4`. All five overlay shards are hard links to the approved snapshot. The Hub cache, source snapshot, and managed Desktop packages were unchanged.

## Unsloth integration and authentication

The Desktop backend remained available: `/api/health` and `/openapi.json` returned 200. The authorized token file did not exist; `/api/train/status` returned 401. No token was printed, copied, or used. Training ran through an isolated `transformers.Trainer` + PEFT + bitsandbytes runner with Transformers 4.57.1 and the Desktop-installed CUDA libraries. This verifies a QLoRA path using Desktop components, **not** a native Studio training job or an Unsloth-accelerated throughput result. Unsloth and its managed install were not modified. Import warned that optional C++ extensions were skipped because installed Torch was below 2.11; this runner did not require those extensions.

## Adapter and generation

- Local-only adapter: `artifacts/local/exp-001-smoke/adapter/adapter_model.safetensors`, 259,654,704 bytes.
- SHA-256: `00c638f7a75d50a334ff7a6d1fe9eb6e54310277ae1df2944b5c5e91bac85d13`.
- 432 finite tensors with expected rank-32 projection shapes. A fresh NF4 base loaded the saved adapter on `cuda:0`; reload passed.
- Greedy plain-code output was identical for base and adapter. This does not show a quality gain.
- The reloaded adapter generated the complete harmless `read_note(name=daily)` Spark tool-call serialization. It was inspected, not executed.
- No generated candidate code ran and no benchmark item was used for training.

## Dataset and baseline status

SI2CA remains 0/32 accepted. The inspected trajectories were too long and ended in unanswered calls; they were not truncated or mislabeled. A possible 1,500-row short-task pilot is Python data from [`open-r1/codeforces-submissions`](https://huggingface.co/datasets/open-r1/codeforces-submissions) `selected_accepted`, joined to [`open-r1/codeforces`](https://huggingface.co/datasets/open-r1/codeforces) `verifiable`, filtered to training-period tasks and deduplicated against all held-out tasks. The publisher reports accepted code executed against public tests, and the problem dataset includes official and optional generated tests. The Hub card's license metadata conflicts (`cc-by-4.0` tag versus ODC-By text); source provenance, per-record rights, and a frozen revision must be resolved before acquiring a sample. Then reproduce tests locally in Docker, measure token lengths, and check LiveCodeBench/EvalPlus overlap. No CodeForces rows were downloaded or locally reverified.

[`SWE-bench/SWE-smith-py`](https://huggingface.co/datasets/SWE-bench/SWE-smith-py) is a later repository-task candidate (MIT card, about 50.9K rows, patches plus FAIL_TO_PASS/PASS_TO_PASS test identifiers), but contexts and source-repository rights require row/repository review and sandbox verification. CoderForge Preview is not the current pilot choice: its card reports 826K rows, 72.8 GB, mixed row licenses, SWE-rebench-derived rows, and preview messages around 11K-789K characters. No full dataset was downloaded.

HumanEval+ and MBPP+ assets and EvalPlus harness pins are staged. No diagnostic generations, official scores, or Qwen-vs-Spark comparison ran. The Spark Q4 inference file is absent and Docker Linux engine unavailable; candidate code must not be graded without an isolated sandbox. Local Qwen Q4/Q8 artifacts exist, but Q8 does not fit a 24 GiB GPU with runtime overhead. See the [EvalPlus runbook](../docs/SPARK_EVALPLUS.md).

## Reproduction

The original weights and private run artifacts live under ignored `artifacts/`. On a Windows host with Unsloth Desktop installed, run from the project root:

```powershell
$studioPython = "$env:USERPROFILE\.unsloth\studio\unsloth_studio\Scripts\python.exe"
uv venv --python $studioPython --system-site-packages artifacts/local/spark-training-venv
uv pip install --python artifacts/local/spark-training-venv/Scripts/python.exe transformers==4.57.1
$env:MCL_UNSLOTH_SITE_PACKAGES = "$env:USERPROFILE\.unsloth\studio\unsloth_studio\Lib\site-packages"
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:CUDA_VISIBLE_DEVICES = "0"
python scripts/prepare_spark_bnb_overlay.py
$env:MCL_SPARK_MODEL_PATH = "$PWD\artifacts\local\spark-bnb-overlay-v2"
artifacts/local/spark-training-venv/Scripts/python.exe scripts/run_spark_gpu_smoke.py
artifacts/local/spark-training-venv/Scripts/python.exe scripts/verify_spark_adapter_reload.py
```

The corrected smoke overrides warmup to zero for four short-run optimizer steps; the full training configuration remains at 0.03. The initial diagnostic plus corrected smoke used eight optimizer.step calls total, within the ten-step authorization. Model weights, adapter, local environment, private paths, failure traces, and Unsloth cache are ignored and excluded from this PR. The scripts check pinned source hashes and fail on batch, placement, target, or finite-value mismatches.

## Git, tests and release

The branch contains code, tests, and documentation only. Weights, adapter, local model overlay, environment, token path, Unsloth compiled cache, and run artifacts are excluded. This prepares v0.2.0 notes but makes no model-quality claim. Publish a release only after this reviewed PR is merged; no model adapter or dataset is published from this smoke.

CPU verification on the project tree: `pytest` collected 73 tests and passed all 73 (two upstream Typer/Click deprecation warnings). Ruff reported `All checks passed!`; `ruff format --check .` reported 57 files already formatted. `git diff --check` passed. The project `.venv` launcher was inaccessible in this session, so pytest was run with the installed Unsloth Python 3.13 interpreter and the isolated venv site-packages on `PYTHONPATH`; this does not alter either environment.
