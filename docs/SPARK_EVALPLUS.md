# EXP-001 deployment-first EvalPlus baseline

The baseline uses the same `llama.cpp` build, one RTX 3090, one parallel slot, a 4,096-token context and one greedy completion per task. Thinking is disabled, the completion cap is 1,024 tokens, and the client uses a 120-second timeout. This measures the two pinned deployments with their respective GGUF quantizations. Keep training inputs and any adaptive selection independent of these evaluation tasks. [Run configuration](../configs/benchmarks/exp-001-deployment.json)

## Verified assets and remaining checks

| Asset | Local evidence |
| --- | --- |
| HumanEval+ v0.1.10 | Official gzip and uncompressed SHA-256 verified, 164 unique task IDs |
| MBPP+ v0.2.0 | Official gzip and uncompressed SHA-256 verified, 378 unique task IDs |
| EvalPlus v0.3.1 | Tag resolves to the pinned commit. The release code and exact source archive were inspected. |
| Qwen3.8-27B UD-Q4_K_XL | Local GGUF present at pinned revision, 17,559,178,144 bytes. SHA-256 matches the published LFS digest. |
| Qwen3.8-27B UD-Q8_K_XL | Local GGUF present at the same revision, 31,457,991,680 bytes. SHA-256 matches the published LFS digest `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`. Full offload exceeds 24 GiB before allocating runtime memory. |
| Spark-X2.6-4B Q4_K_M | Published artifact and LFS digest pinned, 3,543,441,312 bytes. Artifact absent from the default local Hugging Face cache. |
| `llama.cpp` b12777 | Release assets and engine source pinned. Source lists both `spark2_5` and `qwen35`. Build identity, loadability, NVIDIA placement and rendered requests need on-device verification. |

Both local Qwen files embed template SHA-256 `12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce`. Qwen's published native template has a different SHA-256. The plan explicitly passes the pinned base model template for each model and checks that the runtime applies it. Keep the Qwen Q8 variant for a separate experiment with an explicit placement plan. [EvalPlus dataset implementation](https://github.com/evalplus/evalplus/tree/e5d0ed0bab96280b60b637ec7f15b5e4841b0cb2/evalplus/data) · [Qwen weights](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/4ca720788d1e01f1bff70c033e0d0028fd02e502) · [Spark weights](https://huggingface.co/XHToken/Spark-X2.6-4B-GGUF/tree/9d716770ac7477776de5f891f70cdf98b003a5cd) · [Engine release](https://github.com/ggml-org/llama.cpp/releases/tag/b12777)

## Generate samples after approval

Stage the pinned Windows CUDA 13.5 archives in a local directory. Check both digests from the run configuration before extracting. The `llama-server --version` output must identify revision `caea914`; use a build from the pinned source revision if the archived executable reports another commit. Obtain both native templates at their pinned base model revisions and verify them separately from the GGUF files. The Spark inference artifact requires its own approval to download.

Run from the repository root in PowerShell with the local paths assigned to `$server`, `$gguf` and `$template`. Fill `$alias` with `spark` or `qwen` and repeat sequentially, stopping the previous server before loading the other model.

```powershell
$config = Get-Content -Raw configs/benchmarks/exp-001-deployment.json | ConvertFrom-Json
$model = $config.models.$alias
if ((Get-FileHash -LiteralPath $gguf).Hash -ne $model.sha256) { throw 'GGUF hash mismatch' }
if ((Get-FileHash -LiteralPath $template).Hash -ne $model.chat_template_sha256) { throw 'Template hash mismatch' }
& $server --version
nvidia-smi --query-gpu=index,name,memory.free --format=csv
$env:CUDA_VISIBLE_DEVICES = (nvidia-smi --id=0 --query-gpu=uuid --format=csv,noheader).Trim()
& $server --list-devices
& $server --model $gguf --alias $alias --chat-template-file $template --jinja `
  --host 127.0.0.1 --port 8081 --device CUDA0 --gpu-layers all --fit off `
  --ctx-size 4096 --parallel 1 --reasoning off --no-cache-prompt --timeout 120
```

Confirm index `0` currently maps to the RTX 3090 before selecting its UUID. Review startup logs and telemetry for placement, context size and available memory. Check `GET /v1/models` for the expected alias. Use `POST /apply-template` with a benign system/user prompt and `"chat_template_kwargs":{"enable_thinking":false}` to inspect native rendering. Verify one benign completion fits the context with the expected settings. An OOM, placement mismatch or rejected template blocks that configuration. [Pinned server reference](https://github.com/ggml-org/llama.cpp/blob/caea914e9d05153aa32b96a846dca543e7cb16be/tools/server/README.md)

Download these small data assets from the URLs in the config into the ignored `artifacts/evalplus` directory. Once the server passes preflight and the full run is approved, use a separate terminal to generate samples. The target directory must be absent.

```powershell
python scripts/generate_evalplus_samples.py humaneval artifacts/evalplus/HumanEvalPlus.jsonl.gz $alias artifacts/evalplus/$alias-humaneval
python scripts/generate_evalplus_samples.py mbpp artifacts/evalplus/MbppPlus.jsonl.gz $alias artifacts/evalplus/$alias-mbpp
```

The generator sends only task prompts to the local server. It uses the EvalPlus v0.3.1 instruct prompt structure and passes the pinned generation parameters on every request. It records server usage, elapsed time and generation outcome, including one empty solution for a failed generation so the task stays in the denominator. The 120-second timeout applies to blocking HTTP operations and late completed responses are classified as timeouts. The generator never executes candidate code. [EvalPlus generation source](https://github.com/evalplus/evalplus/blob/e5d0ed0bab96280b60b637ec7f15b5e4841b0cb2/evalplus/codegen.py) · [EvalPlus chat provider](https://github.com/evalplus/evalplus/blob/e5d0ed0bab96280b60b637ec7f15b5e4841b0cb2/evalplus/provider/openai.py)

## Grade in the Docker Linux engine

Build the grader online before running candidates. Download the pinned EvalPlus source archive from `https://codeload.github.com/evalplus/evalplus/tar.gz/e5d0ed0bab96280b60b637ec7f15b5e4841b0cb2` and verify its SHA-256. Use one resulting image ID for both models. The commands below assume a Bash shell connected to the Docker Linux engine and the repository root as the working directory.

```bash
cd artifacts/evalplus
archive=evalplus-e5d0ed0bab96280b60b637ec7f15b5e4841b0cb2.tar.gz
echo "9586c229e27fded15a67eb9c306a4b7b26aec920d16abadd9e6f4bb34ea83551  $archive" | sha256sum -c - || exit 1
mkdir -p grader-build
cp "$archive" grader-build/
docker build --platform linux/amd64 --iidfile grader-image-id -f - grader-build <<'DOCKERFILE'
FROM python:3.11.14-slim-bookworm@sha256:65a93d69fa75478d554f4ad27c85c1e69fa184956261b4301ebaf6dbb0a3543d
COPY evalplus-e5d0ed0bab96280b60b637ec7f15b5e4841b0cb2.tar.gz /opt/evalplus.tar.gz
RUN pip install --no-cache-dir /opt/evalplus.tar.gz
DOCKERFILE
```

Run the following from `artifacts/evalplus` for each `alias` and `dataset` pair. Verify both data archives against the manifest before mounting. The verifier receives three read-only files and writes to container tmpfs. The host captures the grading JSON via stdout. EvalPlus uses both datasets in the sanitizer, even when scoring one suite at a time. MBPP+ needs a larger writable tmpfs for its expected-output cache; a 256 MiB mount failed with `ENOSPC` before scoring. Use the 2 GiB mount below with the same 4 GiB container memory limit.

```bash
alias_name=spark
dataset=humaneval
run_dir="$PWD/$alias_name-$dataset"
printf '%s\n' \
  '272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101  HumanEvalPlus.jsonl.gz' \
  'af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63  MbppPlus.jsonl.gz' \
  | sha256sum -c - || exit 1
docker run --rm --platform linux/amd64 --network none --read-only \
  --user 65532:65532 --cap-drop ALL --security-opt no-new-privileges \
  --pids-limit 64 --memory 4g --cpus 2 --tmpfs /tmp:rw,nosuid,nodev,noexec,size=2g \
  --env HOME=/tmp --env XDG_CACHE_HOME=/tmp/cache --env PYTHONDONTWRITEBYTECODE=1 \
  --mount "type=bind,source=$PWD/HumanEvalPlus.jsonl.gz,target=/input/human.gz,readonly" \
  --mount "type=bind,source=$PWD/MbppPlus.jsonl.gz,target=/input/mbpp.gz,readonly" \
  --mount "type=bind,source=$run_dir/samples.jsonl,target=/input/samples.jsonl,readonly" \
  "$(cat grader-image-id)" /bin/sh -eu -c '
    cd /tmp
    ulimit -f 8388608
    gzip -dc /input/human.gz > HumanEvalPlus.jsonl
    gzip -dc /input/mbpp.gz > MbppPlus.jsonl
    export HUMANEVAL_OVERRIDE_PATH=/tmp/HumanEvalPlus.jsonl
    export MBPP_OVERRIDE_PATH=/tmp/MbppPlus.jsonl
    cp /input/samples.jsonl samples.jsonl
    evalplus.sanitize --samples samples.jsonl >&2
    evalplus.evaluate --dataset "$1" --samples samples-sanitized.jsonl --parallel 2 \
      --min_time_limit 1.0 --gt_time_limit_factor 4.0 >&2
    cat samples-sanitized_eval_results.json
  ' sh "$dataset" > "$run_dir/graded.json"
```

## Phase 004 results

Full paired results are complete for 164 HumanEval+ v0.1.10 and 378 MBPP+ v0.2.0 tasks per model. Spark Q4_K_M scored 117/164 and 243/378 Plus passes; Qwen UD-Q4_K_XL scored 147/164 and 291/378. Request generation time totals were 1,149.18s and 2,864.88s, respectively. All generations completed without timeout or error. Both graders used the existing pinned image digest `sha256:26b118098bef281fe8dfe999bf05f1d5b45374b4e6c00161ec0f30592aef4740`, offline, non-root and resource-limited. Detailed results, status pairs, templates, quantization and limits are documented in the [Phase 004 baseline report](../reports/phase-004-baseline-evaluation.md). Raw generations and grader outputs remain local and ignored. [Pinned grader](https://github.com/evalplus/evalplus/blob/e5d0ed0bab96280b60b637ec7f15b5e4841b0cb2/evalplus/evaluate.py)
