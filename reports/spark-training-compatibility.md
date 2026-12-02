# Spark training compatibility

Phase 002, 2026-12-01. Base model `XHToken/Spark-X2.6-4B`, revision `dd52a1a7b18996b0cece79bdbd41a4404e12d00f`, Apache-2.0.

## Zero mask and training patch

The publisher template has no Jinja generation block. Transformers initializes an all-zero mask and only fills ranges emitted by the template's generation blocks. The stock render has an empty span list before offset mapping starts. The result reproduces on Transformers 4.57.6 and the managed Studio Transformers 5.5.4. The same tokenizer maps complete assistant spans after two Jinja tags are added. Reasoning and tool serialization do not explain the original all-zero mask. [Transformers 4.57.6](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/tokenization_utils_base.py) · [Transformers 5.5.4](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/tokenization_utils_base.py) · [TRL template guide](https://huggingface.co/docs/trl/chat_templates) · [TRL template utilities](https://huggingface.co/docs/trl/main/chat_template_utils)

The versioned patch wraps assistant content, serialized calls and their end-of-turn token. System, user, tool replies, assistant role headers, reasoning and its delimiters are conditioning context. In particular, thinking options still affect the inputs and generation prompt, and explicit reasoning remains visible to the model as context. The patch only adds two zero-output tags.

| Artifact | SHA-256 |
| --- | --- |
| Stock `chat_template.jinja` | `480576bd2ef80726a0dba6406d72ca37f4f4f9ca747c7f1c8d159dbdf40f6929` |
| Patched training template | `7660a046b4a06d507d01abec54d0e14d9f5a91ce567b19d117aa9a0d5f233289` |

The 4 conversation fixtures times 3 thinking modes times 2 generation-prompt settings preserved exact UTF-8 bytes and input IDs. Explicit token ownership assertions covered Unicode, system and multiple assistant turns, literal token markers in user code, parallel calls, tool failure and recovery, padding and EOS. The same checks included a terminal tool response. Full 1,024- and 8,192-token examples were retained. Lower limits rejected whole rows to avoid clipped assistant completions. Content outside the tested corpus and runtime collators other than the ones recorded below still require checks. [Versioned patch](../configs/training/spark-template-v1.json) · [Mask tests](../tests/test_spark_masking.py)

## Verified smoke data and Studio

| Prepared set | Examples | Input tokens | Supervised | Ignored before padding |
| --- | ---: | ---: | ---: | ---: |
| Short synthetic | 16 | 746 | 296 | 450 |
| Exact long-context probe | 1 | 8,192 | 3 | 8,189 |

The installed pre-tokenized loader and TRL 0.23.1 collator preserved each ID and label. A CPU test collating all 16 short rows set all 1,590 padded positions to `-100`. The long batch retained all 8,192 input positions. Decoded ownership of the recovery example put both assistant call serializations and the final reply in target spans. The failure message and successful tool output were in conditioning spans.

The installed Studio tokenizer-only loader preserved a patched template placed in a separate project-local directory. Studio's conversational `train_on_completions` uses delimiter-based masking. Use the supported pre-tokenized JSONL path with explicit labels for this smoke. The live API health and schema were reachable. Authenticated preview and model admission remain pending. The public native start path has no documented hook to capture labels before the first forward pass. Full trainer batch verification requires a guarded disposable runner or an upstream-supported equivalent. [Studio integration](../docs/UNSLOTH_SPARK_TRAINING.md)

## Snapshot and hardware

With download approval, fetched 18 allowlisted files into a project-local ignored snapshot. All sizes and Hub digests matched. The five original BF16 shards plus selected metadata total 8,238,999,168 bytes. The shard index and headers agree on 290 tensors and 4,112,079,360 stored BF16 parameters. Both reviewed Python source files matched their pinned SHA-256 values. The download and header checks executed no model code.

At the end of preflight, RTX 3090 (GPU 0) had 21,452 MiB free at 44.78 °C. RTX 5060 Ti (GPU 1) had 15,914 MiB free at 30.28 °C. The host had 34.7 GiB available RAM and the project drive had 48.2 GiB free after download. WDDM reported desktop and application processes, with per-process memory unavailable through NVIDIA's query. Docker Linux engine was unreachable.

**Phase 002 state.** The GPU trainer batch and optimizer steps were still unmeasured when this report was first written. Phase 003 resolved that state; see the [Phase 003 GPU report](phase-003-spark-gpu-training.md) for actual CUDA batch, optimizer, adapter and generation results.

## Reproduction and next run

Stage the three verified small tokenizer assets under `artifacts/spark-tokenizer`, including `tokenizer_config.json` from the same model revision. With `HF_HUB_OFFLINE=1` and a warm uv cache, run:

```text
uv run --locked --offline --with transformers==5.5.4 --with jinja2==3.1.6 pytest
uv run --locked --offline --with transformers==5.5.4 --with jinja2==3.1.6 python scripts/prepare_spark_smoke.py artifacts/spark-tokenizer artifacts/spark-smoke
```

The script writes the patched Jinja with its verified bytes, explicit-label short and long JSONL, and a decoded ownership report locally. The short probe plans two optimizer updates from 16 records, batch one and accumulation eight, one epoch, with evaluation splitting and packing disabled. The separate long probe uses one genuine 8,192-token row with accumulation one and one optimizer update. It isolates the memory check and reduces the requested microsteps. Verify the planned and actual update counts separately. Both use the candidate EXP-001 NF4/double-quantization/BF16 and LoRA configuration, subject to a real admission and pre-forward check. [EXP-001 configuration](../configs/training/exp-001.json)

Full CPU suite with Transformers 5.5.4 passed 73 tests, with two upstream Typer/Click deprecation warnings. All 22 Spark-focused tests also passed on Transformers 4.57.6. Ruff lint and format checks passed. The tokenizer checks run on pinned assets without weights in CI.

## Dataset and baseline

The bounded SI2CA pilot fetched and rendered 32 examples using official Hub byte range requests. Zero reached training admission. The shortest was 9,572 tokens, all ended with an unanswered tool call, and no result was replayed locally. [SI2CA pilot](si2ca-pilot.md)

EvalPlus data artifacts, pinned settings and a local sample generator are ready for deployment-first preflight. Qwen Q4 and Q8 files matched upstream SHA-256. The paired inference smoke still needs Spark Q4 GGUF approval and acquisition, pinned engine load and native rendering confirmation. Grading needs a verified isolated Docker runner. Official scores remain empty. [EvalPlus runbook](../docs/SPARK_EVALPLUS.md)
