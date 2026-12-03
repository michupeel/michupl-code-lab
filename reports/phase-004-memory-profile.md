# Phase 004 — Spark QLoRA memory profile

## Setup

Backward-only profiling used the pinned Spark revision `dd52a1a7b18996b0cece79bdbd41a4404e12d00f` in the isolated runner (Transformers 4.57.1 with Unsloth Desktop Torch/CUDA, bitsandbytes and PEFT components). The runner pinned CUDA visibility to the RTX 3090 UUID; no CPU offload or optimizer steps were used. QLoRA used NF4 with double quantization, BF16 compute, gradient checkpointing, rank 32 / alpha 64 and 216 quantized linear modules. There were 64,899,072 trainable adapter parameters. The example was a real pilot record with 211 supervised assistant tokens; synthetic ignored context was inserted to reach each exact input length. Thus this profile measures a fixed-supervision backward pass at each context length, not a representative distribution of full training samples.

## Measurements

| Attention path | Input tokens | Supervised tokens | Peak allocated | Peak reserved | Backward pass | Input tok/s | Loss | Gradient norm | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 512 | 211 | 4.501 GiB | 4.877 GiB | 0.603 s | 849 | 0.08248 | 0.8505 | finite |
| Eager | 1,024 | 211 | 5.695 GiB | 6.125 GiB | 0.976 s | 1,049 | 0.09710 | 1.1153 | finite |
| Eager | 2,048 | 211 | 8.082 GiB | 9.250 GiB | 2.138 s | 958 | 0.09910 | 1.3874 | finite |
| Eager | 4,096 | 211 | 12.904 GiB | 16.146 GiB | 5.466 s | 749 | 0.09215 | 1.1677 | finite |
| Eager | 6,144 | 211 | 18.083 GiB | 21.258 GiB | 10.005 s | 614 | 0.09911 | 1.0937 | finite |
| SDPA test patch | 6,144 | 211 | 17.788 GiB | 19.338 GiB | — | — | — | — | forward/backward completed |

The 6,144-token eager run left only 678 MiB free according to system telemetry (23,649 MiB used) and reached 68.28 °C in this isolated profile. An earlier exact 8,192-token smoke reached 23.170 GiB allocator peak and 24,303 MiB system use, leaving essentially no dependable headroom. It is not a safe training default. The SDPA test patch reduced reserved memory by about 1.92 GiB at 6,144 tokens, but is a temporary runtime monkey patch and has not been validated for training-quality parity at scale. The 512-token logit parity gate passed at relative RMS 0.00290 and absolute loss difference 0.00121; outputs were not identical.

## Interpretation and EXP-002 recommendation

The steep growth beyond 2,048 tokens is consistent with Spark's pinned custom eager attention materializing dense attention scores and a separate float32 softmax, plus activation storage for backward. This is an implementation-based explanation, not an ablation proving the exact share attributable to attention versus other activations. Gradient checkpointing is enabled, and the profile still grows from 8.08 GiB allocated at 2,048 to 18.08 GiB at 6,144. A temporary SDPA substitution lowers observed reservation but needs model correctness and training validation. The checked Unsloth package contains chunked/fused cross-entropy code, but Spark is not automatically registered for the optimized path; do not assume its use without inspecting actual module hooks and logits/loss behavior. Hugging Face documents SDPA as a memory-efficient attention backend when supported by a model: [Transformers attention interface](https://huggingface.co/docs/transformers/attention_interface). The custom Spark implementation requires an explicit compatibility path; this generic documentation does not establish Spark support.

Proposed, unlaunched EXP-002: use the 116-record private training split (86,906 input / 35,726 supervised tokens), context 2,048 (pilot maximum is 1,581), QLoRA NF4 double quant, BF16, gradient checkpointing, rank 16 / alpha 32, microbatch 1, accumulation 8, AdamW 8-bit, learning rate 1e-5, three fixed epochs and seed 42. This is a conservative proposal, not a selected optimum. The 2,048 backward-only 9.25 GiB reserved peak leaves substantial room for optimizer/workspace, but the estimated complete-run peak of 10–12 GiB is unverified. At measured 958 input tokens/s, 3 passes over 86,906 training input tokens imply a lower-bound compute time near 272 seconds; loading, optimizer updates and validation add time. Measure actual run throughput before extrapolating.

Evaluate the same 11-record dev set before and after each epoch for diagnostics; do not early-stop or tune to this small set. Preserve the 12-record holdout until one final comparison. Report loss, exact supervised-token count, memory, wall time, and paired per-record outcomes. Compare base vs adapter on the dev set, the separate tool-call smoke, and the full evaluation-only HumanEval+/MBPP+ baseline to catch capability regressions. The benchmark tasks remain sealed from training and hyperparameter selection. No full SFT was launched in this phase.
