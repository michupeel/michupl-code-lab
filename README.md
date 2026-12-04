# michupl-code-lab

Can a roughly 4B model improve on selected software-engineering benchmarks against a larger reference model while using less time and memory? This project studies execution-verified supervised fine-tuning, adaptive data selection and repository-level agent workflows on consumer hardware. We publish negative findings and report where the evidence is inconclusive.

The primary candidate is [XHToken/Spark-X2.6-4B](https://huggingface.co/XHToken/Spark-X2.6-4B). The reference is [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). See the [research protocol](docs/RESEARCH_PROTOCOL.md) for controls and success criteria and the [research log](RESEARCH_LOG.md) for observed results.

The v0.2.0 technical smoke completed on a single RTX 3090 using an isolated runner with Unsloth Desktop Torch/CUDA, PEFT and bitsandbytes components. It was not native Studio training. Phase 004 established a deployment baseline: Spark Q4_K_M scored 117/164 HumanEval+ and 243/378 MBPP+, while Qwen3.8-27B UD-Q4_K_XL scored 147/164 and 291/378. Phase 005 completed the first three-epoch Spark QLoRA SFT and selected E2 on the frozen 11-task dev split. E2 scored 120/164 HumanEval+ and 241/378 MBPP+ in a same-engine Q4 comparison; paired differences were uncertain and not significant. Its 12-record within-repository holdout score was 0/12 for both base and E2. The pilot split is function- and module-isolated within TheAlgorithms/Python, not repository-level isolated. No benchmark improvement or unseen-repository generalization is established. See the [Phase 005 experiment report](reports/exp-002-first-verified-sft.md), [Phase 004 baseline](reports/phase-004-baseline-evaluation.md), [dataset discovery](reports/phase-004-dataset-discovery.md), and [memory profile](reports/phase-004-memory-profile.md). No model or dataset artifacts have been published.

## Quick start

```sh
uv sync --locked
uv run --locked mcl --help
uv run --locked mcl doctor --output reports/local
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
```

The CPU workflow needs Python 3.12, uv and Git. For the full Spark tokenizer suite, follow the asset and dependency setup in [development](docs/DEVELOPMENT.md). The training stack is managed separately. See [Unsloth discovery](docs/UNSLOTH_DESKTOP.md).

The project code uses Apache-2.0. Model weights, benchmark tasks, datasets and dependencies retain their own license and attribution requirements.
