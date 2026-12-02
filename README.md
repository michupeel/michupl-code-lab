# michupl-code-lab

Can a roughly 4B model improve on selected software-engineering benchmarks against a larger reference model while using less time and memory? This project studies execution-verified supervised fine-tuning, adaptive data selection and repository-level agent workflows on consumer hardware. We publish negative findings and report where the evidence is inconclusive.

The primary candidate is [XHToken/Spark-X2.6-4B](https://huggingface.co/XHToken/Spark-X2.6-4B). The reference is [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). See the [research protocol](docs/RESEARCH_PROTOCOL.md) for controls and success criteria and the [research log](RESEARCH_LOG.md) for observed results.

The v0.2.0 technical smoke completed on a single RTX 3090 using an isolated runner with Unsloth Desktop Torch/CUDA, PEFT and bitsandbytes components. It was not native Studio training. In Phase 004, the deployment-first Spark baseline scored 117/164 HumanEval+ and 243/378 MBPP+ (Q4_K_M); Qwen3.8-27B Q4 scored 147/164 and 291/378. Spark generated 2.49x faster across these suites, but scored 12.69–18.29 percentage points lower. These full benchmark runs establish a baseline, not a training gain. See the [baseline report](reports/phase-004-baseline-evaluation.md), [dataset discovery and private pilot report](reports/phase-004-dataset-discovery.md), and [memory profile](reports/phase-004-memory-profile.md). No SFT was run in Phase 004.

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
