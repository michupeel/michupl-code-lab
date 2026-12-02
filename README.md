# michupl-code-lab

Can a roughly 4B model improve on selected software-engineering benchmarks against a larger reference model while using less time and memory? This project studies execution-verified supervised fine-tuning, adaptive data selection and repository-level agent workflows on consumer hardware. We publish negative findings and report where the evidence is inconclusive.

The primary candidate is [XHToken/Spark-X2.6-4B](https://huggingface.co/XHToken/Spark-X2.6-4B). The reference is [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). See the [research protocol](docs/RESEARCH_PROTOCOL.md) for controls and success criteria and the [research log](RESEARCH_LOG.md) for observed results.

The Phase 003 technical smoke completed on a single RTX 3090: four QLoRA optimizer steps over synthetic examples, including two exact 8,192-token sequences, with a saved and reloaded adapter. It confirms the local training path; it does not establish a model-quality gain or benchmark result. The current release candidate and measured limitations are in the [Phase 003 report](reports/phase-003-spark-gpu-training.md). Full SFT and benchmark scoring remain ahead.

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
