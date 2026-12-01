# michupl-code-lab

Can a roughly 4B model improve on selected software-engineering benchmarks against a larger reference model while using less time and memory? This project studies execution-verified supervised fine-tuning, adaptive data selection and repository-level agent workflows on consumer hardware. We publish negative findings and report where the evidence is inconclusive.

The primary candidate is [XHToken/Spark-X2.6-4B](https://huggingface.co/XHToken/Spark-X2.6-4B). The reference is [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). See the [research protocol](docs/RESEARCH_PROTOCOL.md) for controls and success criteria and the [research log](RESEARCH_LOG.md) for observed results.

## Quick start

```sh
uv sync --locked
uv run --locked mcl --help
uv run --locked mcl doctor --output reports/local
uv run --locked pytest
uv run --locked ruff check .
uv run --locked ruff format --check .
```

The CPU workflow needs Python 3.12, uv and Git. The training stack is managed separately. See [development](docs/DEVELOPMENT.md) and [Unsloth discovery](docs/UNSLOTH_DESKTOP.md).

The project code uses Apache-2.0. Model weights, benchmark tasks, datasets and dependencies retain their own license and attribution requirements.
