# michupl-code-lab

Can a roughly 4B model improve on selected software-engineering benchmarks against a larger reference model while using less time and memory? This project studies execution-verified supervised fine-tuning, adaptive data selection and repository-level agent workflows on consumer hardware. We publish negative findings and report where the evidence is inconclusive.

The primary candidate is [XHToken/Spark-X2.6-4B](https://huggingface.co/XHToken/Spark-X2.6-4B). The reference is [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). See the [research protocol](docs/RESEARCH_PROTOCOL.md) for controls and success criteria and the [research log](RESEARCH_LOG.md) for observed results.

Version 0.1.1 records CPU verification of Spark's assistant-only labels with Transformers and the installed Studio data components. Phase 003 starts with inspection of the actual trainer batch before the first GPU optimizer step. See the [Spark compatibility report](reports/spark-training-compatibility.md) and the [training protocol](docs/TRAINING_PROTOCOL.md).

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
