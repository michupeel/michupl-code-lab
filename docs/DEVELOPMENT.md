# Development

Use the locked CPU environment from the repository root.

```sh
uv sync --locked
uv run --locked pytest -m "not gpu and not hardware"
uv run --locked ruff check .
uv run --locked ruff format --check .
```

When the default uv cache is read-only, set `UV_CACHE_DIR` to a writable directory such as `.uv-cache`. The CPU environment contains only project and developer dependencies. Run the reporter using the interpreter whose package metadata you want to inspect. An auth probe is optional and reports status only.

The full CPU suite includes the pinned Spark tokenizer checks. Stage `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja` under `artifacts/spark-tokenizer` using the revision in the [compatibility report](../reports/spark-training-compatibility.md). The tests verify their hashes. Run the same suite as CI with:

```sh
uv run --locked --with transformers==5.5.4 --with jinja2==3.1.6 pytest -m "not gpu and not hardware"
```

```sh
uv run --locked mcl doctor --output reports/local
uv run --locked mcl hardware inspect
uv run --locked mcl dataset validate datasets/fixtures/trajectories.jsonl
uv run --locked mcl dataset prepare datasets/fixtures/trajectories.jsonl
uv run --locked mcl train validate configs/training/exp-001.json
uv run --locked mcl train validate-mask configs/training/synthetic-mask.json
uv run --locked mcl experiment create configs/experiments/exp-001.json
uv run --locked mcl benchmark list configs/benchmarks/catalog.json
uv run --locked mcl benchmark compare configs/benchmarks/synthetic-baseline.json configs/benchmarks/synthetic-candidate.json
```

`doctor` and `hardware inspect` are host diagnostics. The other commands above use local configuration and synthetic inputs. Keep processed data and run files under the ignored local output directories.

For an already running Studio instance, pass the advertised local port to `uv run --locked mcl unsloth discover PORT`. The command makes anonymous loopback requests for health and OpenAPI and reports the capability names without the raw responses.
