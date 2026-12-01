"""Command-line entry points for the research foundation."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import typer

from . import environment

app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False)
hardware = typer.Typer(no_args_is_help=True)
dataset = typer.Typer(no_args_is_help=True)
experiment = typer.Typer(no_args_is_help=True)
train = typer.Typer(no_args_is_help=True)
benchmark = typer.Typer(no_args_is_help=True)
unsloth = typer.Typer(no_args_is_help=True)
app.add_typer(hardware, name="hardware")
app.add_typer(dataset, name="dataset")
app.add_typer(experiment, name="experiment")
app.add_typer(train, name="train")
app.add_typer(benchmark, name="benchmark")
app.add_typer(unsloth, name="unsloth")

REGISTRY = Path("configs/datasets/registry.json")
RUNS = Path("runs")


def emit(action: Callable[[], Any], output: Path | None = None) -> None:
    try:
        text = json.dumps(action(), indent=2, ensure_ascii=False, allow_nan=False)
        if output is None:
            typer.echo(text)
        else:
            environment.write_text(output, text + "\n")
    except (OSError, ValueError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(1) from error


@app.command()
def doctor(output: Path = Path("reports/local"), check_hf_auth: bool = False) -> None:
    """Write sanitized hardware and software reports."""
    try:
        environment.write_reports(output, environment.collect(check_hf_auth))
    except (ValueError, OSError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(1) from error
    typer.echo(f"Reports written to {output}")


@hardware.command("inspect")
def inspect_hardware() -> None:
    """Read NVIDIA telemetry without running GPU kernels."""
    emit(environment.gpu_inventory)


@unsloth.command("discover")
def discover_studio(port: int) -> None:
    """Read health and advertised OpenAPI capabilities from local Studio."""
    from .studio import discover

    emit(lambda: discover(port))


@dataset.command("registry")
def show_registry(registry: Path = REGISTRY) -> None:
    from .datasets import load_registry

    emit(lambda: load_registry(registry))


@dataset.command("validate")
def validate_dataset(records: Path, registry: Path = REGISTRY) -> None:
    from .datasets import load_registry
    from .datasets import validate_dataset as validate

    emit(lambda: validate(records, load_registry(registry)))


@dataset.command("prepare")
def prepare_dataset(
    records: Path,
    registry: Path = REGISTRY,
    seed: int = 42,
    cutoff: str | None = None,
    reference: Path | None = None,
    output: Path | None = None,
) -> None:
    """Emit a manifest, or explicitly save the manifest and records together."""
    from .datasets import load_registry
    from .datasets import prepare_dataset as prepare

    def prepare_output() -> dict:
        result = prepare(
            records, load_registry(registry), seed=seed, cutoff=cutoff, reference=reference
        )
        return result["manifest"] if output is None else result

    emit(prepare_output, output)


@dataset.command("contamination-check")
def check_contamination(records: Path, reference: Path, registry: Path = REGISTRY) -> None:
    from .datasets import contamination_check, load_registry

    emit(lambda: contamination_check(records, reference, load_registry(registry)))


@train.command("validate")
def validate_training(config: Path) -> None:
    """Validate the project's training configuration without loading a model."""
    from .training import validate_config

    emit(lambda: validate_config(config))


@train.command("validate-mask")
def validate_training_mask(mask: Path) -> None:
    """Check token labels against expected supervised positions."""
    from .training import validate_mask

    emit(lambda: validate_mask(mask))


@experiment.command("create")
def create_experiment(config: Path, root: Path = RUNS) -> None:
    from .experiments import create_run

    emit(lambda: create_run(root, config))


@experiment.command("list")
def list_experiments(root: Path = RUNS) -> None:
    from .experiments import list_runs

    emit(lambda: list_runs(root))


@experiment.command("report")
def report_experiment(run_id: str, root: Path = RUNS) -> None:
    from .experiments import read_run

    emit(lambda: read_run(root, run_id))


@experiment.command("record")
def record_experiment(run_id: str, results: Path, root: Path = RUNS) -> None:
    from .experiments import update_run

    emit(lambda: update_run(root, run_id, results))


@benchmark.command("list")
def list_benchmark_registry(config: Path) -> None:
    from .evaluation import list_benchmarks

    emit(lambda: list_benchmarks(config))


@benchmark.command("summarize")
def summarize_evaluation(results: Path) -> None:
    from .evaluation import summarize_results

    emit(lambda: summarize_results(results))


@benchmark.command("compare")
def compare_evaluation(baseline: Path, candidate: Path) -> None:
    from .evaluation import compare_results

    emit(lambda: compare_results(baseline, candidate))


def main() -> None:
    app()


if __name__ == "__main__":
    main()
