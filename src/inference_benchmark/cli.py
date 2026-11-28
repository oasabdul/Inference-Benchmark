"""Command-line interface for inference-benchmark."""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from inference_benchmark import PROGRAM_NAME, __version__
from inference_benchmark.config import (
    BenchmarkProfile,
    LoadedProfile,
    apply_model_metadata,
    load_profile,
    resolve_profile,
)
from inference_benchmark.demo import run_demo
from inference_benchmark.errors import (
    BenchmarkError,
    ConfigError,
    EndpointUnavailableError,
    ReportError,
)
from inference_benchmark.log import configure_logging
from inference_benchmark.profiles import builtin_profiles, export_profiles
from inference_benchmark.quality import (
    QualityGate,
    QualityGateResult,
    evaluate_quality_gate,
)
from inference_benchmark.reports.artifacts import (
    load_run_result,
    write_csv_reports,
    write_html_report,
    write_json_report,
)
from inference_benchmark.reports.compare import compare_runs, write_comparison
from inference_benchmark.runner import RunOptions, run_benchmark
from inference_benchmark.util import parse_truthy

EXIT_OK = 0
EXIT_BENCHMARK_FAILED = 1
EXIT_REGRESSION = 2
EXIT_CONFIG = 3
EXIT_ENDPOINT = 4

app = typer.Typer(
    name=PROGRAM_NAME,
    help="Reproducible benchmarking for OpenAI-compatible inference endpoints.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()
error_console = Console(stderr=True)


def _fail(message: str, code: int, *, as_json: bool = False) -> None:
    if as_json:
        typer.echo(json.dumps({"error": {"type": "benchmark_error", "message": message}}))
    else:
        error_console.print(f"[red]Error:[/red] {message}")
    raise typer.Exit(code)


def _recorded_command() -> list[str]:
    """Record the real console invocation, but not an unrelated test runner argv."""

    if sys.argv and "inference-benchmark" in Path(sys.argv[0]).name:
        return list(sys.argv)
    return [PROGRAM_NAME, "run"]


def _choose_profile_source(config: str | None, profile: str | None) -> str:
    if config and profile:
        raise ConfigError("use either --config or --profile, not both")
    if config:
        return config
    if profile:
        return profile
    env_config = os.environ.get("PAI_CONFIG_FILE")
    if env_config:
        return env_config
    raise ConfigError("no profile selected; use --config FILE, --profile NAME, or PAI_CONFIG_FILE")


def _load_selected(config: str | None, profile: str | None) -> LoadedProfile:
    return load_profile(_choose_profile_source(config, profile))


def _apply_seed(profile: BenchmarkProfile, seed: int) -> BenchmarkProfile:
    data = profile.model_dump(mode="python")
    data["spec"]["seed"] = seed
    return BenchmarkProfile.model_validate(data)


def _profile_summary(loaded: LoadedProfile) -> dict[str, Any]:
    return {
        "valid": True,
        "source": loaded.source,
        "profile": loaded.profile.model_dump(mode="json"),
    }


def _format_value(value: float | None, unit: str = "") -> str:
    if value is None:
        return "unavailable"
    suffix = f" {unit}" if unit else ""
    return f"{value:,.2f}{suffix}"


def _print_run_summary(result: Any) -> None:
    summary = result.summary
    counts = summary["counts"]
    output = summary["throughput"]["output"]
    latency = summary["latency"]
    console.print(f"\n[bold]Run completed:[/bold] {result.run_id} ({result.status})")
    table = Table(show_header=True, header_style="bold")
    table.add_column("Measurement")
    table.add_column("Value", justify="right")
    table.add_row("Measured / warmup", f"{counts['total']} / {counts['warmup_excluded']}")
    table.add_row(
        "Success / failure / cancelled",
        f"{counts['success']} / {counts['failure']} / {counts['cancelled']}",
    )
    table.add_row("Aggregate output tokens/s", _format_value(output["aggregate_per_second"]))
    table.add_row(
        "Successful requests/s",
        _format_value(summary["throughput"]["successful_requests_per_second"]),
    )
    table.add_row("TTFT p95", _format_value(latency["ttft_ms"]["p95"], "ms"))
    table.add_row("ITL p95", _format_value(latency["itl_ms"]["p95"], "ms"))
    table.add_row("End-to-end p95", _format_value(latency["e2e_ms"]["p95"], "ms"))
    console.print(table)
    console.print(f"Run directory: [bold]{result.run_dir}[/bold]")
    if result.warnings:
        console.print("\n[yellow]Warnings:[/yellow]")
        for warning in result.warnings:
            console.print(f"  • {warning}")
    console.print(
        "\nToken counts come only from the endpoint usage object. "
        "Percentiles are descriptive; check sample status in the report."
    )


def _print_quality_gate(outcome: QualityGateResult) -> None:
    verdict = "passed" if outcome.passed else "breached"
    color = "green" if outcome.passed else "red"
    console.print(f"\n[bold]Quality gate:[/bold] [{color}]{verdict}[/{color}]")
    for check in outcome.checks:
        check_color = "green" if check.status == "passed" else "red"
        console.print(f"  • [{check_color}]{check.message}[/{check_color}]")


def _print_comparison(document: dict[str, Any]) -> None:
    console.print(
        f"\n[bold]Comparison verdict:[/bold] {document['verdict']} "
        f"(threshold {document['threshold'] * 100:.1f}%)"
    )
    table = Table(show_header=True, header_style="bold")
    table.add_column("Metric")
    table.add_column("Run 1", justify="right")
    table.add_column("Run 2", justify="right")
    table.add_column("Delta", justify="right")
    table.add_column("Status")
    for metric in document["metrics"]:
        if metric["unit"] == "fraction":
            first = f"{metric['run1'] * 100:.2f}%" if metric["run1"] is not None else "unavailable"
            second = f"{metric['run2'] * 100:.2f}%" if metric["run2"] is not None else "unavailable"
        else:
            first = _format_value(metric["run1"])
            second = _format_value(metric["run2"])
        delta = f"{metric['delta_percent']:+.2f}%" if metric["delta_percent"] is not None else "-"
        table.add_row(metric["label"], first, second, delta, metric["status"])
    console.print(table)
    if document["regressions"]:
        console.print(f"[red]Regressions:[/red] {', '.join(document['regressions'])}")
    if not document["comparable"]:
        console.print(
            "[yellow]Runs are not directly comparable; see compatibility checks in the "
            "report.[/yellow]"
        )
    console.print(
        "Regression flags are threshold-based observations, not statistical significance tests."
    )


@app.command("profiles")
def profiles_command(
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
    export: Annotated[
        Path | None,
        typer.Option("--export", help="Write the six profiles as YAML files into this directory."),
    ] = None,
) -> None:
    """List the predefined workload profiles."""

    try:
        definitions = builtin_profiles()
        if export is not None:
            export_profiles(export)
            if not as_json:
                console.print(f"Wrote {len(definitions)} profiles to {export}")
        payload: list[dict[str, Any]] = [
            {
                "name": name,
                "description": profile.spec.description,
                "assumptions": profile.spec.assumptions,
                "spec": profile.spec.model_dump(mode="json"),
            }
            for name, profile in definitions.items()
        ]
        if as_json:
            typer.echo(json.dumps(payload, indent=2))
            return
        table = Table(title="Predefined profiles", show_header=True, header_style="bold")
        table.add_column("Name", no_wrap=True)
        table.add_column("Arrival")
        table.add_column("Requests", justify="right")
        table.add_column("Concurrency", justify="right")
        table.add_column("Stream")
        for item in payload:
            spec = item["spec"]
            table.add_row(
                item["name"],
                spec["arrival"]["mode"],
                str(spec["num_requests"]),
                str(spec["concurrency"]),
                "yes" if spec["stream"] else "no",
            )
        console.print(table)
        console.print("Descriptions:")
        for item in payload:
            console.print(f"  [bold]{item['name']}[/bold]: {item['description']}")
        console.print("Validate one with: inference-benchmark validate --config <name-or-file>")
    except ConfigError as exc:
        _fail(str(exc), EXIT_CONFIG, as_json=as_json)
    except OSError as exc:
        _fail(f"could not export profiles: {exc}", EXIT_CONFIG, as_json=as_json)


@app.command("validate")
def validate_command(
    config: Annotated[
        str,
        typer.Option("--config", help="Profile file path or built-in profile name."),
    ],
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Validate a YAML benchmark profile without contacting an endpoint."""

    try:
        loaded = load_profile(config)
    except ConfigError as exc:
        _fail(str(exc), EXIT_CONFIG, as_json=as_json)
        return
    payload = _profile_summary(loaded)
    if as_json:
        typer.echo(json.dumps(payload, indent=2))
        return
    profile = loaded.profile
    console.print(f"[green]Valid[/green] {profile.metadata.name} ({loaded.source})")
    console.print(f"  {profile.spec.description}")
    console.print(
        f"  arrival={profile.spec.arrival.mode} concurrency={profile.spec.concurrency} "
        f"requests={profile.spec.num_requests} warmup={profile.spec.warmup_requests} "
        f"stream={profile.spec.stream}"
    )
    for assumption in profile.spec.assumptions:
        console.print(f"  - {assumption}")


@app.command("run")
def run_command(
    config: Annotated[
        str | None,
        typer.Option("--config", help="Profile YAML file path."),
    ] = None,
    profile: Annotated[
        str | None,
        typer.Option("--profile", help="Built-in profile name."),
    ] = None,
    endpoint: Annotated[
        str | None,
        typer.Option("--endpoint", help="OpenAI-compatible base URL or chat-completions URL."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Model identifier sent in each request."),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Parent directory for the run directory."),
    ] = None,
    gpu_metrics: Annotated[
        bool,
        typer.Option("--gpu-metrics", help="Sample nvidia-smi telemetry during the run."),
    ] = False,
    gpu_interval: Annotated[
        float,
        typer.Option("--gpu-interval", help="GPU sampling interval in seconds."),
    ] = 1.0,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit a machine-readable run summary.")
    ] = False,
    seed: Annotated[
        int | None,
        typer.Option("--seed", help="Override the profile seed."),
    ] = None,
    fail_on_success_rate: Annotated[
        float | None,
        typer.Option(
            "--fail-on-success-rate",
            help=(
                "Exit 2 when the measured success rate is below this value "
                "(0.0-1.0; warm-up excluded)."
            ),
        ),
    ] = None,
    fail_on_error_rate: Annotated[
        float | None,
        typer.Option(
            "--fail-on-error-rate",
            help=(
                "Exit 2 when the measured error rate exceeds this value "
                "(0.0-1.0; warm-up excluded, cancellations separate)."
            ),
        ),
    ] = None,
    model_revision: Annotated[
        str | None, typer.Option("--model-revision", help="User-supplied model revision.")
    ] = None,
    quantization: Annotated[
        str | None, typer.Option("--quantization", help="User-supplied quantization label.")
    ] = None,
    context_length: Annotated[
        int | None, typer.Option("--context-length", help="User-supplied context length.")
    ] = None,
    engine_name: Annotated[
        str | None, typer.Option("--engine-name", help="User-supplied inference engine name.")
    ] = None,
    engine_version: Annotated[
        str | None, typer.Option("--engine-version", help="User-supplied engine version.")
    ] = None,
    prometheus_url: Annotated[
        str | None,
        typer.Option("--prometheus-url", help="Prometheus base URL for optional snapshots."),
    ] = None,
    api_key_env: Annotated[
        str,
        typer.Option("--api-key-env", help="Environment variable holding the bearer token."),
    ] = "OPENAI_API_KEY",
) -> None:
    """Run a benchmark against an OpenAI-compatible endpoint."""

    try:
        gate = QualityGate(
            min_success_rate=fail_on_success_rate,
            max_error_rate=fail_on_error_rate,
        )
        loaded = _load_selected(config, profile)
        resolved = resolve_profile(loaded.profile, endpoint=endpoint, model=model)
        if seed is not None:
            resolved = _apply_seed(resolved, seed)
        metadata_revision = model_revision or os.environ.get("BENCHMARK_MODEL_REVISION")
        metadata_quantization = quantization or os.environ.get("BENCHMARK_QUANTIZATION")
        metadata_context_raw = (
            str(context_length)
            if context_length is not None
            else os.environ.get("BENCHMARK_CONTEXT_LENGTH")
        )
        metadata_context: int | None = None
        if metadata_context_raw:
            try:
                metadata_context = int(metadata_context_raw)
            except ValueError as exc:
                raise ConfigError("context length must be an integer") from exc
        resolved = apply_model_metadata(
            resolved,
            revision=metadata_revision,
            quantization=metadata_quantization,
            context_length=metadata_context,
        )
        output_dir = output or Path(os.environ.get("BENCHMARK_OUTPUT_DIR", "runs"))
        gpu_requested = gpu_metrics or parse_truthy(os.environ.get("BENCHMARK_GPU_METRICS"))
        interval = gpu_interval
        env_interval = os.environ.get("BENCHMARK_GPU_INTERVAL")
        if env_interval:
            try:
                interval = float(env_interval)
            except ValueError as exc:
                raise ConfigError("BENCHMARK_GPU_INTERVAL must be a number") from exc
        api_key = os.environ.get(api_key_env) if api_key_env else None
        effective_prometheus = prometheus_url or os.environ.get("PROMETHEUS_URL")
        options = RunOptions(
            output_dir=output_dir,
            config_source=loaded.source,
            gpu_metrics=gpu_requested,
            gpu_interval_seconds=interval,
            prometheus_url=effective_prometheus,
            api_key=api_key,
            engine_name=engine_name or os.environ.get("BENCHMARK_ENGINE_NAME"),
            engine_version=engine_version or os.environ.get("BENCHMARK_ENGINE_VERSION"),
            command=_recorded_command(),
        )
        result = run_benchmark(resolved, options)
    except ConfigError as exc:
        _fail(str(exc), EXIT_CONFIG, as_json=as_json)
        return
    except EndpointUnavailableError as exc:
        _fail(str(exc), EXIT_ENDPOINT, as_json=as_json)
        return
    except BenchmarkError as exc:
        _fail(str(exc), EXIT_BENCHMARK_FAILED, as_json=as_json)
        return
    except OSError as exc:
        _fail(f"could not write run artifacts: {exc}", EXIT_BENCHMARK_FAILED, as_json=as_json)
        return
    except KeyboardInterrupt:
        error_console.print("\n[yellow]Interrupted; no partial report was written.[/yellow]")
        raise typer.Exit(130) from None

    gate_result = evaluate_quality_gate(result.summary, gate) if gate.enabled else None
    payload = result.summary_payload()
    if gate_result is not None:
        payload["quality_gate"] = gate_result.to_dict()
    if as_json:
        typer.echo(json.dumps(payload, indent=2))
    else:
        _print_run_summary(result)
        if gate_result is not None:
            _print_quality_gate(gate_result)
    if result.status != "success":
        if not as_json:
            error_console.print("[red]Benchmark failed: no successful measured requests.[/red]")
        raise typer.Exit(EXIT_BENCHMARK_FAILED)
    if gate_result is not None and not gate_result.passed:
        raise typer.Exit(EXIT_REGRESSION)


@app.command("report")
def report_command(
    run_dir: Annotated[
        Path,
        typer.Argument(help="Run directory or run.json path."),
    ],
    format_name: Annotated[
        str | None,
        typer.Option("--format", help="Report format: html, json, or csv. Omit to regenerate all."),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Output file or directory."),
    ] = None,
) -> None:
    """Regenerate or print reports from an existing run directory."""

    try:
        run = load_run_result(run_dir)
    except ReportError as exc:
        _fail(str(exc), EXIT_CONFIG)
        return
    run_directory = run.run_dir
    if run_directory is None:
        _fail("run directory is missing", EXIT_CONFIG)
        return
    try:
        if format_name is None:
            html_path = write_html_report(run, run_directory / "report.html")
            csv_paths = write_csv_reports(run, run_directory)
            console.print(f"Regenerated HTML: {html_path}")
            for path in csv_paths:
                console.print(f"Regenerated CSV: {path}")
            return
        normalized = format_name.lower()
        if normalized == "html":
            destination = (
                _report_file(output, run, "report.html")
                if output
                else run_directory / "report.html"
            )
            if destination is None:
                raise ReportError("could not determine HTML output path")
            path = write_html_report(run, destination)
            console.print(f"HTML report: {path}")
        elif normalized == "json":
            destination = _report_file(output, run, "report.json") if output else None
            document = write_json_report(run, destination)
            if destination is None:
                typer.echo(json.dumps(document, indent=2))
            else:
                console.print(f"JSON report: {destination}")
        elif normalized == "csv":
            destination = output if output else run_directory
            paths = write_csv_reports(run, destination)
            for path in paths:
                console.print(f"CSV report: {path}")
        else:
            raise ConfigError("--format must be one of html, json, csv")
    except (ReportError, ConfigError, OSError) as exc:
        _fail(str(exc), EXIT_CONFIG)


def _report_file(output: Path | None, run: Any, default_name: str) -> Path | None:
    if output is None:
        return None
    if output.exists() and output.is_dir():
        return output / default_name
    if output.suffix:
        return output
    if run.run_dir is not None and output == run.run_dir:
        return output / default_name
    return output / default_name


@app.command("compare")
def compare_command(
    run1: Annotated[Path, typer.Argument(help="Baseline run directory or run.json.")],
    run2: Annotated[Path, typer.Argument(help="Candidate run directory or run.json.")],
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Directory for comparison.json and comparison.html."),
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit the comparison document as JSON.")
    ] = False,
    regression_threshold: Annotated[
        float,
        typer.Option("--regression-threshold", help="Relative threshold, e.g. 0.10 for 10%."),
    ] = 0.10,
    fail_on_regression: Annotated[
        bool,
        typer.Option("--fail-on-regression", help="Exit with code 2 if a regression is detected."),
    ] = False,
) -> None:
    """Compare two runs and optionally flag regressions."""

    try:
        document = compare_runs(run1, run2, threshold=regression_threshold)
        if output is not None:
            paths = write_comparison(document, output)
            if not as_json:
                for path in paths:
                    console.print(f"Wrote {path}")
    except (ConfigError, ReportError, OSError) as exc:
        _fail(str(exc), EXIT_CONFIG, as_json=as_json)
        return

    if as_json:
        typer.echo(json.dumps(document, indent=2))
    else:
        _print_comparison(document)
        if output is not None:
            console.print(f"Comparison directory: [bold]{output}[/bold]")
    if document["regressions"] and fail_on_regression:
        raise typer.Exit(EXIT_REGRESSION)


@app.command("demo")
def demo_command(
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Directory for demo runs and comparison."),
    ] = None,
) -> None:
    """Run the offline mock demo and compare a fast and slow run."""

    destination = output or Path(os.environ.get("BENCHMARK_DEMO_OUTPUT", "demo-output"))
    try:
        result = run_demo(destination)
    except (BenchmarkError, OSError) as exc:
        _fail(str(exc), EXIT_BENCHMARK_FAILED)
        return
    except KeyboardInterrupt:
        error_console.print("\n[yellow]Demo interrupted.[/yellow]")
        raise typer.Exit(130) from None
    console.print(f"[green]Demo complete.[/green] Output: {result.output_dir}")
    console.print("  Fast run:")
    console.print(f"    {result.fast_run.run_dir}")
    console.print("  Slow run:")
    console.print(f"    {result.slow_run.run_dir}")
    _print_comparison(result.comparison)
    console.print(f"  Comparison JSON: {result.comparison_json}")
    console.print(f"  Comparison HTML: {result.comparison_html}")
    console.print(
        "\n[yellow]Disclaimer:[/yellow] the demo measures the bundled synthetic mock server, "
        "not a real model or GPU. Values are measured but are not model benchmark results."
    )


@app.command("version")
def version_command() -> None:
    """Print the package version."""

    typer.echo(f"{PROGRAM_NAME} {__version__}")


def _typer_click_errors() -> tuple[type[Any], type[Any]]:
    """Locate usage/click error classes across Typer packaging versions."""

    try:
        module = importlib.import_module("typer._click.exceptions")
    except ImportError:
        module = importlib.import_module("click.exceptions")
    return module.UsageError, module.ClickException


def main() -> None:
    """Console entry point.

    Typer normally returns 2 for usage errors. Exit code 2 is reserved for a
    detected regression in this CLI, so usage errors are mapped to the
    configuration-error code (3). Operational exits keep their own codes.
    """

    configure_logging()
    usage_error, click_error = _typer_click_errors()
    try:
        result = app(standalone_mode=False)
        if isinstance(result, int) and result != 0:
            raise SystemExit(result)
    except typer.Exit as exc:
        raise SystemExit(exc.exit_code) from None
    except usage_error as exc:
        exc.show()
        raise SystemExit(EXIT_CONFIG) from None
    except typer.Abort:
        error_console.print("[yellow]Aborted.[/yellow]")
        raise SystemExit(130) from None
    except click_error as exc:
        exc.show()
        raise SystemExit(EXIT_CONFIG) from None


if __name__ == "__main__":
    main()
