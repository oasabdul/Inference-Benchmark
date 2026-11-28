# Installation

## Requirements

- Python 3.11, 3.12, or 3.13.
- `uv` for the documented development environment (pip works too).
- Network access only to the endpoint you choose to benchmark.
- Optional: `nvidia-smi` on PATH for GPU telemetry.
- Optional: `psutil` for CPU and system-memory samples (`.[telemetry]`).
- No GPU, model download, Docker image, or external service is required for
  the demo, tests, or report generation.

## From a checkout with uv

```bash
cd private-ai-infra/inference-benchmark
uv venv
uv pip install -e '.[dev]'
uv run inference-benchmark version
```

`.[dev]` includes test, lint, type-check, and psutil dependencies. For a runtime
installation without development tools:

```bash
uv venv
uv pip install -e .
uv run inference-benchmark version
```

## From a built wheel

```bash
uv build
ls dist
uv pip install dist/inference_benchmark-0.1.0-py3-none-any.whl
inference-benchmark version
```

The wheel contains the HTML report templates. The repository also keeps the six
editable profile YAML files under `profiles/`; they are documentation and
examples. Built-in profiles are available without those files via
`inference-benchmark profiles`.

## With pip and a conventional virtual environment

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
```

## Optional extras

| Extra | Provides |
|---|---|
| `telemetry` | `psutil` for CPU/RAM sampling |
| `dev` | pytest, pytest-asyncio, respx, ruff, mypy, types-PyYAML, psutil |

GPU support is not a Python dependency. It shells out to `nvidia-smi`.

## Verify the installation

```bash
uv run ruff check .
uv run mypy src
uv run pytest -m "not integration and not gpu" -q
./examples/demo.sh
```

The demo writes `examples/demo-output/` with two mock runs and a comparison. It
requires only a local ephemeral TCP port.

## Upgrade

The package is pre-1.0. Check `CHANGELOG.md` for interface changes. Reinstall
with the desired version and re-run `inference-benchmark version`.

## Uninstall

```bash
uv pip uninstall inference-benchmark
```

Generated run directories are not removed automatically.