# inference-benchmark

Reproducible benchmarking for OpenAI-compatible inference endpoints. Measure
TTFT, inter-token latency, end-to-end latency, success rates, aggregate and
per-request throughput, and optional GPU/host telemetry. Produce self-contained
JSON, CSV, and HTML reports; compare runs; detect threshold-based regressions.

`inference-benchmark` is part of the private AI infrastructure collection. It is
a client-side measurement framework, not an inference server. It works against
vLLM, SGLang, Triton, a gateway, or any endpoint that implements
`POST /v1/chat/completions` with OpenAI-compatible streaming.

## Overview

The tool is designed around three rules:

1. **Measured means measured.** Token counts come from the endpoint's `usage`
   object. If usage is missing, throughput and token counts are marked
   `unavailable`, never filled with an estimate.
2. **Aggregate and per-request throughput are different.** Aggregate output
   tokens/s uses total reported tokens divided by the measured wall-clock
   window. Per-request tokens/s is a distribution over individual requests.
3. **Reproducibility is recorded.** The exact profile, seed, package versions,
   git commit, config hash, manifest, and command are written with each run.

The offline demo and test suite use an in-process mock OpenAI-compatible server.
No GPU, model download, Docker image, or external service is required.

## Features

- Async closed-loop and open-loop load generation with configurable concurrency,
  arrival rate, warm-up, request timeout, and seed.
- Streaming and non-streaming chat completions.
- TTFT from the first non-empty SSE content chunk, ITL from content-chunk
  intervals, and end-to-end latency from a monotonic clock.
- Success/failure/cancellation counts, HTTP status counts, and error types.
- Usage extraction from `prompt_tokens`, `completion_tokens`, and `total_tokens`
  without fabricating missing values.
- Six predefined profiles with documented assumptions, plus custom YAML
  profiles.
- Hardware and software manifest: GPU model/count/memory/UUID/driver/CUDA,
  interconnect and power limits where `nvidia-smi` exposes them; CPU, memory,
  kernel, OS, Python, dependency versions, git commit, config hash, seed.
- Optional nvidia-smi sampling for utilization, memory, power, temperature, and
  SM/memory clocks. Optional psutil host sampling. Optional Prometheus
  snapshots.
- Self-contained HTML with inline SVG charts; JSON with per-request records in a
  separate JSONL file; per-request and summary CSV.
- Run compatibility checks and configurable regression detection.
- Optional success-rate and error-rate quality gates with a typed exit code.
- Typed exit codes for automation.
- Deterministic offline mock server and a laptop-friendly demo.
- Tests without GPU or external services; GPU and external tests are marked and
  skipped by default.

## Architecture

```text
CLI / profiles
      │
      ▼
Profile validation (Pydantic + YAML, env interpolation)
      │
      ▼
Runner ── endpoint probe ── /metrics engine detection
      │
      ├────────── telemetry sampler (nvidia-smi, psutil)
      │
      ▼
Async load generator (closed or open loop)
      │
      ├── SSE parser ── TTFT / chunk intervals / usage
      └── non-stream JSON parser ── latency / usage
      │
      ▼
Summary (aggregate + per-request, sample-size warnings)
      │
      ▼
Run directory: run.json, requests.jsonl, requests.csv,
summary.csv, report.html
      │
      ▼
compare: compatibility checks, deltas, regression flags
```

Key modules:

| Module | Responsibility |
|---|---|
| `config.py` | Schema, YAML loading, environment interpolation, precedence |
| `profiles.py` | Six built-in profiles and YAML export |
| `loadgen.py` | Closed/open-loop async generation and per-request records |
| `sse.py` | Incremental SSE parser and OpenAI payload extraction |
| `usage.py` | Strict usage extraction with no estimates |
| `summary.py` | Aggregate/per-request statistics and missing-data handling |
| `stats.py` | Percentiles and sample-status rules |
| `telemetry.py` | nvidia-smi, psutil, engine metrics, GPU sampling |
| `manifest.py` | Reproducibility manifest and hashes |
| `prometheus.py` | Optional Prometheus instant snapshots |
| `reports/` | JSON, CSV, HTML, comparison, and inline SVG charts |
| `runner.py` | Orchestration and artifact writing |
| `mock_server.py` | Deterministic offline OpenAI-compatible test double |
| `demo.py` | Two mock runs and a comparison, no GPU needed |

The endpoint must provide `POST /v1/chat/completions`. Streaming profiles request
`stream_options.include_usage=true` by default; set `include_usage: false` in the
profile for servers that reject it. TTFT/ITL are unavailable for non-streaming
profiles by construction.

## Quick start

```bash
cd inference-benchmark
uv venv
uv pip install -e '.[dev]'

# Offline demo: no GPU, model, Docker, or network service.
./examples/demo.sh

# Inspect the generated reports.
find examples/demo-output -type f | sort
```

The demo starts the bundled mock server twice (fast, then deliberately slower),
runs a 20-request profile against each, writes JSON/CSV/HTML reports, and
compares the runs. The comparison should flag latency and throughput
regressions because the mock delays are intentionally different. These are
measurements of a synthetic mock server, not model benchmark results.

To benchmark a real OpenAI-compatible endpoint:

```bash
export OPENAI_API_KEY='...'          # optional; never logged
uv run inference-benchmark profiles
uv run inference-benchmark validate --config concurrent-chat
uv run inference-benchmark run \
  --profile concurrent-chat \
  --endpoint http://127.0.0.1:8000 \
  --model Qwen/Qwen2.5-7B-Instruct \
  --output runs \
  --gpu-metrics
```

The run directory is printed and contains `run.json`, `report.html`,
`requests.jsonl`, `requests.csv`, and `summary.csv`.

## Installation

Requirements: Python 3.11, 3.12, or 3.13; `uv` recommended.

```bash
uv venv
uv pip install -e .
```

For development, tests, psutil, and type checking:

```bash
uv pip install -e '.[dev]'
```

Optional telemetry extra (psutil only; GPU support uses the `nvidia-smi`
command and needs no Python GPU package):

```bash
uv pip install -e '.[telemetry]'
```

Install from a wheel:

```bash
uv build
uv pip install dist/inference_benchmark-0.1.0-py3-none-any.whl
inference-benchmark version
```

See [docs/installation.md](docs/installation.md) for details.

## Configuration

Profiles are YAML documents with `apiVersion: pai/v1`, `kind:
BenchmarkProfile`, and a `spec`. Unknown keys are rejected. `${VAR}` and
`${VAR:-default}` environment interpolation is supported.

```yaml
apiVersion: pai/v1
kind: BenchmarkProfile
metadata:
  name: my-chat
spec:
  description: Site-specific interactive chat workload
  assumptions:
    - Requests are independent.
    - Output length is capped by max_tokens.
  concurrency: 8
  num_requests: 100
  warmup_requests: 5
  arrival:
    mode: closed
    rate_per_second: null
  input:
    mode: tokens
    tokens: 512
    text: null
  output:
    max_tokens: 256
  stream: true
  request_timeout_seconds: 120
  model: null
  endpoint: null
  seed: 0
  temperature: 0.0
  include_usage: true
```

Precedence for endpoint and model: CLI flag > environment variable > profile >
none. `OPENAI_BASE_URL` and `PAI_MODEL_ID` are the shared environment names.
Validation never contacts an endpoint:

```bash
uv run inference-benchmark validate --config my-chat.yaml
```

Built-in profiles:

| Profile | Shape | Key assumptions |
|---|---|---|
| `single-user-chat` | 1 concurrent, 20 requests, 256→128 tokens, streaming | Single-stream latency, not capacity; prompt tokens approximated unless server usage is present |
| `concurrent-chat` | 16 concurrent, 200 requests, 512→256 tokens, streaming | Independent clients; exercises batching; ITL is chunk-based |
| `coding-assistant` | 4 concurrent, 40 requests, 1024→512 tokens, streaming | Long completions; no tools or multi-turn editing |
| `long-context` | 2 concurrent, 20 requests, 8192→128 tokens, streaming | Prefill/KV pressure; context window is not discovered |
| `batch-throughput` | 32 concurrent, 256 requests, 256→128 tokens, non-streaming | No TTFT/ITL by construction; throughput over interactivity |
| `mixed` | open loop at 2 req/s, 8 concurrent, 60 requests, pool of 3 texts, streaming | Fixed inter-arrival approximation; client scheduling delay is not endpoint queue time |

The profiles and their assumptions are also available with
`inference-benchmark profiles --json`. `--export DIR` writes editable YAML
copies. Token-mode prompts use deterministic filler text at roughly four
characters per token; this is an approximation for constructing input and is
never reported as a measured token count.

Configuration reference: [docs/configuration.md](docs/configuration.md).

## Usage

```text
inference-benchmark profiles [--json] [--export DIR]
inference-benchmark run --config PROFILE --endpoint URL --model MODEL [--output DIR] [--gpu-metrics] [--json]
inference-benchmark run --profile NAME --endpoint URL --model MODEL [--output DIR]
inference-benchmark run ... [--fail-on-success-rate 0.0-1.0] [--fail-on-error-rate 0.0-1.0]
inference-benchmark validate --config PROFILE [--json]
inference-benchmark report RUN_DIR [--format html|json|csv] [--output PATH]
inference-benchmark compare RUN1 RUN2 [--output DIR] [--json] [--regression-threshold 0.10] [--fail-on-regression]
inference-benchmark demo [--output DIR]
inference-benchmark version
```

Exit codes:

| Code | Meaning |
|---|---|
| `0` | Success, or comparison without a regression |
| `1` | Benchmark failed (no successful measured requests; report is still written) |
| `2` | Regression detected with `--fail-on-regression`, or a run quality gate was breached |
| `3` | Configuration, profile, usage, or report error |
| `4` | Endpoint unavailable before load generation started |

`run` writes a run directory under `--output` (default `runs`). `report` can
regenerate HTML/CSV or print JSON. `compare` refuses direct comparison when
model, GPU hardware, runtime, quantization, context length, or workload differs
materially. Unknown fields are warned about but are not treated as proven
differences.

Detailed usage: [docs/usage.md](docs/usage.md).

### Offline mock server

The bundled mock is a deterministic test double:

```bash
uv run python examples/mock_server.py --port 8099 --ttft-ms 10 --itl-ms 2
uv run inference-benchmark run \
  --profile single-user-chat \
  --endpoint http://127.0.0.1:8099 \
  --model mock-llm \
  --output runs
```

Its reports record `engine=mock-openai`. Mock latency and token counts are
synthetic. Do not present them as model results.

Prompt markers trigger deterministic behaviours for tests:
`__HTTP_500__`, `__MALFORMED_SSE__`, `__NO_USAGE__`, `__SLOW__`, and
`__STREAM_DROP__`.

## Integration

- **Runtime manager / gateway:** point `--endpoint` at any OpenAI-compatible
  base URL or full `/v1/chat/completions` URL. Authentication uses
  `OPENAI_API_KEY` as a bearer token; keys are never written to reports.
- **Prometheus:** set `PROMETHEUS_URL` or `--prometheus-url` to take optional
  read-only instant snapshots of DCGM and vLLM metrics. The exact queries are
  in [docs/gpu-telemetry.md](docs/gpu-telemetry.md).
- **Model catalogue:** a run document records model ID, revision,
  quantization, context length, hardware, runtime, and workload assumptions so a
  catalogue can attach it as a measured performance reference. Never attach an
  estimated value as measured.
- **CI:** the demo is a smoke test; regression comparison can gate a deployment
  pipeline with `--fail-on-regression`.

## Testing

```bash
uv venv
uv pip install -e '.[dev]'
uv run ruff check .
uv run mypy src
uv run pytest -m "not integration and not gpu" -q
./examples/demo.sh
```

- Default tests use the in-process mock server and deterministic fixtures. They
  need no GPU and no external service.
- `@pytest.mark.integration` tests require a real endpoint and are excluded by
  default. Set `BENCHMARK_INTEGRATION_ENDPOINT` and `PAI_MODEL_ID` to run them.
- `@pytest.mark.gpu` tests require `nvidia-smi` and are excluded by default.
- The demo runs two mock benchmarks and a comparison without hardware.

See [docs/testing.md](docs/testing.md).

## Troubleshooting

**Endpoint unavailable (exit 4):** the probe could not get any HTTP response
from `/health`, `/v1/models`, the origin, or the endpoint URL. Check DNS, TLS,
firewall, proxy, and that the server is listening. The benchmark uses
`trust_env=false`, so `HTTP_PROXY`/`HTTPS_PROXY` are not applied.

**All requests 400/404:** confirm the URL. A base URL ending in `/v1` becomes
`/v1/chat/completions`; a full chat-completions URL is used as-is.

**Streaming usage is missing:** some servers require
`stream_options.include_usage`; it is enabled by default. If a server rejects
it, set `include_usage: false` in the profile; token throughput will be marked
unavailable.

**No GPU telemetry:** install NVIDIA drivers and `nvidia-smi`, and pass
`--gpu-metrics`. GPU hardware information is collected even without sampling.
CPU/RAM samples require `psutil` (`.[telemetry]` or `.[dev]`).

**Percentiles labelled insufficient:** fewer than 20 samples are marked
`insufficient_samples`; fewer than 100 receive a warning. This is intentional.
Run more requests for stable tail estimates.

More: [docs/troubleshooting.md](docs/troubleshooting.md).

## Security

- API keys come from environment variables and are never logged, persisted, or
  included in manifests. Do not put credentials in endpoint URLs; the validator
  rejects userinfo and credential-looking query parameters. Recorded commands
  and optional Prometheus URLs are redacted for credential-looking parameters.
- Prompt text and model output are not stored in run records. Records contain a
  prompt SHA-256, character count, token counts from usage, and timing data.
  Text-mode profiles are part of the configuration and are stored in `run.json`
  for reproducibility; do not put secrets in profile text.
- Reports are self-contained and load no external scripts, stylesheets, fonts,
  or CDNs. Treat HTML reports as trusted local artifacts.
- The benchmark is a client. Point it only at endpoints you trust. It is not a
  security scanner, sandbox, or isolation boundary.
- TLS verification is on by default through `httpx`. Client certificates and
  custom CAs are not yet supported.

See [SECURITY.md](SECURITY.md) and [docs/security.md](docs/security.md).

## Contributing

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) and
[docs/development.md](docs/development.md). Run the default lint and test
commands before opening a pull request. Do not weaken the measured-vs-estimated
labels or add fabricated token counts.

## Licence

Apache License 2.0. See [LICENSE](LICENSE).

Copyright 2026 Abdul Rahman.

## Documentation index

- [Installation](docs/installation.md)
- [Configuration](docs/configuration.md)
- [Architecture](docs/architecture.md)
- [Usage](docs/usage.md)
- [Profiles](docs/profiles.md)
- [Metric definitions](docs/metrics-definitions.md)
- [Reporting](docs/reporting.md)
- [Reproducibility](docs/reproducibility.md)
- [Comparison and regression](docs/comparison.md)
- [GPU and host telemetry](docs/gpu-telemetry.md)
- [FAQ](docs/faq.md)
- [Roadmap](docs/roadmap.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Development](docs/development.md)
- [Testing](docs/testing.md)
- [Security](docs/security.md)
- [Integration](docs/integration.md)