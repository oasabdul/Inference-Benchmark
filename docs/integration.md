# Integration

`inference-benchmark` is independently adoptable. Integration uses HTTP and
files; no shared library is required.

## Runtime manager and gateway

Point the benchmark at any OpenAI-compatible base or chat-completions URL:

```bash
inference-benchmark run \
  --profile concurrent-chat \
  --endpoint http://127.0.0.1:8000 \
  --model Qwen/Qwen2.5-7B-Instruct \
  --output runs
```

A runtime manager record such as:

```json
{
  "model_alias": "chat",
  "engine": "vllm",
  "base_url": "http://127.0.0.1:8000",
  "metrics_url": "http://127.0.0.1:8000/metrics",
  "model_id": "Qwen/Qwen2.5-7B-Instruct@main"
}
```

maps directly:

```bash
inference-benchmark run \
  --profile coding-assistant \
  --endpoint http://127.0.0.1:8000 \
  --model Qwen/Qwen2.5-7B-Instruct \
  --model-revision main \
  --engine-name vllm \
  --output runs/coding
```

If the endpoint is a gateway, use its route prefix. Bearer authentication comes
from `OPENAI_API_KEY` or `--api-key-env`.

## Prometheus / observability

Set `PROMETHEUS_URL` or `--prometheus-url` to capture start/end snapshots of
DCGM and vLLM metrics alongside client measurements. The queries are read-only
instant queries and are documented in [gpu-telemetry.md](gpu-telemetry.md).

Prometheus snapshots are server-side context. They do not replace per-request
TTFT/ITL/e2e measurements.

## Model catalogue

A catalogue can attach a run as a performance reference. Store:

- `run_id` (`bench_...`);
- exact `config.profile` and config SHA-256;
- manifest SHA-256 and hardware/runtime fields from the manifest;
- metric name, value, unit, sample count, and provenance.

Example catalogue fragment (placeholder values must be replaced with values
from a real run; never fill them with estimates):

```json
{
  "source_run_id": "bench_<32 hex from run.json>",
  "metric": "ttft_p95_ms",
  "value": "<copy summary.latency.ttft_ms.p95>",
  "samples": "<copy summary.latency.ttft_ms.count>",
  "provenance": "measured",
  "sample_status": "warning",
  "model_id": "<manifest.runtime.model_id>",
  "revision": "<manifest.runtime.revision>",
  "quantization": "<manifest.runtime.quantization>",
  "context_length": "<manifest.runtime.context_length>",
  "engine": "<manifest.runtime.engine>",
  "engine_version": "<manifest.runtime.engine_version>",
  "hardware": "<manifest.hardware signature>",
  "config_sha256": "<config.sha256>",
  "manifest_sha256": "<manifest_sha256>",
  "measured_at": "<run.created_at>"
}
```

Rules:

- If usage was absent and throughput is `unavailable_incomplete_usage`, do not
  publish a throughput reference.
- If sample status is `insufficient_samples`, label it and avoid tail-latency
  claims.
- Keep the exact profile assumptions with the reference.
- Estimated token counts are never produced by this repository.

## Diagnostics

A diagnostics tool can consume:

- `run.json` for summary/manifest/warnings;
- `requests.jsonl` for per-request status, latency, and usage;
- `summary.csv` for flat tables;
- `report.html` for human review.

Exit codes allow automation:

- `1`: benchmark failed;
- `2`: regression with `--fail-on-regression`, or a breached run quality gate;
- `3`: config/report error;
- `4`: endpoint unavailable.

## Deployment kit

The repository is CLI-only; no Dockerfile is required. A deployment recipe can
install the wheel and call the CLI:

```bash
uv pip install inference_benchmark-0.1.0-py3-none-any.whl
OPENAI_API_KEY=... inference-benchmark run \
  --profile concurrent-chat \
  --endpoint http://gateway:8080/v1 \
  --model chat \
  --output /var/lib/pai/benchmarks \
  --gpu-metrics
```

Keep run directories on persistent storage if they will be compared or attached
to a catalogue. Reports contain operational metadata; apply access controls.

## Repeated benchmark gates

For CI or release gates:

```bash
inference-benchmark compare baseline candidate \
  --output comparisons/$(date -u +%Y%m%dT%H%M%SZ) \
  --regression-threshold 0.10 \
  --fail-on-regression
```

Store both runs. A regression flag is a threshold observation, not proof of
statistical significance.