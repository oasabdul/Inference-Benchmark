# Usage

## List and validate profiles

```bash
inference-benchmark profiles
inference-benchmark profiles --json
inference-benchmark profiles --export ./my-profiles
inference-benchmark validate --config ./my-profiles/concurrent-chat.yaml
inference-benchmark validate --config concurrent-chat --json
```

`--export` writes editable copies of all six built-ins. Validation checks the
schema and environment interpolation but never contacts an endpoint.

## Run a benchmark

By built-in name:

```bash
inference-benchmark run \
  --profile concurrent-chat \
  --endpoint http://127.0.0.1:8000 \
  --model Qwen/Qwen2.5-7B-Instruct \
  --output runs
```

By file:

```bash
inference-benchmark run \
  --config profiles/coding-assistant.yaml \
  --endpoint https://inference.internal.example/v1 \
  --model coding-model \
  --output runs \
  --gpu-metrics
```

Machine-readable summary:

```bash
inference-benchmark run ... --json
```

The JSON printed by `run --json` is a summary payload with `run_id`, `run_dir`,
`status`, `summary`, and `warnings`. The complete document is
`<run_dir>/run.json`.

Options in addition to the required profile/endpoint/model:

| Option | Purpose |
|---|---|
| `--output DIR` | Parent directory for the run directory (`runs` by default) |
| `--gpu-metrics` | Enable nvidia-smi sampling |
| `--gpu-interval SECONDS` | Sampling interval (default 1.0) |
| `--seed N` | Override the profile seed |
| `--fail-on-success-rate F` | Exit 2 when the measured success rate is below `F` (0.0–1.0) |
| `--fail-on-error-rate F` | Exit 2 when the measured error rate exceeds `F` (0.0–1.0) |
| `--prometheus-url URL` | Optional Prometheus instant snapshots |
| `--model-revision`, `--quantization`, `--context-length` | User-supplied manifest metadata |
| `--engine-name`, `--engine-version` | Override engine detection |
| `--api-key-env NAME` | Environment variable holding the bearer token (default `OPENAI_API_KEY`) |
| `--json` | Print a summary payload to stdout |

If neither `--config` nor `--profile` is given, `PAI_CONFIG_FILE` is used. CLI
endpoint/model values override environment variables and profile values.

### Quality gates

```bash
inference-benchmark run ... \
  --fail-on-success-rate 0.99 \
  --fail-on-error-rate 0.01
```

`--fail-on-success-rate` is a minimum and `--fail-on-error-rate` is a maximum.
Both are fractions between `0.0` and `1.0`; a value outside that range is a
configuration error (exit `3`) and no benchmark starts.

After the run, the gate compares the summary rates and exits with code `2` when
a threshold is breached. Reports and `run.json` are still written. Passing
thresholds, or a run without gate options, keeps the normal exit codes. With
`--json`, the printed payload includes a `quality_gate` object:

```json
{
  "quality_gate": {
    "passed": false,
    "checks": [
      {
        "metric": "success_rate",
        "measured": 0.5,
        "threshold": 0.75,
        "comparison": "minimum",
        "status": "breached",
        "message": "success rate 50.00% is below the minimum 75.00%"
      }
    ]
  }
}
```

Gate semantics match the summary:

- Warm-up requests are excluded from the denominator.
- The success rate is `success / measured attempts`; the error rate is
  `error / measured attempts`.
- Cancelled requests are counted separately and do not count as errors.
- A rate is unavailable when there are zero measured attempts. An unavailable
  rate cannot pass a configured gate, but a run with no successful measured
  requests already exits `1` before the gate is considered.

Comparisons are inclusive at the boundary: a success rate equal to the minimum
passes, and an error rate equal to the maximum passes.

### Endpoint URL forms

All of these work:

```text
http://127.0.0.1:8000
http://127.0.0.1:8000/v1
http://127.0.0.1:8000/v1/chat/completions
```

The first two are extended to `/v1/chat/completions`; the full URL is used
as-is. A path prefix is preserved, which supports gateway routes such as
`https://gateway.example/openai/v1`.

### Authentication

```bash
export OPENAI_API_KEY='...'
inference-benchmark run ...
```

The key is sent as `Authorization: Bearer ...` and is never logged or persisted.
Use `--api-key-env OTHER_NAME` for a different variable. Credentials in URLs are
rejected. The HTTP client ignores proxy environment variables
(`trust_env=false`) for measurement consistency; configure network routing at
the host level if needed.

### GPU and host telemetry

```bash
inference-benchmark run ... --gpu-metrics --gpu-interval 0.5
```

GPU hardware manifest collection happens even without `--gpu-metrics`. GPU
sampling needs `nvidia-smi`; CPU/RAM sampling needs psutil
(`uv pip install -e '.[telemetry]'`). A missing telemetry source produces a
warning, not a failed benchmark.

### Prometheus

```bash
export PROMETHEUS_URL=http://127.0.0.1:9090
inference-benchmark run ... --gpu-metrics
```

Read-only instant queries are taken at the start and end of the run. Failures
are recorded per query. See [gpu-telemetry.md](gpu-telemetry.md) for the exact
queries.

### Cancellation

`Ctrl-C` interrupts the CLI. Per-request cancellation is handled in the library:
a cancelled request is recorded with status `cancelled` and error type
`cancelled`. The CLI does not currently write a partial report after an
interactive interrupt.

## Reports

```bash
inference-benchmark report runs/bench_<id>
inference-benchmark report runs/bench_<id> --format html
inference-benchmark report runs/bench_<id> --format html --output custom.html
inference-benchmark report runs/bench_<id> --format json
inference-benchmark report runs/bench_<id> --format json --output report.json
inference-benchmark report runs/bench_<id> --format csv --output csv-dir
```

Without `--format`, HTML and both CSVs are regenerated in place. With
`--format json` and no output, the full run document is printed to stdout. CSV
format writes `requests.csv` and `summary.csv` into the output directory (or the
run directory when no output is given).

## Compare runs

```bash
inference-benchmark compare runs/run-a runs/run-b
inference-benchmark compare runs/run-a runs/run-b --json
inference-benchmark compare runs/run-a runs/run-b \
  --output comparisons \
  --regression-threshold 0.10 \
  --fail-on-regression
```

The baseline is the first argument; the candidate is the second. The command:

- checks model, GPU model/count, CUDA/driver, runtime engine/version,
  quantization, context length, and workload signature;
- refuses direct comparison if material fields differ;
- warns about unknown fields and informational differences;
- computes absolute and relative deltas for aggregate throughput, per-request
  throughput, success rate, TTFT p95, ITL p95, and end-to-end p95;
- flags throughput drops or latency increases at or beyond the threshold;
- never flags metrics with fewer than 20 samples;
- adds a low-sample warning for fewer than 100 samples;
- does not perform a significance test.

Exit codes: `0` when no regression (or when `--fail-on-regression` is absent),
`2` when a regression is detected and `--fail-on-regression` is set, `3` for
invalid input.

## Demo

```bash
inference-benchmark demo
inference-benchmark demo --output my-demo
./examples/demo.sh
```

The demo:

1. Starts the mock OpenAI-compatible server with low synthetic delays.
2. Runs a 20-request streaming profile.
3. Starts the mock again with deliberately higher delays.
4. Runs the same profile.
5. Writes JSON/CSV/HTML reports for both runs.
6. Compares them and writes `comparison.json` and `comparison.html`.

The comparison is expected to detect regressions. The data describes the mock
server, not a model. Every demo run includes a warning and records
`engine=mock-openai`.

## Mock server

```bash
uv run python examples/mock_server.py --help
uv run python examples/mock_server.py --port 8099 --ttft-ms 10 --itl-ms 2
```

Supported endpoints: `/health`, `/ready`, `/v1/models`, `/metrics`, and
`POST /v1/chat/completions`. It supports streaming and non-streaming responses.
Latency and token counts are synthetic.

Prompt markers provide deterministic test behaviours:

| Marker | Behaviour |
|---|---|
| `__HTTP_500__` | Return an OpenAI-style 500 error |
| `__MALFORMED_SSE__` | Emit invalid JSON inside the SSE stream |
| `__NO_USAGE__` | Omit the usage object |
| `__SLOW__` | Multiply delays by `slow_factor` (default 10) |
| `__STREAM_DROP__` | Close the stream abruptly without a terminal chunk |

The mock is a test double and is not hardened for untrusted traffic.

## Logging

Diagnostics default to JSON Lines on **stderr** so stdout remains
machine-readable. `PAI_LOG_FORMAT=text` switches to a human format.
`PAI_LOG_LEVEL=debug` enables more detail. API keys, prompts, completions, and
authorization headers are never logged.

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Success; no regression |
| `1` | Benchmark failed; no successful measured requests (report written) |
| `2` | Regression detected with `--fail-on-regression`, or a run quality gate was breached |
| `3` | Configuration, validation, usage, report, or comparison input error |
| `4` | Endpoint unavailable before load generation |