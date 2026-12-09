# Testing

## Default command

```bash
uv run pytest -m "not integration and not gpu" -q
```

This is the required development and CI command. It uses only:

- unit fixtures;
- the in-process deterministic mock OpenAI-compatible server;
- temporary directories;
- loopback ephemeral ports.

No GPU, model download, Docker image, database, or external service is required.

## Markers

| Marker | Meaning | Default |
|---|---|---|
| none | Unit or in-process mock test | runs |
| `integration` | Requires a real external endpoint | deselected |
| `gpu` | Requires `nvidia-smi` and real NVIDIA hardware | deselected |

External integration tests also carry `skipif` guards; they skip when
`BENCHMARK_INTEGRATION_ENDPOINT` or `PAI_MODEL_ID` is absent. GPU tests skip when
`nvidia-smi` is absent, even if selected.

## Test layout

```text
tests/unit/
  test_config.py          schema, interpolation, precedence, hashes
  test_stats.py           percentiles, sample thresholds
  test_usage.py           strict usage extraction and merge
  test_sse.py             SSE framing, malformed input, error envelopes
  test_prompts.py         deterministic prompt construction
  test_summary.py         aggregate/per-request, missing usage, warm-up
  test_telemetry.py       nvidia-smi parsing, engine metrics, sampler
  test_manifest.py        manifest, hashes, redaction, git helpers
  test_prometheus.py      snapshots, values, errors, redaction
  test_loadgen_mock.py    streaming/non-streaming, timeout, 500, malformed SSE,
                          missing usage, cancellation, open/closed loops
  test_loadgen_errors.py  response size limit, invalid non-streaming JSON,
                          HTTP error envelopes, non-positive open-loop rate
  test_reports.py         JSON/JSONL/CSV/HTML, self-containment, round-trip
  test_compare.py         compatibility, deltas, thresholds, sample sizes
  test_cli.py             all CLI commands and exit codes
  test_util.py           IDs, URL redaction, atomic writes
tests/integration/
  test_mock_e2e.py        full open-loop run against in-process mock (runs)
  test_external_endpoint.py  marked integration, skipped by default
tests/gpu/
  test_gpu_telemetry.py   marked gpu, skipped by default
```

## Mock server determinants

The mock is a stdlib `ThreadingHTTPServer` on 127.0.0.1 with an ephemeral port.
It supports streaming SSE and non-streaming JSON. Deterministic prompt markers:

| Marker | Result |
|---|---|
| `__HTTP_500__` | HTTP 500 with an OpenAI error envelope |
| `__MALFORMED_SSE__` | Invalid JSON inside the SSE stream |
| `__NO_USAGE__` | Omit usage |
| `__SLOW__` | Multiply configured delays by `slow_factor` |
| `__STREAM_DROP__` | Abrupt close without a terminal chunk |

It also honours `stream_options.include_usage`: streaming omits usage unless
requested, matching OpenAI behaviour; non-streaming includes it by default.

Mock values are synthetic. Tests assert timing relationships and record fields,
not exact wall-clock durations beyond loose bounds.

## CLI tests

Typer `CliRunner` tests invoke commands in-process. They cover:

- version, profiles (human and JSON), export;
- validation success and exit code 3 for invalid/missing profiles;
- successful run with JSON summary and artifact existence;
- success-rate and error-rate quality gates: pass, breach (exit code 2),
  boundary values, warm-up exclusion, invalid thresholds (exit code 3), and the
  `quality_gate` JSON payload;
- failed benchmark exit code 1;
- endpoint unavailable exit code 4;
- report regeneration (HTML/JSON/CSV);
- compare JSON, output files, and exit code 2 with `--fail-on-regression`;
- demo smoke test.

## GPU tests

```bash
pytest -m gpu
```

Prerequisites: NVIDIA driver, `nvidia-smi` on PATH, at least one visible GPU.
These tests collect the manifest and run a short sampler. They do not download
models or start an inference server. They are never required for basic
contribution.

## External integration tests

```bash
BENCHMARK_INTEGRATION_ENDPOINT=http://127.0.0.1:8000 \
PAI_MODEL_ID=my-model \
OPENAI_API_KEY=... \
pytest -m integration
```

These send a single exact-text request with a 16-token cap. They record the
endpoint and model in a temporary run directory.

## Demo

```bash
./examples/demo.sh
# or
uv run inference-benchmark demo --output examples/demo-output
```

The demo runs two mock benchmarks (fast then slow), writes reports, and compares
them. It verifies the full pipeline without hardware. The second run is
deliberately slower so the comparison exercises regression detection. Values are
synthetic and labelled as such.

## Determinism and flakiness

- Request IDs are deterministic from seed and index.
- Prompt construction is deterministic.
- Mock responses and delays are deterministic.
- Timing assertions use loose lower/upper bounds.
- Tests use ephemeral ports and shut servers down in fixtures.
- No test depends on test execution order.
- `sample_run` fixture runs a short profile per test module that requests it.

## Coverage expectations

Changes to measurement, usage extraction, sample-size handling, reports,
comparison, or configuration should include tests for both the success path and
the unavailable/missing-data path. Do not add a test that treats an estimate as
a measurement.