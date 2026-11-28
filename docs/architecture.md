# Architecture

## Scope

`inference-benchmark` is a client-side measurement and reporting tool. It does
not implement an inference server, a scheduler, a tokenizer service, or a
statistical significance engine. It sends OpenAI-compatible chat completion
requests, measures them, and records provenance.

The design follows the collection conventions: YAML configuration, strict
schema validation, structured logs, SemVer, measured/derived/estimated labels,
and no secret or prompt logging.

## Components

### CLI

Typer commands map to small operations:

- `profiles` / `validate` never contact an endpoint.
- `run` resolves a profile, writes a manifest, executes warm-up and measured
  load, summarizes, and writes artifacts.
- `report` reloads an existing run.
- `compare` reads two run documents and emits a comparison document.
- `demo` starts the bundled mock server twice and runs the same flow.

### Configuration

Pydantic models enforce:

- exact `apiVersion` and `kind`;
- known keys only, at every level;
- mode-specific input/arrival constraints;
- positive counts, finite timeouts and rates;
- endpoint URL safety.

Environment interpolation happens before validation. The resolved profile is
canonicalised for the config hash.

### Runner

The runner:

1. Probes the endpoint. Any HTTP response at `/health`, `/v1/models`, the
   origin, or the endpoint proves reachability. Transport failures produce exit
   code 4.
2. Reads `/metrics` to detect the engine and version when present.
3. Builds the manifest in a worker thread (`nvidia-smi`, host facts, git,
   dependency versions). Nothing is guessed.
4. Takes an optional Prometheus start snapshot.
5. Starts the telemetry sampler.
6. Runs warm-up requests closed-loop at profile concurrency.
7. Runs measured requests closed-loop or open-loop.
8. Stops the sampler, takes an optional end snapshot, builds the summary, and
   writes the run directory.
9. Starts the sampler after the start snapshot, so idle time before load is not
   presented as load telemetry.

### Load generation

`asyncio` plus `httpx.AsyncClient` provide the concurrency. The executor owns:

- request construction (model, messages, max tokens, temperature, streaming,
  usage request);
- total timeout (`asyncio.timeout` plus httpx timeouts);
- SSE parsing and content-chunk timestamps;
- non-streaming JSON parsing;
- bounded error-body reading;
- per-request records.

Retries are deliberately not implemented. A retry would change the measured
failure rate and hide tail latency. Connection errors, HTTP errors, malformed
SSE, remote stream errors, timeouts, and cancellation are recorded as outcomes.

### Measurement semantics

- **TTFT** is the time from request start to the first non-empty SSE content
  chunk. Role-only and empty chunks do not count.
- **ITL** is the sequence of intervals between content chunks after the first.
  A chunk is not necessarily a token.
- **End-to-end latency** is monotonic-clock time from request start to the end
  of the stream or response body.
- **Usage** is extracted from the server response. Missing usage stays missing.
- **Aggregate throughput** is reported token total divided by the measured
  wall-clock window (first measured start to last measured completion, after
  warm-up). If any successful request lacks usage, the aggregate is marked
  unavailable.
- **Per-request throughput** is a distribution over successful requests with
  usage.
- **Client scheduling delay** is recorded for open-loop runs but is never
  labelled endpoint queue time.

### Telemetry

`TelemetrySampler` is an asyncio background task. GPU samples call
`nvidia-smi --query-gpu=...` in a worker thread; host samples use psutil. If
neither is available, the run continues and telemetry is marked unavailable.
Prometheus snapshots are read-only instant queries and never fail a run.

### Reports

- `run.json` contains schema version, run ID, status, command, config, manifest,
  summary, telemetry, warnings, and error aggregates. Per-request records are
  written separately to `requests.jsonl` so large runs remain tractable.
- `requests.csv` and `summary.csv` provide flat exports.
- `report.html` is rendered with Jinja2 and inline SVG. No external scripts,
  stylesheets, fonts, or CDNs are referenced.
- HTML throughput buckets are explicitly labelled derived; the headline
  aggregate is exact over the window.
- Comparison checks material compatibility fields before flagging regressions.

## Run directory

```text
runs/
  bench_<32 lowercase hex>/
    run.json
    requests.jsonl
    requests.csv
    summary.csv
    report.html
```

The run ID follows the collection contract `bench_<32 lowercase hex>`. Request
IDs are deterministic `req_<32 lowercase hex>` derived from the seed and request
index, so a repeated profile produces stable request identifiers.

## Error handling and exit codes

Expected failures are typed:

- `ConfigError` → exit 3
- `EndpointUnavailableError` → exit 4
- failed benchmark (zero successful measured requests) → exit 1, report still
  written
- regression with `--fail-on-regression` → exit 2
- quality gate breached with `--fail-on-success-rate` or `--fail-on-error-rate`
  → exit 2

Unexpected client exceptions are converted into per-request `client_error`
records rather than crashing the run. Report I/O errors are reported as
configuration/report errors.

## What the architecture deliberately avoids

- No inference server implementation.
- No tokenizer dependency. Token-mode prompts are approximate input
  construction; measured counts come from usage.
- No retry policy that hides failures.
- No statistical significance claims.
- No fabricated GPU, engine, model revision, quantization, or context values.
- No prompt or completion storage in request records.
- No Docker dependency for the core workflow.

## Extension points

- Add a profile in `profiles.py` and regenerate/validate the YAML copy.
- Add a workload input mode in `config.py` and `prompts.py` while keeping the
  schema explicit.
- Add an engine detector in `telemetry.parse_engine_metrics`.
- Add report charts in `reports/svg.py` and `reports/template.html`.
- Add a metric to the summary and comparison table with explicit units, sample
  counts, and direction.
- Add adapters for GenAI-Perf, Triton Performance Analyzer, or inference-perf
  later; this repository intentionally does not recreate them.