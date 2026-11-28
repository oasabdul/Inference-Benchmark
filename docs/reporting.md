# Reporting

Every run writes a directory:

```text
runs/bench_<32 lowercase hex>/
  run.json          # summary, config, manifest, telemetry, warnings
  requests.jsonl    # one JSON object per attempt (large; separate)
  requests.csv      # flat per-request export
  summary.csv       # flat aggregate metrics
  report.html       # self-contained report with inline SVG
```

`--output DIR` is the parent directory. The run directory name is the run ID
contract `bench_<32 lowercase hex>`.

## `run.json`

Top-level fields:

| Field | Contents |
|---|---|
| `schema_version` | `1.0` |
| `package` | Package name and version |
| `run_id` | `bench_...` |
| `created_at` | RFC 3339 UTC |
| `status` | `success`, `failed`, or `cancelled` |
| `command` | Recorded command line, with credential-looking values redacted |
| `config.source` | Built-in name or resolved profile path |
| `config.sha256` | Canonical resolved config hash |
| `config.profile` | Exact resolved profile including endpoint/model |
| `manifest` | Hardware, host, runtime, benchmark, and dependency manifest |
| `manifest_sha256` | Canonical manifest hash |
| `summary` | Counts, rates, window, throughput, latency, sample statuses, warnings |
| `telemetry` | GPU/host samples, Prometheus snapshots, availability |
| `warnings` | Run-level warnings |
| `errors` | Per-error-type counts |
| `requests` | File name and measured/warm-up counts |
| `outputs` | Relative artifact file names |

Per-request records are not embedded in `run.json`; this keeps the run document
small. `requests.jsonl` is the authoritative per-request data.

## `requests.jsonl`

One JSON object per line for every attempt, including warm-up. Fields are
documented in [metrics-definitions.md](metrics-definitions.md). Prompt text and
completion text are not stored; only prompt hash, prompt length, timings, usage,
status, and error metadata are recorded.

## CSV

`requests.csv` has a stable header with request identity, timing, status, source
flags, token counts, TTFT, content-chunk timestamps and ITL as JSON arrays, chunk
count, end-to-end latency, throughput, client scheduling delay, and response
metadata.

`summary.csv` is a long-format table:

```text
section,metric,value,unit,status,samples
```

Sections include counts, rates, measurement window, throughput (output/input),
latency (TTFT, ITL, end-to-end), per-request throughput, errors, and queue-time
availability. Empty `value` cells correspond to unavailable metrics; read the
`status` column rather than treating the empty value as zero.

## HTML

The HTML report is a single file with:

- inline CSS and inline SVG charts;
- no external scripts, stylesheets, fonts, or CDNs;
- header with run, profile, model, endpoint, status, loop mode, streaming mode;
- warning/limitation block;
- key metric cards (aggregate throughput, success rate, TTFT/e2e/ITL p95);
- workload and declared assumptions;
- throughput chart, end-to-end latency histogram, TTFT histogram, ITL histogram;
- GPU utilization/power and host CPU charts when samples exist;
- throughput and latency tables with sample status;
- outcome counts, HTTP status counts, error types;
- environment and manifest: engine/source, model revision, quantization,
  context, GPU devices, CUDA/driver, CPU, memory, OS/kernel, git commit,
  config/manifest hashes, command;
- first 200 measured requests;
- provenance notes and limitations.

The throughput chart is explicitly **derived**: measured output tokens are
assigned to the bucket in which their request completed. The headline aggregate
throughput is exact over the measured window. Charts are not presented as
statistical evidence.

Unavailable values are rendered as `unavailable`, not as zero. Sample status is
shown next to percentile tables.

## Regenerating reports

```bash
inference-benchmark report RUN_DIR
inference-benchmark report RUN_DIR --format html
inference-benchmark report RUN_DIR --format json
inference-benchmark report RUN_DIR --format csv
```

`report` loads `run.json` and `requests.jsonl`, validates the schema, and
regenerates from the stored data. It does not contact the endpoint.

- `--format html` writes `report.html` (or `--output FILE`).
- `--format json` prints the run document (or writes `--output FILE`).
- `--format csv` writes `requests.csv` and `summary.csv` into `--output DIR` or
  the run directory.
- No `--format` regenerates HTML and both CSVs in place.

## Comparison reports

`compare --output DIR` writes:

```text
DIR/comparison.json
DIR/comparison.html
```

The HTML contains run cards, compatibility checks, metric deltas, regression
flags, warnings, and interpretation notes. It is self-contained.

See [comparison.md](comparison.md).

## Measured, derived, unavailable

- **Measured:** latencies from the monotonic clock; token counts from the
  server usage object; GPU/host samples from nvidia-smi/psutil; HTTP status.
- **Derived:** aggregate throughput (measured tokens divided by measured
  window), percentiles (order statistics), bucketed throughput chart,
  comparison deltas. Derived values are labelled.
- **Unavailable:** missing usage, TTFT/ITL for non-streaming, queue time,
  telemetry when tools are absent, incomplete aggregates.
- **Estimated:** the tool does not emit estimated token counts. Token-mode
  prompt targets are input-construction parameters, labelled
  `requested_input_tokens`, never measured tokens.

## Report safety

HTML reports escape data and load no external resources. They may nevertheless
contain endpoint hostnames, paths, model identifiers, hardware serial/UUID
information, and run metadata. Treat them as internal artifacts and apply your
organisation's data-handling rules.