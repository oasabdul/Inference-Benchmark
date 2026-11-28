# Comparison and regression detection

```bash
inference-benchmark compare RUN1 RUN2 \
  [--output DIR] [--json] \
  [--regression-threshold 0.10] [--fail-on-regression]
```

`RUN1` is the baseline and `RUN2` is the candidate. Each argument can be a run
directory or a `run.json` path.

## Compatibility checks

Direct comparison is refused when any material field differs:

| Field | Source | Material |
|---|---|---|
| Model ID | resolved profile | yes |
| GPU model and count | manifest hardware | yes |
| CUDA version | manifest hardware | yes |
| Driver version | manifest hardware | yes |
| Runtime engine | manifest runtime | yes |
| Runtime engine version | manifest runtime | yes |
| Quantization | user-supplied runtime metadata | yes |
| Context length | user-supplied runtime metadata | yes |
| Workload signature | arrival, input (including exact text hash), output cap, streaming, concurrency, temperature, timeout, `include_usage` | yes |
| Profile name | config | no (informational) |
| Endpoint | config | no (informational) |
| Seed | config | no (informational) |
| Request/warm-up counts | config | no (sample-size information) |

Rules:

- Both values recorded and equal → `match`.
- Both values missing → `not_recorded`; a warning is added, but this alone does
  not refuse comparison.
- One value missing → `unknown`; a warning says a material difference cannot be
  ruled out.
- Both recorded and different → `different`; material differences refuse direct
  comparison.

This is intentionally conservative about known differences and explicit about
unknowns. It does not guess missing hardware or runtime fields.

## Metrics compared

| Metric | Direction | Source |
|---|---|---|
| Aggregate output tokens/s | higher is better | summary throughput |
| Aggregate input tokens/s | higher is better | summary throughput |
| Success rate | higher is better | counts |
| TTFT p95 | lower is better | latency summary |
| End-to-end p95 | lower is better | latency summary |
| ITL chunk-interval p95 | lower is better | latency summary |
| Per-request output tokens/s (median) | higher is better | per-request distribution |

Deltas:

```text
absolute delta = run2 - run1
relative delta = (run2 - run1) / run1
```

If the baseline is zero, the relative delta is unavailable.

## Regression rule

With threshold `t` (default `0.10`, i.e. 10%):

- Throughput/success direction (higher is better):
  - regression when `relative delta <= -t`;
  - improvement when `relative delta >= +t`.
- Latency direction (lower is better):
  - regression when `relative delta >= +t`;
  - improvement when `relative delta <= -t`.

A metric with fewer than 20 samples in either run is marked
`insufficient_samples`, never flagged. A metric with 20–99 samples can be
flagged, but carries a low-sample warning. A metric with an unavailable value is
`unavailable`, never flagged.

When runs are not directly comparable, every metric is marked
`not_directly_comparable`; values and deltas are shown for information only and
no regression flags are raised.

## Output

```json
{
  "schema_version": "1.0",
  "threshold": 0.1,
  "comparable": true,
  "verdict": "regression",
  "compatibility_checks": [],
  "metrics": [],
  "regressions": [],
  "improvements": [],
  "warnings": [],
  "notes": []
}
```

Verdict values: `regression`, `improvement`, `stable`, or
`not_directly_comparable`.

`--output DIR` writes `comparison.json` and `comparison.html`.

## Exit codes

- `0`: comparison completed; no regression, or `--fail-on-regression` absent.
- `2`: at least one regression and `--fail-on-regression` present.
- `3`: unreadable/invalid run document or invalid threshold.

## Interpretation limits

- A flag is a threshold observation, not proof of causation or statistical
  significance.
- Benchmarking shared infrastructure can produce run-to-run variance. Prefer
  repeated runs, interleaved A/B ordering, and external analysis for decisions.
- The comparison refuses mismatched workloads and hardware because a delta then
  measures the environment, not a change.
- p95 and p99 from small samples are unstable. The tool keeps the sample status
  visible and refuses regression flags under 20 samples.
- Different endpoints are an informational difference in this version. A
  gateway versus direct-server comparison may be valid for your intent, but the
  report labels the endpoint difference so it is not hidden.
- A throughput drop can accompany a latency improvement (for example a
  concurrency or output-length trade-off). Read the full table.

## Recommended workflow

1. Record a baseline run with a fixed profile and manifest metadata.
2. Change one thing: model revision, quantization, runtime, or server settings.
3. Keep endpoint, model ID, GPU, CUDA/driver, context, quantization, workload,
   and sample counts as close as possible.
4. Run the candidate with the same profile.
5. Compare with the intended threshold.
6. For gated CI, use `--fail-on-regression` and preserve both run directories.
7. Investigate flags against raw JSONL and server telemetry; do not treat the
   verdict as a significance test.