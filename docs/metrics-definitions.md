# Metric definitions

This page defines every measurement precisely. The same definitions are used in
JSON, CSV, HTML, and comparison output. Values are labelled `measured`,
`derived`, or `unavailable`; the tool does not produce `estimated` token counts.

## Per-request record

Each measured attempt produces one record. Warm-up attempts are recorded too,
with `warmup: true`, and are excluded from summary computation.

| Field | Meaning |
|---|---|
| `request_id` | `req_<32 lowercase hex>`, deterministic from seed and index |
| `index` | Global request index within the run (warm-up first) |
| `scheduled_at` | Target dispatch time (for open loop, the arrival schedule) |
| `started_at` | Time the request began sending |
| `completed_at` | Time the outcome was recorded |
| `status` | `success`, `error`, or `cancelled` |
| `http_status` | HTTP status if a response was received |
| `error_type` | Classified failure (`timeout`, `http_500`, `malformed_sse`, ...) |
| `error_code` | Server error code when an OpenAI error envelope supplied one |
| `error_message` | Bounded, sanitised message; response bodies are not stored |
| `model`, `endpoint`, `stream` | Request context; endpoint credentials redacted |
| `prompt_sha256`, `prompt_chars` | Prompt fingerprint and length; prompt text is not stored |
| `requested_input_tokens` | Target for token-mode prompts; not a measurement |
| `requested_output_tokens` | `max_tokens` sent with the request |
| `input_tokens`, `output_tokens`, `total_tokens` | Values from the server `usage` object |
| `*_tokens_source` | `usage` or `unavailable` |
| `usage_reported` | Whether a usage object was present |
| `ttft_ms` | Time to first non-empty SSE content chunk |
| `ttft_status` | `measured`, `unavailable_non_streaming`, or `unavailable_no_content` |
| `chunk_times_ms` | Content-chunk timestamps relative to request start |
| `itl_chunk_ms` | Intervals between content chunks, excluding the first |
| `itl_unit` | Always `sse_content_chunk` |
| `chunk_count` | Non-empty SSE content chunks |
| `e2e_latency_ms` | Monotonic-clock request duration |
| `output_tokens_per_second` | `output_tokens / e2e_latency` when usage is present |
| `client_queue_ms` | Start delay relative to the scheduled time; not endpoint queue time |
| `finish_reason`, `response_id` | Response metadata when supplied |
| `sse_event_count` | JSON SSE data events, excluding `[DONE]` |

## TTFT

```text
TTFT = timestamp(first non-empty content chunk) - timestamp(request start)
```

- Measured only for streaming responses.
- Empty deltas, role-only chunks, usage-only chunks, and finish-only chunks do
  not start the TTFT clock.
- For non-streaming responses `ttft_ms` is null and `ttft_status` is
  `unavailable_non_streaming`.
- If a stream ends successfully with no content, `ttft_status` is
  `unavailable_no_content`.
- A request that errors after content still carries the measured TTFT in its
  record, but error records are not included in the successful-request
  summary latency distributions.

TTFT includes client scheduling, connection, request upload (for large
prompts), server prefill, and first-token generation. For a local client this is
usually dominated by server behaviour, but the report does not claim that.

## Inter-token latency (ITL)

```text
ITL[i] = timestamp(content chunk i+1) - timestamp(content chunk i)
```

- Only intervals after the first content chunk are counted.
- Intervals are in milliseconds and are flattened across successful streaming
  requests for the summary.
- `itl_unit` is `sse_content_chunk`. A chunk can contain multiple tokens, or a
  token can be split across chunks, depending on the server. ITL is therefore a
  **chunk interval**, not a strict token interval. Reports label it explicitly.
- ITL is unavailable for non-streaming profiles and for requests with fewer
  than two content chunks.
- The summary `count` is the number of intervals, not the number of requests.
  This can weight long completions more heavily. The per-request records retain
  the full interval list for custom analysis.

## End-to-end latency

```text
e2e = completion timestamp - request start timestamp
```

Measured with Python's monotonic clock. It covers client dispatch, connection,
upload, server queueing, prefill, decode, network transfer, and client parsing.
It is reported for successful requests. Error and cancellation durations are
retained per record but are not mixed into the success latency distribution.

## Token counts

OpenAI-compatible usage fields:

```json
{"prompt_tokens": 512, "completion_tokens": 128, "total_tokens": 640}
```

- Values must be integers ≥ 0. Booleans, strings, negatives, and non-integers
  become unavailable.
- Missing fields stay missing. `total_tokens` is **not** computed if absent.
- For streaming, the last non-null usage values seen in the SSE stream win. The
  benchmark requests usage via `stream_options.include_usage=true` by default,
  but servers may omit it.
- If usage is absent, `output_tokens` is null and `output_tokens_source` is
  `unavailable`. The benchmark does not estimate from chunks or text.
- If a server reports values inconsistent with its content (for example
  `completion_tokens: 0` with content), the reported values are preserved and
  the inconsistency is not "corrected". This is deliberate: the server is the
  authority on usage.

## Aggregate throughput

```text
window = max(completed_at of measured requests) - min(started_at of measured requests)
aggregate output tokens/s = sum(output_tokens over successful measured requests) / window
```

- Warm-up requests are excluded.
- The window includes failures and cancellations because they are part of the
  offered load.
- Aggregate throughput is computed only when **every** successful measured
  request reported `output_tokens` and the window is > 0.
- If any successful request lacks usage, the aggregate is
  `unavailable_incomplete_usage`; the measured subset total is still exposed for
  transparency, but it is not divided by the window or labelled total.
- Input throughput uses the same rule with `prompt_tokens`.
- Successful requests/s = successful measured requests / window.
- Attempted requests/s = all measured attempts / window.

Aggregate throughput is **never** labelled per-request throughput. It describes
the whole client workload over the measurement window.

## Per-request throughput

```text
per-request output tokens/s = output_tokens / (e2e_latency_ms / 1000)
```

Only requests with reported completion tokens contribute. The summary reports
the distribution (count, min, median, p90, p95, p99, max, mean), explicitly
labelled as a measured subset. This is not the aggregate number.

## Success, failure, and cancellation

- `success`: a complete 2xx response was parsed. A valid response with zero
  content is success if it has a finish reason or usage; a 200 stream with no
  content, no finish reason, and no usage is an `empty_response` error.
- `error`: transport failure, timeout, non-2xx status, malformed SSE/JSON,
  stream error envelope, oversized response, or another client/protocol error.
- `cancelled`: the request task was locally cancelled.

Rates are counts divided by measured attempts. Warm-up is excluded.

## Quality gates

`run` can optionally apply two post-run thresholds:

- `--fail-on-success-rate F`: breach when `rates.success < F`;
- `--fail-on-error-rate F`: breach when `rates.failure > F`.

Both use the rates defined above, so warm-up is excluded, cancellations are
not errors, and a zero denominator produces an unavailable (`null`) rate. An
unavailable rate never passes a configured gate. Thresholds must be between
`0.0` and `1.0`; comparisons are inclusive at the boundary. A breach exits with
code `2`, while the reports and `run.json` are still written.

## Percentiles and sample size

Percentiles use linear interpolation between order statistics (the common
"type 7" definition, same as NumPy's default):

```text
position = (n - 1) * p
value = lower + (upper - lower) * fractional_part(position)
```

Sample-size status:

| Count | Status | Behaviour |
|---|---|---|
| 0 | `no_samples` | Values unavailable |
| 1–19 | `insufficient_samples` | Values are shown for transparency, marked insufficient; no regression flag |
| 20–99 | `warning` | Values are shown with a low-sample warning; regression flags may be raised |
| ≥ 100 | `ok` | No sample-size warning |

Percentiles are descriptive. **No statistical significance is claimed.** For
decisions requiring confidence intervals, repeat runs and analyse the raw JSONL
with an appropriate method.

## Measurement window

The window starts at the earliest start time of a measured request and ends at
the latest completion time, after warm-up. It is not the time from process start
or from the first scheduled request in an open-loop plan. Client scheduling
delay before a request actually starts is recorded per request.

## Queue time

The benchmark does not have a portable endpoint queue-time signal. It does not
label client-side scheduling delay as queue time. The summary contains:

```json
{
  "queue_time": {
    "status": "unavailable",
    "reason": "The benchmark does not infer endpoint queue time ..."
  }
}
```

If an endpoint exposes queue metrics through Prometheus, snapshot them
separately and interpret them as server telemetry, not as a per-request client
measurement.

## Warm-up

Warm-up requests use the profile's model, input construction, output cap,
streaming mode, and concurrency, but run closed-loop regardless of the arrival
mode. They prime caches and connection pools and are excluded from summary
statistics. Their records remain in `requests.jsonl` with `warmup: true`. Failed
warm-ups produce a warning; measured requests still run.

## Why aggregate and per-request differ

A workload with 16 concurrent streams can have a median per-request throughput
of, for example, 40 tokens/s while aggregate throughput is much higher because
16 requests generate tokens in parallel. Neither number replaces the other.
Reports show both, with units and provenance.