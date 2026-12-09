# Frequently asked questions

Short answers for common questions about benchmarking, profiles, reports, and
reproducibility. Detailed definitions live in
[metrics-definitions.md](metrics-definitions.md); operational problems are in
[troubleshooting.md](troubleshooting.md).

## Scope

### Does this project run or serve a model?

No. `inference-benchmark` is a client-side measurement tool. It sends requests
to an OpenAI-compatible `POST /v1/chat/completions` endpoint and records what it
observes. It does not implement inference, tokenisation, batching, or scheduling.

### Which servers are supported?

Any server that implements the chat-completions request and response shapes,
including vLLM, SGLang, Triton gateways, and hosted APIs. Streaming is supported
with SSE; non-streaming responses are supported with reduced metrics. Embeddings,
completions (non-chat), and audio APIs are not benchmarked.

### Can I try it without a GPU or model?

Yes. Run `./examples/demo.sh` or `inference-benchmark demo`. The demo starts the
bundled in-process mock server and produces reports. Its values are measured but
synthetic; do not present them as model benchmark results.

## Profiles and load

### Which profile should I start with?

Use `single-user-chat` to validate the endpoint and report pipeline. Move to
`concurrent-chat` or `coding-assistant` when you need concurrent streams, and to
`long-context` or `batch-throughput` for those workload shapes. `mixed` rotates
input lengths. Read [profiles.md](profiles.md) before quoting any result.

### What is the difference between closed-loop and open-loop load?

Closed-loop keeps a fixed number of workers busy; a slow server reduces the
request rate. Open-loop schedules arrivals at a configured rate and caps
in-flight requests with concurrency. Open-loop exposes queueing and overload
behaviour more clearly, but the client can still be the bottleneck. Record
`client_queue_ms` and inspect warnings before blaming the server.

### How many requests are enough?

There is no universal number. Fewer than 20 samples are marked
`insufficient_samples`, 20–99 receive a low-sample warning, and 100 or more are
marked `ok`. These are reporting guards, not proof of stability. Repeat runs and
compare distributions when a decision matters.

### Should I use token mode or text mode?

Token mode builds deterministic filler at roughly four characters per token. It
is useful for a repeatable input size but is not an exact tokenizer count. Text
mode sends exact text and is the most reproducible. Pool mode selects exact texts
round-robin. Reported token counts always come from the server usage object.

### Why is warm-up excluded?

Warm-up primes caches, connection pools, and compilation paths. Warm-up records
remain in `requests.jsonl` with `warmup: true`, but summaries and quality gates
use measured requests only. A failed warm-up produces a warning rather than
silently contaminating the result.

## Measurement

### Why are input or output token counts `null`?

The endpoint did not return a usable `usage` object. The benchmark never
estimates tokens from characters, chunks, or prompt text. Throughput is marked
`unavailable_incomplete_usage` rather than divided by a guessed total.

### Why is TTFT or ITL unavailable?

TTFT and ITL require a streaming response. Non-streaming profiles report
`unavailable_non_streaming` by construction. A stream with no content chunks
reports `unavailable_no_content`, even if it ended with a finish reason.

### Why is ITL called a chunk interval?

Streaming servers decide how to group tokens into SSE events. One content chunk
may contain several tokens, or a token may span chunks. The project therefore
measures intervals between non-empty content chunks and labels the unit
`sse_content_chunk`. It is not a tokenizer-level inter-token latency.

### Why is queue time unavailable?

Client scheduling delay is not endpoint queue time. A portable queue metric
would need to come from the server. If an endpoint exposes one through
Prometheus, snapshot it as server telemetry and do not merge it into per-request
client measurements.

### Why does a successful response have an empty content field?

Some servers return only a finish reason and usage for a zero-token completion.
That is recorded as success. A 2xx stream with no content, no finish reason, and
no usage is classified as `empty_response` instead.

## Reporting

### What files does a run produce?

Each run directory contains `run.json` (resolved config, manifest, summary,
telemetry, warnings), `requests.jsonl` (one record per attempt), `requests.csv`,
`summary.csv`, and a self-contained `report.html`. Comparison writes
`comparison.json` and `comparison.html`. Prompt and completion text are not
stored.

### Are reports safe to share?

Reports contain endpoint URLs (credentials redacted), model identifiers, hardware
and software details, and measured values. They do not contain prompts,
completions, API keys, or authorization headers. Review manifest host details
before publishing if hostnames are sensitive.

### Why do reports show a warning on every percentile?

The default profiles often produce fewer than 100 measured requests. That is
intentional honesty: percentiles from small samples are descriptive, not stable
distribution estimates. Increase `num_requests` or repeat runs if you need more
samples.

### Can I regenerate a report without rerunning the benchmark?

Yes:

```bash
inference-benchmark report runs/<run-id>
inference-benchmark report runs/<run-id> --format html --output /tmp/report.html
```

JSON and CSV output are also available. Regeneration reads the stored records and
does not contact the endpoint.

## Comparison and regressions

### What counts as a regression?

`compare` computes relative deltas for throughput, success rate, TTFT p95, ITL
p95, end-to-end p95, and median per-request throughput. A metric moves beyond the
configured relative threshold in the worse direction. The default threshold is
10%. A flag is an observation, not a hypothesis test.

### Why does `compare` refuse to compare my runs?

Model, GPU model/count, CUDA and driver versions, engine and version,
quantization, context length, and workload signature must match. If one is
missing or different, direct comparison is refused and metric deltas are shown
for information only. Informational differences such as endpoint or seed produce
a warning, not a refusal.

### Why is a metric marked `stable` when the value is unavailable?

Check the `status` field, not only the verdict. Metrics with missing values are
`unavailable`; runs that differ materially are `not_directly_comparable`. Neither
can raise a regression flag. The report lists the reason.

### How do I use the exit code in CI?

`compare --fail-on-regression` exits `2` when at least one regression is flagged.
`run` exits `2` only when a configured quality gate is breached. Other codes are
`0` success, `1` benchmark failure, `3` configuration/report error, `4` endpoint
unavailable, and `130` interrupted.

## Reproducibility

### What identifies a run?

The run ID, creation time, canonical config hash, config document, manifest,
command, package and dependency versions, git commit, seed, and per-request
prompt hashes. The full document is `<run_dir>/run.json`.

### Is the manifest hash a repeatability hash?

No. It includes the manifest creation timestamp, so it changes every run. Use the
config hash, seed, and prompt hashes to check whether the workload and request
identity were reproduced.

### Can the benchmark make a non-deterministic server deterministic?

No. It records provenance and the exact workload. Server batching, other tenants,
GPU clocks, cache state, network conditions, and sampling temperature can still
change results. Repeat runs and compare distributions rather than single points.

### How do I compare repeated runs safely?

Keep hardware, runtime, quantization, context, and workload identical. Repeat the
same profile several times, retain `requests.jsonl`, and analyse variability
externally. A threshold breach in one pair is not statistical significance.

## Operations

### How are credentials handled?

The key is read from the environment variable named by `--api-key-env` (default
`OPENAI_API_KEY`), sent as a bearer token, and never written to reports or logs.
Credentials embedded in endpoint URLs are rejected. See [security.md](security.md).

### Why did the endpoint probe pass but requests fail?

The probe only requires any HTTP response, so a reachable server returning 401,
403, or 404 passes. Per-request failures are recorded with their HTTP status and
error type. Check authentication, the model identifier, and the resolved
chat-completions URL.

### Why does `--gpu-metrics` not fail without a GPU?

GPU telemetry is optional. If `nvidia-smi` is absent, the run continues with
`gpu.available: false` and a warning. This keeps laptop and CI runs possible. GPU
tests are marked and skipped by default.

### How do I add or change a profile?

Edit the built-in definitions, export the YAML copies, and validate them. The
steps are in [development.md](development.md). Every profile must document its
assumptions; do not present token-mode filler as an exact token count.
