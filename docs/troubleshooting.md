# Troubleshooting

## Exit code 4: endpoint unavailable

The probe tries `GET` on:

1. `<origin>/health`
2. `<origin>/v1/models`
3. `<origin>/`
4. the endpoint URL itself

Any HTTP response, including 401, 403, or 404, proves reachability. All
transport failures produce exit 4. Check:

- DNS, port, TLS certificate, firewall, and that the server is listening;
- whether the endpoint is an OpenAI-compatible chat endpoint;
- proxy settings: the benchmark uses `trust_env=false`, so `HTTP_PROXY` and
  `HTTPS_PROXY` do not apply;
- client certificates: not yet supported;
- IPv6/IPv4 resolution.

Use the mock server to verify the client:

```bash
uv run python examples/mock_server.py --port 8099
uv run inference-benchmark run --profile single-user-chat \
  --endpoint http://127.0.0.1:8099 --model mock-llm --output /tmp/runs
```

## HTTP 404

The URL may be wrong. A base URL is extended with `/v1/chat/completions`; a full
`/v1/chat/completions` URL is used unchanged. Gateways with a path prefix are
preserved. Check whether your gateway expects `/openai/v1`, `/v1`, or a
different chat route.

## HTTP 400 mentioning `stream_options`

Some servers reject `stream_options.include_usage`. Set `include_usage: false`
in the profile. Streaming usage will then be absent unless the server sends it
anyway; aggregate token throughput becomes unavailable, which is correct rather
than estimated.

## HTTP 401/403

Set `OPENAI_API_KEY` (or use `--api-key-env`). The probe treats 401 as
reachable, so the run proceeds and each request records the HTTP error. Check
gateway tenant/model routing and key permissions.

## Timeouts

`request_timeout_seconds` is a total request timeout. A streaming response that
takes longer than the total deadline is cancelled. Large prompts and long
outputs need larger timeouts. Check server logs; the client records
`error_type: timeout` without retrying.

## Malformed SSE

`error_type: malformed_sse` means an SSE `data:` payload was not a JSON object.
The tool does not skip malformed data silently. Investigate the server/proxy:
some proxies buffer or rewrite SSE; HTTP/2 intermediaries can break framing.
The mock directive `__MALFORMED_SSE__` reproduces the client path.

## Stream ends with no content

A 200 stream with no content, no finish reason, and no usage is recorded as
`empty_response`. A valid content-filtered or zero-token completion with a
finish reason or usage is success. Check `max_tokens` and server policy.

## Token counts unavailable

If `usage` is missing:

- streaming: ensure `include_usage: true` and that the server supports it;
- non-streaming: the server should return `usage` by default;
- proxies may strip usage;
- aggregate throughput is deliberately `unavailable_incomplete_usage`.

The benchmark does not estimate tokens from chunk counts. Chunk counts are
recorded for diagnosis but are not token counts.

## TTFT or ITL unavailable

- Non-streaming profiles cannot measure TTFT or ITL. This is expected.
- Streaming with fewer than two content chunks has no ITL intervals.
- A successful stream with zero content has no TTFT.
- Role-only chunks and usage-only chunks do not count as content.

## GPU telemetry missing

- `nvidia-smi` must be on PATH and able to see the GPUs.
- In containers, use the NVIDIA Container Toolkit and correct
  `NVIDIA_VISIBLE_DEVICES`.
- `--gpu-metrics` is required for sampling; hardware manifest collection happens
  regardless.
- Some drivers do not expose clocks or power; those fields are null.
- MIG devices can have limited fields.

CPU/RAM samples need psutil:

```bash
uv pip install -e '.[telemetry]'
```

## Prometheus snapshot incomplete

Check `telemetry.prometheus.snapshots[].queries[].error`. Metric names can differ
between exporters. A failed snapshot does not fail the run.

## Percentiles marked insufficient

Fewer than 20 samples → `insufficient_samples`; fewer than 100 → warning. This is
intentional. Run more requests for stable tails. The tool does not hide values
but refuses regression flags under 20 samples.

## Comparison says "not directly comparable"

Model, GPU, CUDA/driver, runtime, quantization, context, or workload differs.
Inspect `compatibility_checks` and `material_differences`. Re-run with matched
profiles and metadata. If a field is unknown, the report warns rather than
guessing.

## Regression flag but no obvious cause

- Repeat both runs; variance can exceed 10% on shared hardware.
- Check GPU clocks, power, thermal state, other tenants, and prefix cache.
- Check actual completion token counts; `max_tokens` is a cap, not a guarantee.
- Confirm the workload signature and sample counts.
- Do not treat the flag as statistical significance.

## Report cannot be loaded

`report` and `compare` require `schema_version` `1.0` and a complete `run.json`.
If `requests.jsonl` is missing, report regeneration cannot rebuild per-request
tables. Preserve the complete run directory.

## Demo fails to bind or connect

The demo uses ephemeral ports on 127.0.0.1. Security software or a restrictive
network sandbox may block loopback TCP. The test suite uses the same mechanism.
Allow loopback connections or use a machine/container that permits them.

## Logs are JSON on stderr

By design, stdout is reserved for results and diagnostics use stderr. Set
`PAI_LOG_FORMAT=text` for human-readable diagnostics. Set
`PAI_LOG_LEVEL=debug` for more detail, but prompts and keys are never logged at
any level.

## Installation issues

- Python must be ≥ 3.11.
- Recreate the uv environment after changing extras.
- `uv run mypy` needs `types-PyYAML`, included in `.[dev]`.
- The wheel includes report templates; a source checkout install is editable and
  uses the templates in `src/inference_benchmark/reports/`.