# GPU and host telemetry

Telemetry is optional and never required for a successful run. Missing tools
produce warnings and `unavailable` fields, not fabricated values.

## Hardware manifest

The manifest is collected regardless of `--gpu-metrics`. It records:

- GPU index, UUID, name, memory total/used, utilization, power draw/limit,
  temperature, SM/memory clocks, driver version from
  `nvidia-smi --query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total,power.draw,power.limit,temperature.gpu,clocks.sm,clocks.mem,driver_version --format=csv,noheader,nounits`;
- GPU count and per-device fields;
- CUDA version parsed from `nvidia-smi`; never guessed;
- driver version from the query or `nvidia-smi`;
- interconnect topology text from `nvidia-smi topo -m` (truncated to 8 KiB);
- power limits from the query when supported;
- CPU model and logical/physical counts;
- system memory total;
- kernel, OS, architecture, hostname (display only);
- optional `BENCHMARK_NODE_ID` for a stable accounting identifier.

The query is retried with a smaller field set if the driver rejects one of the
fields (for example clocks on some platforms). If `nvidia-smi` is absent or
errors, the manifest says so.

## Sampling

Enable with `--gpu-metrics`. Default interval is 1 second, configurable with
`--gpu-interval` or `BENCHMARK_GPU_INTERVAL`.

Each sample contains:

- `timestamp` (RFC 3339 UTC);
- `index`, `uuid`, `name`;
- `utilization_percent`;
- `memory_used_mib`, `memory_total_mib`;
- `power_draw_w`, `power_limit_w`;
- `temperature_c`;
- `sm_clock_mhz`, `mem_clock_mhz`;
- `driver_version`.

The sampler runs as an asyncio background task during warm-up and measured
load. Samples include warm-up and are not filtered to the measurement window;
reports state this. A sampling error stops GPU sampling and adds a warning.

Host sampling uses psutil when installed:

- CPU percent;
- memory used/total/percent;
- timestamps.

Install psutil with `uv pip install -e '.[telemetry]'` or `.[dev]`. If absent,
host samples are unavailable.

## Permissions and containers

`nvidia-smi` must be on `PATH` and able to query the GPUs visible to the
process. Inside containers this usually requires the NVIDIA Container Toolkit
and `NVIDIA_VISIBLE_DEVICES`. MIG devices may expose reduced or different
fields; unsupported fields are parsed as unavailable.

Multiple GPUs are flattened into a single sample list. Charts plot all GPUs
together; use the JSON samples and UUIDs for per-device analysis.

## Prometheus snapshots

Set `PROMETHEUS_URL` or `--prometheus-url`. Start and end snapshots use the
Prometheus HTTP API:

```text
GET <base>/api/v1/query?query=<query>
```

Queries:

| Query | Purpose |
|---|---|
| `avg(DCGM_FI_DEV_GPU_UTIL)` | Mean GPU utilization |
| `sum(DCGM_FI_DEV_FB_USED)` | Total GPU frame-buffer memory used (MiB) |
| `sum(DCGM_FI_DEV_FB_FREE)` | Total GPU frame-buffer memory free (MiB) |
| `avg(DCGM_FI_DEV_POWER_USAGE)` | Mean GPU power draw (W) |
| `sum(vllm:num_requests_running)` | vLLM requests running |
| `sum(vllm:num_requests_waiting)` | vLLM requests waiting |
| `histogram_quantile(0.95, sum(rate(vllm:time_to_first_token_seconds_bucket[5m])) by (le))` | vLLM 5-minute p95 TTFT |

The metric names reflect common DCGM exporter and vLLM exposition. They are
not guaranteed for every deployment. The snapshot records each query's status,
value, labels, and error. A Prometheus failure does not fail the benchmark.

Snapshots are instant queries, not range queries. They are server-side context,
not a substitute for per-request client measurements.

## Engine detection

The runner reads `<origin>/metrics` and the endpoint base `/metrics` (best
effort, bounded to 2 MiB). Detection uses explicit metric evidence:

- an `*_engine_info` metric with `engine`/`version` labels;
- `vllm:` metric prefixes;
- `sglang:` metric prefixes;
- `nv_inference` / `triton:` prefixes;
- a `version` label on an info/build metric.

If no evidence exists, runtime engine fields are null with a warning. User
supplied `--engine-name`, `--engine-version`, or `BENCHMARK_ENGINE_*` values
override detection and set `engine_source: user_supplied`. Versions are never
inferred from package names or `/v1/models`.

## What is not collected automatically

- Model revision, quantization, or context length: user-supplied.
- Total GPU power limits if the driver does not expose them.
- Per-process GPU utilization.
- GPU ECC errors, NVLink throughput counters, or thermal throttle reasons.
- Kubernetes node/pod metadata.
- Remote Prometheus range history.

These may be added through user metadata or external analysis. Do not infer them
from unrelated fields.

## Example manifest fragment

```json
{
  "hardware": {
    "available": true,
    "count": 1,
    "gpus": [
      {
        "index": 0,
        "uuid": "GPU-...",
        "name": "NVIDIA H100 80GB HBM3",
        "memory_total_mib": 81920,
        "power_limit_w": 700.0,
        "driver_version": "550.54"
      }
    ],
    "cuda_version": "12.4",
    "driver_version": "550.54",
    "interconnect_available": true
  }
}
```

Values in a real report come from the actual machine. The fragment above is
illustrative; do not copy its values into a benchmark claim.