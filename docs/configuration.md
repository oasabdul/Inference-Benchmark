# Configuration

## Profile format

Human-authored configuration is YAML. Every profile is a versioned document:

```yaml
apiVersion: pai/v1
kind: BenchmarkProfile
metadata:
  name: concurrent-chat
spec:
  description: Multiple concurrent interactive chat requests
  assumptions:
    - Requests are independent.
    - Output length is capped by max_tokens.
  concurrency: 16
  num_requests: 200
  warmup_requests: 10
  arrival:
    mode: closed
    rate_per_second: null
  input:
    mode: tokens
    tokens: 512
    text: null
  output:
    max_tokens: 256
  stream: true
  request_timeout_seconds: 120
  model: null
  endpoint: null
  seed: 0
  temperature: 0.0
  include_usage: true
  model_metadata:
    revision: null
    quantization: null
    context_length: null
```

Unknown keys are rejected at every level. Validation is local and does not
contact the endpoint:

```bash
inference-benchmark validate --config my-profile.yaml
inference-benchmark validate --config concurrent-chat --json
```

## Fields

### Top level

| Field | Rule |
|---|---|
| `apiVersion` | Must be `pai/v1` |
| `kind` | Must be `BenchmarkProfile` |
| `metadata.name` | 1–63 lowercase letters, digits, or hyphens; starts with a letter or digit |
| `spec` | Required mapping |

### `spec`

| Field | Default | Rule |
|---|---|---|
| `description` | empty | Human-readable workload description |
| `assumptions` | `[]` | Documented workload assumptions; strings |
| `concurrency` | `1` | Maximum in-flight requests, ≥ 1 |
| `num_requests` | `1` | Measured requests, ≥ 1 |
| `warmup_requests` | `0` | Requests excluded from measurements, ≥ 0 |
| `arrival.mode` | `closed` | `closed` or `open` |
| `arrival.rate_per_second` | `null` | Must be `null` for closed; finite > 0 for open |
| `input.mode` | `tokens` | `tokens`, `text`, or `pool` |
| `input.tokens` | `null` | Positive target token count when mode is `tokens` |
| `input.text` | `null` | Exact prompt when mode is `text` |
| `input.texts` | `null` | Non-empty exact prompt pool when mode is `pool` |
| `output.max_tokens` | `128` | Positive completion cap sent to the endpoint |
| `stream` | `true` | Use SSE streaming chat completions |
| `request_timeout_seconds` | `120` | Finite, > 0; total request timeout |
| `model` | `null` | Model identifier; CLI or `PAI_MODEL_ID` may override |
| `endpoint` | `null` | Base URL; CLI or `OPENAI_BASE_URL` may override |
| `seed` | `0` | Recorded seed; prompt construction is deterministic |
| `temperature` | `0.0` | Sent to the endpoint; 0–2 |
| `include_usage` | `true` | Send `stream_options.include_usage` for streaming |
| `model_metadata.revision` | `null` | User-supplied model revision |
| `model_metadata.quantization` | `null` | User-supplied quantization label |
| `model_metadata.context_length` | `null` | User-supplied context length |

The three input modes are mutually exclusive:

- `tokens`: builds deterministic filler text of approximately `tokens * 4`
  characters. It is not a tokenizer-exact prompt and never becomes a measured
  token count.
- `text`: uses one exact prompt, byte for byte. This is the reproducible mode.
- `pool`: selects exact prompts round-robin by measured-request index. The
  `mixed` profile uses this to vary input length without introducing randomness.

### Endpoint and model precedence

1. CLI `--endpoint` / `--model`
2. `OPENAI_BASE_URL` / `PAI_MODEL_ID`
3. `spec.endpoint` / `spec.model`
4. none → configuration error

Endpoint URLs must use `http://` or `https://` and must not contain credentials,
either as userinfo or as credential-looking query parameters such as `api_key`
or `token`. Use `OPENAI_API_KEY` instead. Non-secret query parameters such as
`api-version` are preserved. A base URL ending in `/v1` is extended with
`/chat/completions`; a URL ending in `/chat/completions` is used as-is. Other
paths get `/v1/chat/completions` appended.

## Environment interpolation

YAML string values support:

- `${VAR}` — required; missing variable is a configuration error.
- `${VAR:-default}` — uses the default when the variable is unset.

Example:

```yaml
spec:
  endpoint: ${OPENAI_BASE_URL}
  model: ${PAI_MODEL_ID}
```

Interpolation applies to file-based profiles. Built-in profiles are constants.

## Environment variables

| Variable | Meaning |
|---|---|
| `OPENAI_BASE_URL` | Default endpoint |
| `OPENAI_API_KEY` | Bearer token; never logged or persisted |
| `PAI_MODEL_ID` | Default model identifier |
| `PAI_CONFIG_FILE` | Profile used when neither `--config` nor `--profile` is supplied |
| `PAI_LOG_LEVEL` | `debug`, `info`, `warning` (default), `error` |
| `PAI_LOG_FORMAT` | `json` (default) or `text`; diagnostics go to stderr |
| `PROMETHEUS_URL` | Prometheus base URL for optional snapshots |
| `BENCHMARK_OUTPUT_DIR` | Default parent for run directories (`runs`) |
| `BENCHMARK_GPU_METRICS` | Truthy values enable nvidia-smi sampling |
| `BENCHMARK_GPU_INTERVAL` | Sampling interval in seconds (default 1.0) |
| `BENCHMARK_ENGINE_NAME` | User-supplied engine name override |
| `BENCHMARK_ENGINE_VERSION` | User-supplied engine version override |
| `BENCHMARK_MODEL_REVISION` | User-supplied model revision |
| `BENCHMARK_QUANTIZATION` | User-supplied quantization label |
| `BENCHMARK_CONTEXT_LENGTH` | User-supplied context length (integer) |
| `BENCHMARK_NODE_ID` | Stable node identifier in the manifest |
| `BENCHMARK_DEMO_OUTPUT` | Default demo output directory |

CLI flags override environment variables, which override profile values, which
override built-in defaults.

## Secrets

- Use `OPENAI_API_KEY`; do not embed credentials in YAML or URLs.
- `.env.example` contains placeholders only. Load it in your shell if desired;
  the tool does not read `.env` files automatically.
- `--api-key-env NAME` selects a differently named environment variable.
- Authorization headers, API keys, prompt text, and completions are never
  logged.

## Model and engine metadata

The benchmark does not guess model revision, quantization, or context length.
Supply them when known:

```bash
inference-benchmark run ... \
  --model-revision main \
  --quantization fp8 \
  --context-length 32768 \
  --engine-name vllm \
  --engine-version 0.8.5
```

The engine name/version is normally detected from `/metrics` when the endpoint
exposes a recognised metric such as `inference_engine_info` or
`vllm:build_info`. If detection fails, fields are recorded as null and a warning
is included. User-supplied values override detection and are labelled with
`engine_source: user_supplied`.

## Output and telemetry configuration

- `--output DIR` is the parent directory. Each run gets a fresh
  `bench_<32 hex>` child directory.
- `--gpu-metrics` enables nvidia-smi sampling. Hardware information is still
  collected for the manifest without it.
- `--gpu-interval` controls sampling cadence.
- `--prometheus-url` enables optional read-only instant snapshots.
- psutil host sampling starts automatically when psutil is installed.

There is no global config file beyond the profile; CLI options and environment
variables cover run-time settings. This keeps a run reproducible and explicit.

## Configuration hash

The resolved profile (including endpoint/model overrides) is canonicalised and
hashed with SHA-256. The hash is stored in the manifest and run document.
Changing any profile field changes the hash, which is useful when comparing
runs.