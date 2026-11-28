# Workload profiles

Six profiles ship with the package. They are starting points, not claims about
production traffic. Each records explicit assumptions in `spec.assumptions`, and
the manifest records the resolved profile with a SHA-256 hash.

| Profile | Requests / warm-up | Concurrency | Input → output | Arrival | Streaming | Intended use |
|---|---|---|---|---|---|---|
| `single-user-chat` | 20 / 3 | 1 | 256 → 128 tokens | closed | yes | Single-stream interactive latency |
| `concurrent-chat` | 200 / 10 | 16 | 512 → 256 tokens | closed | yes | Batching and concurrent chat |
| `coding-assistant` | 40 / 4 | 4 | 1024 → 512 tokens | closed | yes | Longer single-turn completions |
| `long-context` | 20 / 2 | 2 | 8192 → 128 tokens | closed | yes | Prefill and KV-cache pressure |
| `batch-throughput` | 256 / 8 | 32 | 256 → 128 tokens | closed | no | Throughput-oriented batch load |
| `mixed` | 60 / 6 | 8 | pool of 3 texts → 256 tokens | open, 2 req/s | yes | Mixed prompt lengths and arrival pacing |

Inspect or export them:

```bash
inference-benchmark profiles
inference-benchmark profiles --json
inference-benchmark profiles --export ./profiles
```

## Assumptions that apply to all profiles

- Requests are independent; there is no conversation history unless a profile's
  exact text contains it.
- The endpoint, model, revision, quantization, context length, and hardware are
  supplied at run time. The profiles do not assume them.
- Output is capped by `max_tokens`; generation may stop at EOS earlier. Actual
  usage is recorded from the server.
- Token-mode prompts approximate a target length at roughly four characters per
  token. This is input construction, not a measured token count. `usage` is the
  only source for reported input/output token counts.
- TTFT and ITL require streaming. A chunk is not necessarily a token; ITL is
  measured between non-empty SSE content chunks.
- Warm-up requests are closed-loop at the profile concurrency regardless of the
  arrival mode, and are excluded from the measured summary. Warm-up failures
  are warned about.
- No retries are performed.

## Profile details

### single-user-chat

One request in flight. This measures single-stream TTFT, ITL, and end-to-end
latency, not server capacity. If the server queues other traffic, that is
outside this profile's control. Use it for interactive regression checks on an
otherwise idle endpoint.

### concurrent-chat

Sixteen in-flight requests, closed-loop. This exercises continuous batching and
scheduler behaviour. It is not a tenant population model and does not include
per-user think time. Throughput from this profile is aggregate throughput under
a fixed client concurrency.

### coding-assistant

Longer outputs and a 1024-token input target. Four streams approximate a small
team. Tool calls, repository context, multi-turn editing, and prompt caching are
out of scope. Because output is capped at 512 tokens, both prefill and decode
contribute to end-to-end latency.

### long-context

An 8192-token input target, about 32,768 synthetic characters, and only 128
output tokens. It stresses prefill and KV-cache capacity. The context window is
not discovered; a server that rejects the prompt will produce request errors.
Two concurrent requests limit ad-hoc memory pressure; this is not a maximum
capacity test.

### batch-throughput

Non-streaming, 32 in flight. TTFT and ITL are unavailable by construction;
end-to-end latency and aggregate throughput remain valid. Since responses are
not streamed, the client cannot observe first-token time. High concurrency may
cause server-side queueing that is not reported as queue time unless the
endpoint exposes it.

### mixed

Open-loop with fixed 0.5-second inter-arrivals (2 requests/s) and a maximum of
eight in flight. A pool of three exact prompts (chat, coding, operations) is
selected round-robin. Text mode is byte-reproducible. If offered load exceeds
capacity, client scheduling delay is recorded per request but is not endpoint
queue time.

The implementation uses deterministic fixed inter-arrival spacing. It does not
claim a Poisson process or real user think time.

## Creating a custom profile

Start from an exported YAML file or the example in
[configuration.md](configuration.md). Validate it:

```bash
inference-benchmark validate --config my-profile.yaml
```

A useful profile documents:

- the arrival process and concurrency;
- input construction and its limitations;
- output cap;
- streaming choice;
- timeout and warm-up;
- hardware/model metadata assumptions that are supplied externally.

Avoid text-mode prompts containing secrets: profile text is part of the exact
config and is stored in `run.json` for reproducibility. Request records store
only a prompt hash, character count, and timing/usage fields.

## Why token-mode prompts are approximate

A tokenizer dependency would tie the benchmark to one model family and add a
large dependency. Instead, token mode repeats a deterministic filler paragraph
to `tokens * 4` characters. The target is explicitly a target. If the endpoint
returns `usage.prompt_tokens`, that value is recorded as measured. If it does
not, input token counts and input throughput are marked unavailable. No
estimated count is substituted.