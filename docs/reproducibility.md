# Reproducibility

## What is recorded

Each run records:

- the exact resolved profile (`config.profile`), including endpoint, model,
  seed, temperature, `include_usage`, and model metadata;
- the canonical config SHA-256;
- the manifest SHA-256;
- the command line, with credential-looking values redacted;
- package version, Python version, dependency versions;
- git commit and worktree-dirty flag for the repository containing the working
  directory (when available);
- GPU model/count/memory/UUID/driver/CUDA, interconnect, and power limits when
  nvidia-smi exposes them;
- CPU model/count, memory, OS, kernel;
- inference engine and version when exposed by `/metrics` or supplied by the
  user;
- model revision, quantization, and context length when supplied by the user;
- seed;
- per-request prompt SHA-256 and character count;
- request IDs derived deterministically from seed and index;
- raw timing and usage per request;
- telemetry samples and warnings.

A run can be regenerated only if the endpoint/server state is reproducible. The
benchmark records provenance; it cannot make a non-deterministic server
deterministic.

## Seeds

`spec.seed` is recorded and used for deterministic prompt/request identity. The
current profiles do not need randomness because:

- token-mode prompts are deterministic filler;
- text mode is exact;
- pool mode is round-robin;
- open-loop arrival uses fixed intervals.

The seed remains part of the contract for future stochastic profiles. Override
it with `--seed`.

## Exact prompt reproduction

- `input.mode=text` stores the exact text in `config.profile` and hashes it per
  request. This is the byte-exact mode.
- `input.mode=pool` stores the exact prompt pool and selects entries
  round-robin.
- `input.mode=tokens` stores the target token count and builds deterministic
  filler at about four characters per token. The target is not a tokenizer
  count; measured counts come from usage.

Text-mode profiles are part of the stored configuration. Do not put secrets in
profile prompt text.

## Endpoint and model identity

The manifest records the endpoint only indirectly in the resolved config, the
model identifier sent in requests, and any user-supplied revision/quantization/
context. It does not assume a model revision from the model name. If `/metrics`
does not expose an engine version, the field is null and a warning is added.

## Dependencies

`manifest.benchmark.dependencies` records installed versions for typer,
pydantic, PyYAML, httpx, jinja2, rich, and psutil. Optional psutil may be absent;
it is recorded as null.

## Git

`git -C <cwd> rev-parse HEAD` and `git status --porcelain` are read but never
modified. The tool does not change global Git configuration, create remotes, or
push.

## Config and manifest hashes

Both hashes use canonical JSON (sorted keys, compact separators) and SHA-256.
The config hash is stable for the same resolved profile. The manifest hash
includes the creation timestamp and therefore changes per run; use it to detect
changes to the manifest document, not as a repeatability hash. Use the config
hash plus seed and prompt hashes for repeatability checks.

## Measuring repeatability

The benchmark does not claim statistical confidence. To assess repeatability:

1. Use the same endpoint, model, runtime, hardware, and profile.
2. Repeat the run several times. Each run gets a unique run ID.
3. Compare run JSONL files or summary values externally.
4. Treat differences within run-to-run variance as noise. The comparison command
   uses a threshold, not a hypothesis test.

## What can differ between supposedly identical runs

- Server batching and scheduling.
- Other tenants sharing the endpoint or GPU.
- GPU clocks, power limits, and thermal state.
- Prefix-cache state and KV-cache pressure.
- Network path and congestion.
- Client load and connection reuse.
- Server nondeterminism at temperature > 0.
- Actual completion lengths, even with `max_tokens` fixed.
- Warm-up effectiveness.

Record and compare the manifest. If hardware, runtime, quantization, context, or
workload changes materially, the comparison command refuses direct comparison.

## Offline reproducibility

The demo uses fixed mock delays and deterministic token counts. Its run IDs
differ per execution, but timings depend on local scheduling. The demo is
intended to verify the pipeline, not to produce a stable performance number.
Even mock measurements vary by milliseconds.