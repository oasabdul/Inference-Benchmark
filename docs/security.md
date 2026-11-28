# Security

## Secrets

- API keys are read from environment variables (`OPENAI_API_KEY` by default, or
  the name supplied with `--api-key-env`).
- Keys are sent only as an `Authorization: Bearer` header to the configured
  endpoint.
- Keys are never logged, written to run artifacts, embedded in manifests, or
  included in HTML reports.
- Endpoint URLs with userinfo (`user:password@host`) are rejected. Query
  parameters whose names look like credentials are redacted in stored/report
  URLs and recorded commands.
- `.env.example` contains placeholders only. The tool does not read `.env`
  automatically; load variables in your shell or process manager.

## Prompts and completions

- Request records store a prompt SHA-256, prompt character count, timing,
  usage, status, and error metadata. Prompt text and completion text are not
  stored.
- Text-mode profiles are configuration. Their exact prompt text is stored in
  `run.json` because reproducibility requires it. Do not put secrets or personal
  data into profile text.
- Error messages are bounded and sanitised. Raw response bodies are not stored;
  non-JSON error bodies are represented by status and byte count. OpenAI error
  envelope messages are preserved because they aid diagnosis; treat them as
  server-controlled data.
- Logs never include prompts, completions, keys, tokens, or raw authorization
  headers.

## Reports

- HTML reports are self-contained: no external scripts, stylesheets, fonts, or
  CDNs. They can be opened offline.
- Jinja2 autoescaping is enabled for generated templates. Inline SVG labels are
  escaped.
- Reports can contain endpoint hostnames, paths, model identifiers, GPU
  UUIDs/serial details, hostname, CPU model, software versions, and run
  metadata. Store and share them according to your organisation's data
  classification.
- CSV/JSON exports contain the same operational metadata but no prompt or
  completion text.

## Network behaviour

- The HTTP client uses `trust_env=false`, so `HTTP_PROXY`, `HTTPS_PROXY`, and
  related environment variables are not used. This avoids hidden proxy effects
  in measurements but may require host-level routing in restricted networks.
- TLS certificate verification is enabled by default. Client certificates and
  custom CA bundles are not currently configurable.
- Redirects are not followed by the endpoint probe or by benchmark requests; a
  redirecting endpoint may produce non-2xx errors.
- No telemetry is sent anywhere except the configured inference endpoint and,
  optionally, the configured Prometheus URL for read-only queries.

## Endpoint trust

The benchmark is a client, not a sandbox. Point it only at endpoints you trust.
A malicious endpoint can return arbitrarily large or malformed responses, slow
streams, or error messages. The client applies:

- total request timeouts;
- bounded error-body reads (64 KiB);
- bounded successful non-streaming bodies (8 MiB);
- bounded `/metrics` reads (2 MiB);
- no retries after a stream starts;
- strict SSE/JSON parsing.

These are robustness limits, not a security boundary.

## Filesystem

- Run directories are created under the chosen output path with normal process
  permissions. Artifacts are written atomically where practical.
- Report paths are user-selected; the tool does not restrict writes to a sandbox.
- Do not run the benchmark as a privileged user unnecessarily.

## Telemetry commands

`nvidia-smi` is executed with fixed argument lists; no shell is used. Topology
output is truncated. Prometheus URLs and queries are sent over HTTP(S) without
credentials unless embedded in the URL (which is discouraged and redacted in
reports).

## Supply chain

- Dependencies are declared with bounded ranges in `pyproject.toml`.
- Development uses a uv-managed environment and CI installs from the project
  metadata.
- A lock file is not committed in this initial version; the `uv` environment
  resolves versions at install time. Pin or lock dependencies in your own
  deployment if required.
- CI runs lint, type checking, tests, build, and a demo smoke test. It does not
  pull Docker images or download models.

## Known limitations

- No API-key storage or rotation; the tool consumes an environment-provided
  token.
- No mutual TLS, custom CA bundle, or custom header configuration.
- No authentication for generated reports; they are local files.
- No redaction of arbitrary hostnames, model names, or user-supplied metadata;
  treat artifacts as sensitive operational data.
- No hardened multi-tenant server. The mock server is a test double and must not
  be exposed to untrusted networks.
- No sandboxing of the endpoint or subprocess environment.
- Software isolation is not physical isolation; this tool does not provide
  either.

## Reporting a vulnerability

Do not open a public issue with exploit details. Contact the repository
maintainers through the private security channel used by the collection. Include
the affected version (`inference-benchmark version`), a minimal reproduction,
impact, and whether secrets or prompt data could be exposed.

See [SECURITY.md](../SECURITY.md) for supported versions and scope.