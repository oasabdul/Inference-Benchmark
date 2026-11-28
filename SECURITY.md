# Security Policy

## Supported versions

| Version | Supported |
|---|---|
| 0.1.x | yes |
| < 0.1 | no |

## Reporting a vulnerability

Do not open a public issue containing exploit details, credentials, prompt data,
or customer information. Contact the maintainers through the private security
channel used by the private AI infrastructure collection. Include:

- `inference-benchmark version`;
- operating system and Python version;
- a minimal reproduction;
- impact assessment;
- whether API keys, prompts, completions, or report contents could be exposed.

Acknowledgement targets are best-effort for this pre-1.0 project.

## Scope

This repository is a benchmarking client and report generator. It is not an
inference server, gateway, isolation boundary, or security scanner.

Security-relevant properties:

- API keys come from environment variables and are never logged or persisted.
- Endpoint userinfo is rejected; credential-looking URL/query values are
  redacted in artifacts and commands.
- Request records do not store prompt or completion text; they store prompt
  hashes and timing/usage data.
- Text-mode prompts are configuration and are stored in `run.json` for exact
  reproducibility. Users must not put secrets in profile text.
- HTML reports are self-contained and load no external resources.
- Response bodies are bounded for error and success paths; SSE/JSON parsing is
  strict.
- The benchmark performs no retries, which also prevents hidden repeated load.
- The bundled mock server is a test double and is not hardened for untrusted
  networks.

## Known limitations

- No mutual TLS, custom CA bundle, custom headers, or client certificate support.
- No API-key storage, rotation, or secret manager integration.
- No authentication or encryption for generated report files.
- No sandboxing of the endpoint or subprocess environment.
- Hardware identifiers, hostnames, model names, and endpoint paths may appear in
  reports; treat artifacts as sensitive operational data.
- Software isolation is not physical isolation. This tool provides neither.

## Dependency and supply-chain notes

- Dependencies have bounded ranges. A uv lock file is generated for development
  reproducibility where committed.
- CI installs from project metadata and runs lint, type checks, tests, build, and
  a demo smoke test.
- CI does not pull Docker images or download models.

## Secure deployment guidance

- Run as an unprivileged user.
- Inject API keys through the process environment or a secrets manager.
- Restrict outbound network access to intended inference and Prometheus
  endpoints.
- Store run directories with appropriate filesystem permissions and retention.
- Do not expose the mock server outside a test environment.
- Validate TLS certificates; do not disable verification globally.

See [docs/security.md](docs/security.md) for the detailed threat model and
limitations.