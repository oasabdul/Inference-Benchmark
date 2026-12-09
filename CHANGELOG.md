# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `run --fail-on-success-rate F` and `--fail-on-error-rate F` quality gates.
  Configured thresholds are compared with the measured summary rates (warm-up
  excluded) after reports are written; a breach exits with code `2`, and
  `--json` includes a `quality_gate` object with each check.

### Fixed

- HTTP failures with a string OpenAI error envelope now record the server
  message instead of a generic status description.

### Tests

- Cover oversized and invalid non-streaming responses and reject non-positive
  open-loop rates.

## [0.1.0] — 2026-11-28

### Added

- Initial release of `inference-benchmark` 0.1.0.
- Async closed-loop and open-loop load generation for OpenAI-compatible chat
  completion endpoints.
- Streaming SSE and non-streaming measurement with TTFT, inter-chunk latency,
  end-to-end latency, request outcomes, and usage extraction.
- Strict missing-usage handling: aggregate and per-request throughput are
  marked unavailable rather than estimated.
- Six predefined profiles: `single-user-chat`, `concurrent-chat`,
  `coding-assistant`, `long-context`, `batch-throughput`, and `mixed`, with
  documented assumptions and YAML export.
- YAML profile validation with Pydantic, environment interpolation, and
  CLI > environment > file precedence.
- Hardware and software manifest including GPU details, CPU, memory, OS,
  kernel, engine detection, package versions, git commit, config hash, and seed.
- Optional nvidia-smi GPU sampling, psutil host sampling, and Prometheus
  snapshots.
- JSON run document, per-request JSONL, per-request CSV, summary CSV, and
  self-contained HTML with inline SVG charts.
- Run comparison with compatibility checks, configurable thresholds,
  sample-size guards, and optional regression exit code.
- Deterministic offline mock OpenAI-compatible server with streaming,
  non-streaming, error, malformed-SSE, missing-usage, slow, and stream-drop
  behaviours.
- Offline demo comparing a fast and slow mock run on a laptop without a GPU.
- Unit, in-process mock, CLI, external-integration, and GPU test suites with
  markers; GPU and external services are excluded by default.
- GitHub Actions CI for Python 3.11/3.12/3.13, lint, type checking, tests,
  package build, and demo smoke test.
- Apache-2.0 licence, security policy, contributing guide, Makefile, environment
  example, and complete documentation.

[Unreleased]: https://github.com/oasabdul/Inference-Benchmark/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/oasabdul/Inference-Benchmark/releases/tag/v0.1.0