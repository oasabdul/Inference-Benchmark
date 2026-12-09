# Contributing

Thank you for improving `inference-benchmark`. Contributions must preserve the
repository's honesty guarantees: measured values are measured, missing usage
stays unavailable, and estimates are never presented as measurements.

## Development setup

```bash
uv venv
uv pip install -e '.[dev]'
uv run ruff check .
uv run mypy src
uv run pytest -m "not integration and not gpu" -q
./examples/demo.sh
```

Python 3.11+ is required. The default tests use an in-process mock server and
need no GPU, model download, Docker image, or external service.

## Pre-commit hooks

The optional [pre-commit](https://pre-commit.com/) configuration runs Ruff lint
fixes and formatting on staged Python files, matching the corresponding CI
steps:

```bash
uvx pre-commit install
uvx pre-commit run --all-files
```

The hooks do not run mypy or the test suite, so still run the full quality gate
below before opening a pull request.

## Before opening a pull request

- Add or update tests for behaviour changes, including missing/unavailable
  paths.
- Run Ruff, mypy, and the default test command.
- Run the demo if you touched the runner, reports, comparison, profiles, or
  mock server.
- Update documentation when configuration, CLI behaviour, metrics, or report
  fields change.
- Update `CHANGELOG.md` under `Unreleased`.
- Keep new dependencies justified and version-bounded.
- Do not add a tokenizer dependency implicitly or fabricate token counts.
- Do not add external CDN resources to HTML reports.

## Style

- Ruff with line length 100, Python 3.11, and the configured import/bugbear/
  pyupgrade/simplify rules.
- Mypy over `src`.
- Timezone-aware UTC timestamps with trailing `Z`.
- British spelling in documentation where natural (`licence`), matching the
  collection.
- Keep functions small and errors typed.

## Security

- Never commit keys, tokens, prompts from private data, or completion content.
- Never log prompts, completions, authorization headers, or API keys.
- Redact credential-looking URL/query values.
- Treat the endpoint as untrusted input when parsing.
- Report vulnerabilities privately; see [SECURITY.md](SECURITY.md).

## Tests

Mark tests that need external endpoints with `@pytest.mark.integration`. Mark
tests that need real NVIDIA hardware with `@pytest.mark.gpu`. Both are excluded
by default and must document prerequisites.

GPU and external tests must never be required for a basic contribution.

## Profiles and metrics

- Every built-in profile documents assumptions.
- Token-mode prompts are approximate input construction; report measured usage
  only from the server.
- Aggregate and per-request throughput remain distinct.
- Percentiles include sample status and never imply statistical significance.
- Queue time is unavailable unless an endpoint exposes it.

## Commits

- One logical change per commit.
- Reference the issue or motivation in the message.
- Do not modify global Git configuration, create remotes, or push from this
  checkout during routine development.
- Do not touch other repositories in the collection.

## Licence

By contributing, you agree that your contribution is licensed under the Apache
License 2.0, as described in [LICENSE](LICENSE).