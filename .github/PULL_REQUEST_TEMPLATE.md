# Pull request

## Summary

<!-- What changed, and why? Keep it to a few sentences. -->

## Related issue

<!-- Link an issue, or write "None". -->

## Type of change

- [ ] Bug fix
- [ ] New feature
- [ ] Measurement, statistics, or reporting change
- [ ] Documentation
- [ ] Packaging, CI, or tooling

## Checklist

- [ ] I added or updated tests for behaviour changes, including unavailable and
      missing-data paths.
- [ ] I ran `uv run ruff check .`, `uv run ruff format --check .`, and
      `uv run mypy src`.
- [ ] I ran `uv run pytest -m "not integration and not gpu" -q`.
- [ ] I ran the offline demo if the runner, reports, comparison, profiles, or
      mock server changed.
- [ ] I updated documentation for configuration, CLI, metric, or report changes.
- [ ] I added a `CHANGELOG.md` entry under `Unreleased` for code or test changes.
- [ ] No credentials, private prompts, or completion content are included.

## Measurement honesty

<!--
Describe any effect on measured values, labels, sample-size handling, or
comparison rules. State explicitly whether the change introduces an estimate.
Write "No measurement change" when not applicable.
-->

## Test evidence

<!-- Paste the relevant commands and results. Loose timing bounds only. -->
