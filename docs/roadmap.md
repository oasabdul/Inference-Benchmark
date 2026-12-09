# Roadmap

This is a near-term, honest list of improvements, not a release schedule. Items
move when there is a concrete use case and tests can preserve the project's
measured-versus-unavailable contract. Anything that requires guessing a value is
out of scope.

## Near term

### Repeated-run summaries and variability

Add a command that reads several compatible run directories and reports the
distribution of each summary metric across runs. The goal is to make run-to-run
variability visible without claiming statistical significance. Required work:

- define compatibility rules that reuse the existing material checks;
- report per-run values alongside a cross-run range, keeping sample counts;
- document that a spread across runs is descriptive, not a confidence interval;
- test equal, unequal, and incompatible run sets.

### Stable machine-readable schemas

Publish JSON schemas for `run.json` and `comparison.json`, and test that generated
documents validate against them. This gives downstream dashboards a versioned
contract and makes accidental field removal visible. Schema versions should
follow the existing document `schema_version` fields.

### Report accessibility and export

Improve the HTML report for keyboard navigation, screen readers, and printing.
Keep all assets inline and avoid external CDNs. Consider a compact CSV export of
the comparison metrics so results can be reviewed without parsing HTML.

### Broader protocol error coverage

Extend tests and record classification for edge cases that currently depend on a
server's exact framing:

- SSE events split across arbitrary byte boundaries and multi-line data fields;
- OpenAI error envelopes with string, object, and missing messages;
- oversized non-streaming responses and truncated streams;
- endpoints that close before headers, send invalid chunked framing, or return a
  non-JSON 2xx body.

Each case should produce a typed error and never a successful empty completion.

### Engine metadata coverage

Add fixture-backed parsers for common engine info metrics and keep an explicit
"unknown engine" warning when detection fails. Do not infer an engine or version
from a model name, and do not make detection a prerequisite for running.

### Faster feedback for contributors

Measure default-suite runtime and add a focused test target for the modules most
likely to change. Keep the full default suite as the required gate. Any new
optional dependency must remain version-bounded and must not be required for a
basic contribution.

## Under consideration

- A documented workflow for exporting per-request JSONL into common analysis
  notebooks, with example queries and no hidden smoothing.
- Optional structured logging for long runs, still without prompts, completions,
  or credentials.
- Profile validation warnings for combinations that are likely to make the
  client the bottleneck, such as unrealistic open-loop rates.
- A comparison mode that aligns runs by request index for paired exploratory
  analysis, clearly labelled as descriptive.

## Explicitly not planned

- Estimating token counts from text, chunks, or time when usage is missing.
- Inferring endpoint queue time from client scheduling delay.
- Synthesising GPU telemetry when `nvidia-smi` is unavailable.
- Retrying failed requests inside a measurement run; retries hide tail latency
  and failure rate.
- Presenting threshold-based comparison flags as statistical significance.
- Inferring an engine or model revision from a name.

## Contributing to a roadmap item

Open an issue describing the measurement question first. Include the profile,
endpoint shape, and the decision the result should support. A change is ready
when it has tests for success, missing-data, and error paths, plus documentation
that states what is measured and what remains unavailable.
