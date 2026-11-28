# Development

## Setup

```bash
cd private-ai-infra/inference-benchmark
uv venv
uv pip install -e '.[dev]'
```

`.[dev]` installs pytest, pytest-asyncio, respx, ruff, mypy, types-PyYAML, and
psutil. The package uses a `src/` layout and Hatchling.

## Layout

```text
src/inference_benchmark/
  cli.py              Typer commands
  config.py           Pydantic profile schema and loading
  profiles.py         Six built-ins and YAML export
  runner.py           Orchestration
  loadgen.py          Async executors and loops
  sse.py              SSE parser
  usage.py            Usage extraction
  summary.py          Summaries
  stats.py            Percentiles and sample status
  telemetry.py        GPU/host sampling and engine detection
  prometheus.py       Optional snapshots
  manifest.py         Reproducibility manifest
  reports/
    artifacts.py      Run directory persistence
    html_report.py    Template rendering
    svg.py            Inline SVG charts
    compare.py        Compatibility and regression logic
    template.html     Run report
    comparison.html   Comparison report
  mock_server.py      Offline mock
  demo.py             Two-run demo
tests/
  unit/               Unit tests plus in-process mock executor tests
  integration/        In-process E2E (runs by default) and external marked tests
  gpu/                Real GPU tests, marked and skipped by default
examples/
  mock_server.py      Wrapper
  demo.sh             Offline demo
profiles/             Editable copies of the six built-ins
docs/
```

## Make targets

```bash
make install      # uv venv + dev install
make lint         # ruff check
make format       # ruff format
make typecheck    # mypy src
make test         # pytest -m "not integration and not gpu"
make test-all     # pytest (may require hardware/services)
make demo         # examples/demo.sh
make build        # uv build
make validate     # validate all six built-in profiles
make clean
```

## Style

- Ruff line length 100, Python 3.11 target, import sorting, bugbear, pyupgrade,
  and simplify rules.
- Mypy over `src` with `check_untyped_defs`, no implicit optional, and missing
  imports ignored.
- Use timezone-aware UTC timestamps with a trailing `Z`.
- Never store or log prompts, completions, keys, or authorization headers.
- Keep measured/derived/estimated labels explicit in new fields and reports.

## Adding a workload profile

1. Add an entry to `_PROFILE_DEFINITIONS` in `src/inference_benchmark/profiles.py`
   with complete assumptions.
2. Run `inference-benchmark profiles --export profiles` to refresh YAML copies.
3. Run the profile YAML equality test.
4. Validate with `inference-benchmark validate --config profiles/<name>.yaml`.
5. Update `docs/profiles.md` and the README table.
6. Add tests for any new schema combination.

Token-mode prompts remain approximate. Do not claim exact token counts without
a tokenizer, and do not add one implicitly.

## Adding a metric

1. Compute it in the per-request record or summary with explicit units.
2. Add sample count and sample status if it is a distribution.
3. Label measured vs derived.
4. Add it to CSV/HTML and, if comparable, to the comparison metric list with a
   direction and sample-size guard.
5. Add tests for empty, missing, and small-sample cases.

## Adding an engine detector

Extend `parse_engine_metrics` with a specific metric prefix or an info metric.
Do not infer an engine from model names. Do not guess versions. Add a fixture
test and a warning path for unknown engines.

## Report templates

Templates live inside the package so wheels include them. Keep all CSS/JS/SVG
inline and avoid external URLs. Use Jinja autoescaping; pass trusted SVG through
the `safe` filter only after constructing it with escaped labels.

The HTML throughput chart is derived from measured tokens and must remain
labelled as such. The aggregate value is the exact total over the window.

## Testing changes

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest -m "not integration and not gpu" -q
./examples/demo.sh
```

The mock server runs in-process, on ephemeral loopback ports. Tests must remain
deterministic and must not download models, pull images, or require a GPU.

## Release process (local)

1. Update `VERSION`, `pyproject.toml`, `CHANGELOG.md`, and
   `src/inference_benchmark/__init__.py` together.
2. Run lint, type check, default tests, and the demo.
3. Build and inspect the wheel (`uv build`).
4. Commit. Do not create a remote or push from this repository.
5. Create the local tag `v0.1.0` when authorised by the collection release
   process.

## Git

Use the configured repository identity. Do not modify global Git config. Do not
touch other collection repositories. This project was initialized on `main` with
one initial commit after verification.