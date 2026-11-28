#!/usr/bin/env bash
# Offline demo: two deterministic mock runs, JSON/CSV/HTML reports, and a comparison.
# Requires no GPU, model download, Docker image, or external service.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

OUTPUT="${1:-examples/demo-output}"

if command -v uv >/dev/null 2>&1; then
  uv run inference-benchmark demo --output "$OUTPUT"
else
  python -m inference_benchmark demo --output "$OUTPUT"
fi

echo
echo "Demo artifacts:"
find "$OUTPUT" -maxdepth 4 -type f \( -name 'run.json' -o -name 'report.html' -o -name 'requests.csv' -o -name 'summary.csv' -o -name 'comparison.json' -o -name 'comparison.html' \) | sort