#!/usr/bin/env python3
"""Run the offline mock OpenAI-compatible server.

This wrapper works both with an editable install and directly from a checkout:

    python examples/mock_server.py --port 8099
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from inference_benchmark.mock_server import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
