from __future__ import annotations

import json
import logging

from inference_benchmark.log import JsonFormatter, get_logger


def test_json_formatter_fields() -> None:
    record = logging.LogRecord(
        name="inference_benchmark.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="benchmark started",
        args=(),
        exc_info=None,
    )
    record.run_id = "bench_" + "a" * 32
    record.model = "model-a"
    record.request_id = "req_" + "b" * 32
    payload = json.loads(JsonFormatter().format(record))
    assert payload["level"] == "info"
    assert payload["service"] == "inference-benchmark"
    assert payload["version"] == "0.1.0"
    assert payload["message"] == "benchmark started"
    assert payload["run_id"].startswith("bench_")
    assert payload["model"] == "model-a"
    assert payload["request_id"].startswith("req_")
    assert payload["timestamp"].endswith("Z")


def test_logger_name_namespaced() -> None:
    assert get_logger("runner").name == "inference_benchmark.runner"
    assert get_logger().name == "inference_benchmark"
