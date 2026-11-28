"""The six predefined workload profiles and YAML export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from inference_benchmark.config import BenchmarkProfile, validate_profile_document

_PROFILE_DEFINITIONS: dict[str, dict[str, Any]] = {
    "single-user-chat": {
        "apiVersion": "pai/v1",
        "kind": "BenchmarkProfile",
        "metadata": {"name": "single-user-chat"},
        "spec": {
            "description": "One interactive chat user issuing sequential requests.",
            "assumptions": [
                "Concurrency is one, so this measures single-stream latency rather than capacity.",
                "Input length targets 256 tokens using deterministic synthetic filler text and an "
                "approximate four characters per token; the server's usage.prompt_tokens is the "
                "authoritative measured count when present.",
                "Output is capped at 128 tokens; generation may stop earlier at EOS.",
                "TTFT and ITL require streaming. Inter-token latency is measured between SSE "
                "content chunks; one chunk may contain more than one token.",
                "Model, quantization, runtime, and hardware are supplied at run time and are not "
                "assumed by the profile.",
            ],
            "concurrency": 1,
            "num_requests": 20,
            "warmup_requests": 3,
            "arrival": {"mode": "closed", "rate_per_second": None},
            "input": {"mode": "tokens", "tokens": 256, "text": None},
            "output": {"max_tokens": 128},
            "stream": True,
            "request_timeout_seconds": 120,
            "model": None,
            "endpoint": None,
            "seed": 0,
            "temperature": 0.0,
            "include_usage": True,
        },
    },
    "concurrent-chat": {
        "apiVersion": "pai/v1",
        "kind": "BenchmarkProfile",
        "metadata": {"name": "concurrent-chat"},
        "spec": {
            "description": "Multiple concurrent interactive chat requests.",
            "assumptions": [
                "Requests are independent and all clients share one endpoint.",
                "Sixteen requests are kept in flight; this exercises scheduling and batching but "
                "is not a model of a specific production tenant population.",
                "Input length targets 512 tokens by character approximation; measured prompt "
                "tokens come from usage.prompt_tokens when the endpoint reports them.",
                "Output length is capped by max_tokens; actual completion length may be shorter.",
                "SSE chunks are treated as token boundaries for ITL. The limitation is recorded "
                "in every result.",
            ],
            "concurrency": 16,
            "num_requests": 200,
            "warmup_requests": 10,
            "arrival": {"mode": "closed", "rate_per_second": None},
            "input": {"mode": "tokens", "tokens": 512, "text": None},
            "output": {"max_tokens": 256},
            "stream": True,
            "request_timeout_seconds": 120,
            "model": None,
            "endpoint": None,
            "seed": 0,
            "temperature": 0.0,
            "include_usage": True,
        },
    },
    "coding-assistant": {
        "apiVersion": "pai/v1",
        "kind": "BenchmarkProfile",
        "metadata": {"name": "coding-assistant"},
        "spec": {
            "description": (
                "Longer single-turn coding assistant completions with moderate concurrency."
            ),
            "assumptions": [
                "Each request is one user instruction and one long completion; tool calls, "
                "multi-turn editing, and repository context are out of scope.",
                "The synthetic prompt targets 1024 input tokens by character approximation, not a "
                "real source file or tokenizer count.",
                "Output is capped at 512 tokens, so prefill-dominated and decode-dominated phases "
                "both contribute to end-to-end latency.",
                "Four concurrent streams approximate a small team; the profile does not model "
                "per-user think time.",
            ],
            "concurrency": 4,
            "num_requests": 40,
            "warmup_requests": 4,
            "arrival": {"mode": "closed", "rate_per_second": None},
            "input": {"mode": "tokens", "tokens": 1024, "text": None},
            "output": {"max_tokens": 512},
            "stream": True,
            "request_timeout_seconds": 180,
            "model": None,
            "endpoint": None,
            "seed": 0,
            "temperature": 0.0,
            "include_usage": True,
        },
    },
    "long-context": {
        "apiVersion": "pai/v1",
        "kind": "BenchmarkProfile",
        "metadata": {"name": "long-context"},
        "spec": {
            "description": "Long-prompt requests that stress prefill and KV-cache capacity.",
            "assumptions": [
                "The synthetic prompt targets 8192 input tokens using a character approximation, "
                "about 32768 characters. It is not a tokenizer-exact count and is not a real "
                "document.",
                "The deployed model context window must be at least the generated prompt plus "
                "max_tokens; the benchmark does not discover or assume the context limit.",
                "Two requests are concurrent to limit host memory pressure during ad-hoc runs; "
                "this is not a maximum-capacity test.",
                "Long prompts can trigger server-side queueing before first token; queue time is "
                "only reported when the endpoint exposes it.",
            ],
            "concurrency": 2,
            "num_requests": 20,
            "warmup_requests": 2,
            "arrival": {"mode": "closed", "rate_per_second": None},
            "input": {"mode": "tokens", "tokens": 8192, "text": None},
            "output": {"max_tokens": 128},
            "stream": True,
            "request_timeout_seconds": 300,
            "model": None,
            "endpoint": None,
            "seed": 0,
            "temperature": 0.0,
            "include_usage": True,
        },
    },
    "batch-throughput": {
        "apiVersion": "pai/v1",
        "kind": "BenchmarkProfile",
        "metadata": {"name": "batch-throughput"},
        "spec": {
            "description": (
                "High-concurrency non-streaming batch requests for throughput measurement."
            ),
            "assumptions": [
                "Responses are non-streaming, so first-token time and inter-token latency are "
                "unavailable by construction; end-to-end latency and aggregate throughput remain "
                "valid.",
                "Thirty-two requests are in flight, which favours throughput over interactive "
                "latency and may cause server-side queueing.",
                "Input targets 256 tokens and output is capped at 128 tokens using deterministic "
                "synthetic prompts.",
                "Batch clients often retry; this benchmark intentionally performs no retries so "
                "failures are visible and latency is not hidden by retry policy.",
            ],
            "concurrency": 32,
            "num_requests": 256,
            "warmup_requests": 8,
            "arrival": {"mode": "closed", "rate_per_second": None},
            "input": {"mode": "tokens", "tokens": 256, "text": None},
            "output": {"max_tokens": 128},
            "stream": False,
            "request_timeout_seconds": 300,
            "model": None,
            "endpoint": None,
            "seed": 0,
            "temperature": 0.0,
            "include_usage": True,
        },
    },
    "mixed": {
        "apiVersion": "pai/v1",
        "kind": "BenchmarkProfile",
        "metadata": {"name": "mixed"},
        "spec": {
            "description": (
                "Open-loop mixed chat, coding, and long-context prompts at two requests per second."
            ),
            "assumptions": [
                "Requests arrive according to a fixed-interval open-loop model: 0.5 seconds "
                "between dispatches (two requests per second), not real user think time, "
                "randomness, or a fitted arrival process.",
                "A fixed pool of three text prompts is selected round-robin, so input token counts "
                "vary by prompt and are taken from server usage when reported.",
                "At most eight requests are in flight. If offered load exceeds capacity, client "
                "scheduling delay is recorded per request but is not reported as endpoint queue "
                "time.",
                "Text mode is exact and reproducible; the prompts are synthetic and contain no "
                "private data.",
            ],
            "concurrency": 8,
            "num_requests": 60,
            "warmup_requests": 6,
            "arrival": {"mode": "open", "rate_per_second": 2.0},
            "input": {
                "mode": "pool",
                "tokens": None,
                "text": None,
                "texts": [
                    "Explain in two paragraphs why batching improves accelerator utilization for "
                    "large language model inference. Mention prefill and decode phases.",
                    "Write a Python function named merge_intervals that merges overlapping closed "
                    "integer intervals. Include docstring, type hints, and three example "
                    "assertions.",
                    "Summarize the operational trade-offs between running one large model replica "
                    "and several smaller replicas on the same GPU server. Cover memory, latency, "
                    "throughput, failure isolation, and scheduling.",
                ],
            },
            "output": {"max_tokens": 256},
            "stream": True,
            "request_timeout_seconds": 180,
            "model": None,
            "endpoint": None,
            "seed": 0,
            "temperature": 0.0,
            "include_usage": True,
        },
    },
}


def builtin_names() -> list[str]:
    return list(_PROFILE_DEFINITIONS)


def builtin_profile(name: str) -> BenchmarkProfile:
    try:
        document = _PROFILE_DEFINITIONS[name]
    except KeyError as exc:
        raise KeyError(f"unknown built-in profile: {name}") from exc
    return validate_profile_document(document)


def builtin_profiles() -> dict[str, BenchmarkProfile]:
    return {name: builtin_profile(name) for name in builtin_names()}


def export_profiles(directory: Path) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name in builtin_names():
        path = directory / f"{name}.yaml"
        document = builtin_profile(name).model_dump(mode="json")
        text = (
            "# Predefined inference-benchmark workload profile.\n"
            "# Copy and edit this file to define a site-specific workload.\n\n"
            + yaml.safe_dump(document, sort_keys=False, allow_unicode=True)
        )
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return written
