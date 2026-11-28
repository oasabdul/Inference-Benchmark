"""Typed errors used by the benchmark CLI and library."""

from __future__ import annotations


class BenchmarkError(Exception):
    """Base class for expected benchmark failures."""


class ConfigError(BenchmarkError):
    """A profile, option, or run document is invalid."""


class EndpointUnavailableError(BenchmarkError):
    """The target endpoint could not be reached before the run started."""


class BenchmarkFailedError(BenchmarkError):
    """The benchmark completed but produced no successful measured request."""


class ReportError(BenchmarkError):
    """A report could not be read or written."""


class SSEError(BenchmarkError):
    """A Server-Sent Events stream was malformed."""


class RemoteStreamError(BenchmarkError):
    """The endpoint reported an error inside an otherwise healthy stream."""
