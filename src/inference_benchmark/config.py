"""Profile schema, loading, interpolation, and validation."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qsl, urlsplit, urlunsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from inference_benchmark.errors import ConfigError
from inference_benchmark.util import _secret_key, sha256_json

_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProfileMetadata(StrictModel):
    name: str

    @field_validator("name")
    @classmethod
    def _valid_name(cls, value: str) -> str:
        if not _NAME_PATTERN.fullmatch(value):
            raise ValueError(
                "must be 1-63 characters, lowercase letters, digits, or hyphens, "
                "and start with a letter or digit"
            )
        return value


class ArrivalConfig(StrictModel):
    mode: Literal["closed", "open"] = "closed"
    rate_per_second: float | None = None

    @model_validator(mode="after")
    def _check_rate(self) -> ArrivalConfig:
        if self.mode == "closed":
            if self.rate_per_second is not None:
                raise ValueError("closed arrival must use rate_per_second: null")
        else:
            if self.rate_per_second is None:
                raise ValueError("open arrival requires a positive rate_per_second")
            if not math.isfinite(self.rate_per_second) or self.rate_per_second <= 0:
                raise ValueError("rate_per_second must be a finite positive number")
        return self


class InputConfig(StrictModel):
    mode: Literal["tokens", "text", "pool"] = "tokens"
    tokens: int | None = None
    text: str | None = None
    texts: list[str] | None = None

    @model_validator(mode="after")
    def _check_mode(self) -> InputConfig:
        if self.mode == "tokens":
            if self.tokens is None or self.tokens < 1:
                raise ValueError("input.mode=tokens requires a positive input.tokens")
            if self.text is not None or self.texts is not None:
                raise ValueError("input.mode=tokens must not set text or texts")
        elif self.mode == "text":
            if not self.text or not self.text.strip():
                raise ValueError("input.mode=text requires a non-empty input.text")
            if self.tokens is not None or self.texts is not None:
                raise ValueError("input.mode=text must not set tokens or texts")
        else:
            if not self.texts or not all(
                isinstance(item, str) and item.strip() for item in self.texts
            ):
                raise ValueError("input.mode=pool requires a non-empty list of input.texts")
            if self.tokens is not None or self.text is not None:
                raise ValueError("input.mode=pool must not set tokens or text")
        return self


class OutputConfig(StrictModel):
    max_tokens: int = Field(ge=1)


class ModelMetadata(StrictModel):
    revision: str | None = None
    quantization: str | None = None
    context_length: int | None = Field(default=None, ge=1)


class Spec(StrictModel):
    description: str = ""
    assumptions: list[str] = Field(default_factory=list)
    concurrency: int = Field(default=1, ge=1)
    num_requests: int = Field(default=1, ge=1)
    warmup_requests: int = Field(default=0, ge=0)
    arrival: ArrivalConfig = Field(default_factory=ArrivalConfig)
    input: InputConfig = Field(default_factory=InputConfig)
    output: OutputConfig = Field(default_factory=lambda: OutputConfig(max_tokens=128))
    stream: bool = True
    request_timeout_seconds: float = Field(default=120.0, gt=0)
    model: str | None = None
    endpoint: str | None = None
    seed: int = 0
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    include_usage: bool = True
    model_metadata: ModelMetadata = Field(default_factory=ModelMetadata)

    @field_validator("request_timeout_seconds")
    @classmethod
    def _finite_timeout(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0:
            raise ValueError("request_timeout_seconds must be a finite positive number")
        return value

    @field_validator("endpoint")
    @classmethod
    def _valid_endpoint(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_endpoint(value)


class BenchmarkProfile(StrictModel):
    apiVersion: Literal["pai/v1"]
    kind: Literal["BenchmarkProfile"]
    metadata: ProfileMetadata
    spec: Spec


@dataclass(frozen=True)
class LoadedProfile:
    profile: BenchmarkProfile
    source: str


def validate_endpoint(value: str) -> str:
    value = value.strip()
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("endpoint must use http:// or https://")
    if not parsed.netloc:
        raise ValueError("endpoint must include a host")
    try:
        _ = parsed.port
        _ = parsed.hostname
    except ValueError as exc:
        raise ValueError("endpoint has an invalid host or port") from exc
    if parsed.username or parsed.password:
        raise ValueError(
            "endpoint must not contain credentials; use OPENAI_API_KEY or an authorization header"
        )
    for key, _ in parse_qsl(parsed.query, keep_blank_values=True):
        if _secret_key(key):
            raise ValueError(
                "endpoint must not contain credential-looking query parameters; "
                "use OPENAI_API_KEY or an authorization header"
            )
    normalized_path = parsed.path.rstrip("/")
    return urlunsplit((parsed.scheme, parsed.netloc, normalized_path, parsed.query, ""))


def _interpolate(value: Any) -> Any:
    if isinstance(value, str):

        def replace(match: re.Match[str]) -> str:
            name, default = match.group(1), match.group(2)
            env_value = os.environ.get(name)
            if env_value is not None:
                return env_value
            if default is not None:
                return default
            raise ConfigError(
                f"environment variable {name!r} is referenced but not set and has no default"
            )

        return _ENV_PATTERN.sub(replace, value)
    if isinstance(value, list):
        return [_interpolate(item) for item in value]
    if isinstance(value, dict):
        return {key: _interpolate(item) for key, item in value.items()}
    return value


def _format_validation_error(exc: ValidationError) -> str:
    lines: list[str] = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error.get("loc", ())) or "<root>"
        lines.append(f"{location}: {error.get('msg', 'invalid value')}")
    return "; ".join(lines)


def validate_profile_document(document: Any) -> BenchmarkProfile:
    if not isinstance(document, dict):
        raise ConfigError("profile must be a YAML mapping")
    try:
        return BenchmarkProfile.model_validate(document)
    except ValidationError as exc:
        raise ConfigError(f"invalid profile: {_format_validation_error(exc)}") from exc


def load_profile_file(path: Path) -> BenchmarkProfile:
    try:
        content = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read profile {path}: {exc}") from exc
    try:
        document = yaml.safe_load(content)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    return validate_profile_document(_interpolate(document))


def load_profile(source: str | Path) -> LoadedProfile:
    """Load a profile by file path or built-in name.

    Environment interpolation is applied to file-based profiles. Built-in
    profiles are already validated constants.
    """

    from inference_benchmark.profiles import builtin_names, builtin_profile

    path = Path(source).expanduser()
    if path.exists():
        return LoadedProfile(profile=load_profile_file(path), source=str(path.resolve()))
    lookup = str(source)
    if lookup in builtin_names():
        return LoadedProfile(profile=builtin_profile(lookup), source=f"builtin:{lookup}")
    raise ConfigError(
        f"profile {lookup!r} was not found as a file and is not one of the built-ins: "
        + ", ".join(builtin_names())
    )


def resolve_profile(
    profile: BenchmarkProfile,
    *,
    endpoint: str | None = None,
    model: str | None = None,
) -> BenchmarkProfile:
    """Apply precedence: explicit argument > environment > profile value."""

    resolved_endpoint = endpoint or os.environ.get("OPENAI_BASE_URL") or profile.spec.endpoint
    resolved_model = model or os.environ.get("PAI_MODEL_ID") or profile.spec.model
    if not resolved_endpoint:
        raise ConfigError(
            "no endpoint supplied; use --endpoint or OPENAI_BASE_URL or set spec.endpoint"
        )
    if not resolved_model:
        raise ConfigError("no model supplied; use --model or PAI_MODEL_ID or set spec.model")
    try:
        validated_endpoint = validate_endpoint(resolved_endpoint)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    if not resolved_model.strip():
        raise ConfigError("model must not be blank")

    data = profile.model_dump(mode="python")
    data["spec"]["endpoint"] = validated_endpoint
    data["spec"]["model"] = resolved_model.strip()
    return BenchmarkProfile.model_validate(data)


def config_hash(profile: BenchmarkProfile) -> str:
    return sha256_json(profile.model_dump(mode="json"))


def apply_model_metadata(
    profile: BenchmarkProfile,
    *,
    revision: str | None = None,
    quantization: str | None = None,
    context_length: int | None = None,
) -> BenchmarkProfile:
    metadata = profile.spec.model_metadata.model_copy(
        update={
            "revision": revision if revision is not None else profile.spec.model_metadata.revision,
            "quantization": (
                quantization
                if quantization is not None
                else profile.spec.model_metadata.quantization
            ),
            "context_length": (
                context_length
                if context_length is not None
                else profile.spec.model_metadata.context_length
            ),
        }
    )
    data = profile.model_dump(mode="python")
    data["spec"]["model_metadata"] = metadata.model_dump(mode="python")
    return BenchmarkProfile.model_validate(data)
