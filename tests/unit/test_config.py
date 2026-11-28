from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from tests.support import profile_document

from inference_benchmark.config import (
    BenchmarkProfile,
    apply_model_metadata,
    config_hash,
    load_profile,
    load_profile_file,
    resolve_profile,
    validate_endpoint,
    validate_profile_document,
)
from inference_benchmark.errors import ConfigError
from inference_benchmark.profiles import builtin_names, builtin_profile

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_all_builtin_profiles_validate() -> None:
    for name in builtin_names():
        profile = builtin_profile(name)
        assert profile.metadata.name == name
        assert profile.spec.assumptions
        assert profile.apiVersion == "pai/v1"
        assert profile.kind == "BenchmarkProfile"


@pytest.mark.parametrize("name", builtin_names())
def test_root_profile_yaml_matches_builtin(name: str) -> None:
    path = REPO_ROOT / "profiles" / f"{name}.yaml"
    assert path.exists()
    from_file = load_profile_file(path)
    assert from_file.model_dump(mode="json") == builtin_profile(name).model_dump(mode="json")


def test_profile_by_builtin_name() -> None:
    loaded = load_profile("concurrent-chat")
    assert loaded.source == "builtin:concurrent-chat"
    assert loaded.profile.spec.concurrency == 16


def test_missing_profile_is_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_profile(tmp_path / "missing.yaml")


def test_unknown_key_rejected() -> None:
    document = profile_document()
    document["spec"]["mystery"] = True
    with pytest.raises(ConfigError, match="mystery"):
        validate_profile_document(document)


def test_unknown_top_level_key_rejected() -> None:
    document = profile_document()
    document["extra"] = {}
    with pytest.raises(ConfigError, match="extra"):
        validate_profile_document(document)


def test_invalid_api_version() -> None:
    document = profile_document()
    document["apiVersion"] = "pai/v2"
    with pytest.raises(ConfigError):
        validate_profile_document(document)


def test_closed_arrival_rejects_rate() -> None:
    with pytest.raises(ConfigError, match="rate_per_second"):
        validate_profile_document(
            profile_document(arrival={"mode": "closed", "rate_per_second": 2.0})
        )


def test_open_arrival_requires_rate() -> None:
    with pytest.raises(ConfigError, match="rate_per_second"):
        validate_profile_document(profile_document(arrival={"mode": "open"}))


def test_open_arrival_rejects_zero_rate() -> None:
    with pytest.raises(ConfigError, match="rate_per_second"):
        validate_profile_document(profile_document(arrival={"mode": "open", "rate_per_second": 0}))


def test_tokens_mode_requires_tokens() -> None:
    with pytest.raises(ConfigError, match="tokens"):
        validate_profile_document(
            profile_document(input={"mode": "tokens", "tokens": None, "text": None, "texts": None})
        )


def test_text_mode_requires_text() -> None:
    with pytest.raises(ConfigError, match="text"):
        validate_profile_document(
            profile_document(input={"mode": "text", "text": None, "tokens": None, "texts": None})
        )


def test_pool_mode_requires_texts() -> None:
    with pytest.raises(ConfigError, match="texts"):
        validate_profile_document(
            profile_document(input={"mode": "pool", "texts": [], "tokens": None, "text": None})
        )


def test_token_mode_rejects_extra_text() -> None:
    with pytest.raises(ConfigError, match="text"):
        validate_profile_document(
            profile_document(input={"mode": "tokens", "tokens": 10, "text": "extra", "texts": None})
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("concurrency", 0),
        ("num_requests", 0),
        ("warmup_requests", -1),
        ("request_timeout_seconds", 0),
        ("temperature", 2.5),
    ],
)
def test_numeric_bounds(field: str, value: float) -> None:
    with pytest.raises(ConfigError):
        validate_profile_document(profile_document(**{field: value}))


def test_output_max_tokens_positive() -> None:
    with pytest.raises(ConfigError):
        validate_profile_document(profile_document(output={"max_tokens": 0}))


def test_profile_name_pattern() -> None:
    document = profile_document()
    document["metadata"]["name"] = "Not Valid"
    with pytest.raises(ConfigError, match="name"):
        validate_profile_document(document)


def test_endpoint_rejects_credentials() -> None:
    document = profile_document(endpoint="http://user:pass@example.test/v1")
    with pytest.raises(ConfigError, match="credentials"):
        validate_profile_document(document)


def test_endpoint_rejects_non_http() -> None:
    document = profile_document(endpoint="ftp://example.test")
    with pytest.raises(ConfigError, match="http"):
        validate_profile_document(document)


def test_endpoint_rejects_secret_query() -> None:
    with pytest.raises(ValueError, match="credential-looking"):
        validate_endpoint("https://example.test/v1?api_key=secret")
    with pytest.raises(ValueError, match="credential-looking"):
        validate_endpoint("https://example.test/v1?token=secret")


def test_endpoint_rejects_invalid_port() -> None:
    with pytest.raises(ValueError, match="invalid host or port"):
        validate_endpoint("http://example.test:not-a-port/v1")


def test_endpoint_normalizes_path_and_preserves_safe_query() -> None:
    assert (
        validate_endpoint("https://example.test/openai/v1/?api-version=2026-01-01")
        == "https://example.test/openai/v1?api-version=2026-01-01"
    )
    assert validate_endpoint("http://example.test/") == "http://example.test"


def test_environment_interpolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    document = profile_document(
        endpoint="${OPENAI_BASE_URL}",
        model="${PAI_MODEL_ID:-fallback-model}",
    )
    path = tmp_path / "profile.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://env.example.test:9000")
    loaded = load_profile(path)
    assert loaded.profile.spec.endpoint == "http://env.example.test:9000"
    assert loaded.profile.spec.model == "fallback-model"
    monkeypatch.setenv("PAI_MODEL_ID", "env-model")
    loaded = load_profile(path)
    assert loaded.profile.spec.model == "env-model"


def test_missing_environment_variable(tmp_path: Path) -> None:
    document = profile_document(endpoint="${DEFINITELY_NOT_SET_12345}")
    path = tmp_path / "profile.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    with pytest.raises(ConfigError, match="DEFINITELY_NOT_SET_12345"):
        load_profile(path)


def test_interpolation_does_not_apply_to_builtin() -> None:
    loaded = load_profile("single-user-chat")
    assert "${" not in loaded.profile.spec.description


def test_invalid_yaml(tmp_path: Path) -> None:
    path = tmp_path / "broken.yaml"
    path.write_text("apiVersion: [", encoding="utf-8")
    with pytest.raises(ConfigError, match="YAML"):
        load_profile(path)


def test_resolve_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    profile = validate_profile_document(
        profile_document(endpoint="http://profile.test:8000", model="profile-model")
    )
    monkeypatch.setenv("OPENAI_BASE_URL", "http://env.test:8000")
    monkeypatch.setenv("PAI_MODEL_ID", "env-model")
    resolved = resolve_profile(profile, endpoint="http://cli.test:8000", model="cli-model")
    assert resolved.spec.endpoint == "http://cli.test:8000"
    assert resolved.spec.model == "cli-model"
    resolved = resolve_profile(profile, endpoint=None, model=None)
    assert resolved.spec.endpoint == "http://env.test:8000"
    assert resolved.spec.model == "env-model"


def test_resolve_uses_profile_when_env_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("PAI_MODEL_ID", raising=False)
    profile = validate_profile_document(
        profile_document(endpoint="http://profile.test:8000", model="profile-model")
    )
    resolved = resolve_profile(profile)
    assert resolved.spec.endpoint == "http://profile.test:8000"
    assert resolved.spec.model == "profile-model"


def test_resolve_requires_endpoint_and_model() -> None:
    profile = validate_profile_document(profile_document(endpoint=None, model=None))
    with pytest.raises(ConfigError, match="endpoint"):
        resolve_profile(profile)
    with pytest.raises(ConfigError, match="model"):
        resolve_profile(profile, endpoint="http://example.test")


def test_resolve_rejects_blank_model() -> None:
    profile = validate_profile_document(profile_document(endpoint="http://example.test", model="m"))
    with pytest.raises(ConfigError, match="model"):
        resolve_profile(profile, model="   ")


def test_config_hash_deterministic_and_sensitive() -> None:
    profile = validate_profile_document(profile_document(endpoint="http://a.test", model="m"))
    same = BenchmarkProfile.model_validate(profile.model_dump(mode="python"))
    changed = validate_profile_document(
        profile_document(endpoint="http://a.test", model="m", seed=8)
    )
    assert config_hash(profile) == config_hash(same)
    assert config_hash(profile) != config_hash(changed)


def test_apply_model_metadata() -> None:
    profile = validate_profile_document(profile_document())
    updated = apply_model_metadata(
        profile, revision="rev-1", quantization="fp8", context_length=16384
    )
    assert updated.spec.model_metadata.revision == "rev-1"
    assert updated.spec.model_metadata.quantization == "fp8"
    assert updated.spec.model_metadata.context_length == 16384
    assert profile.spec.model_metadata.revision is None
