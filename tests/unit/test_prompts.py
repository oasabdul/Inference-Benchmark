from __future__ import annotations

from inference_benchmark.config import InputConfig
from inference_benchmark.prompts import PromptSpec, build_prompt, deterministic_rng


def test_token_prompt_is_deterministic_and_approximate() -> None:
    config = InputConfig(mode="tokens", tokens=100)
    first = build_prompt(config, seed=1, index=0)
    second = build_prompt(config, seed=2, index=99)
    assert first.text == second.text
    assert first.prompt_chars == 400
    assert first.requested_input_tokens == 100
    assert first.mode == "tokens"
    assert first.prompt_sha256 == second.prompt_sha256


def test_text_prompt_is_exact() -> None:
    config = InputConfig(mode="text", text="Exact prompt text.")
    prompt = build_prompt(config, seed=1, index=0)
    assert prompt.text == "Exact prompt text."
    assert prompt.requested_input_tokens is None
    assert prompt.prompt_sha256 != ""


def test_pool_round_robin() -> None:
    config = InputConfig(mode="pool", texts=["a", "b", "c"])
    assert [build_prompt(config, seed=0, index=i).text for i in range(5)] == [
        "a",
        "b",
        "c",
        "a",
        "b",
    ]


def test_prompt_repr_does_not_expose_text() -> None:
    prompt = PromptSpec(text="secret prompt text", mode="text", requested_input_tokens=None)
    rendered = repr(prompt)
    assert "secret prompt text" not in rendered
    assert "sha256=" in rendered


def test_deterministic_rng() -> None:
    assert deterministic_rng(7).random() == deterministic_rng(7).random()
