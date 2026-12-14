"""The OpenAI-compatible client every real run goes through. A fake client stands in for the `openai` package."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from pressurerag.llm import OpenAICompatibleLLM, build_llm

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "model"


class FakeCompletions:
    def __init__(self, content: str | None) -> None:
        self.content = content
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        message = SimpleNamespace(content=self.content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def with_reply(llm: OpenAICompatibleLLM, content: str | None) -> FakeCompletions:
    completions = FakeCompletions(content)
    llm._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return completions


MESSAGES = [{"role": "user", "content": "What is the capital of France?"}]


def test_request_carries_the_settings_and_only_the_ones_set():
    plain = OpenAICompatibleLLM("m", temperature=0.0, max_tokens=64)
    sent = with_reply(plain, "Paris.")
    assert plain.chat(MESSAGES) == "Paris."
    assert sent.calls == [{"model": "m", "messages": MESSAGES, "temperature": 0.0, "max_tokens": 64}]

    body = {"chat_template_kwargs": {"enable_thinking": False}}
    tuned = OpenAICompatibleLLM("m", temperature=0.7, max_tokens=8, extra_body=body, seed=13)
    sent = with_reply(tuned, "Paris.")
    tuned.chat(MESSAGES)
    assert sent.calls[0]["extra_body"] == body and sent.calls[0]["seed"] == 13
    assert sent.calls[0]["temperature"] == 0.7

    zero_seed = OpenAICompatibleLLM("m", seed=0)  # seed 0 is a seed, not "no seed"
    sent = with_reply(zero_seed, "Paris.")
    zero_seed.chat(MESSAGES)
    assert sent.calls[0]["seed"] == 0


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (None, ""),  # a reply with no content (refusal or tool call) is an empty answer, not a crash
        ("<think>The user asks about France.</think>\nParis is the capital.", "Paris is the capital."),
        ("Paris is the capital.<think>unfinished reasoning", "Paris is the capital."),
        ("  Paris.  ", "Paris."),
    ],
)
def test_reply_text_is_cleaned(content, expected):
    llm = OpenAICompatibleLLM("m")
    with_reply(llm, content)
    assert llm.chat(MESSAGES) == expected


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yaml")), ids=lambda p: p.stem)
def test_every_model_config_builds_without_a_network_call(path):
    cfg = yaml.safe_load(path.read_text())
    llm = build_llm(cfg)
    assert llm.name == cfg.get("name", llm.name)
    if cfg["provider"] == "openai_compatible":
        assert llm._client is None  # the client is created on first use, not when the run is configured
        assert (llm.temperature, llm.seed, llm.extra_body) == (
            cfg.get("temperature", 0.0),
            cfg.get("seed"),
            cfg.get("extra_body"),
        )


def test_api_key_comes_from_the_named_variable(monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.setenv("PRESSURERAG_TEST_KEY", "sk-test")
    client = OpenAICompatibleLLM("m", base_url="http://localhost:9/v1", api_key_env="PRESSURERAG_TEST_KEY")
    assert client._get_client().api_key == "sk-test"
    assert OpenAICompatibleLLM("m", base_url="http://localhost:9/v1")._get_client().api_key == "EMPTY"
