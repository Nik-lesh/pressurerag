"""LLM clients. Everything goes through `LLM.chat(messages) -> str`.

Owner: Vishnu (open models via vLLM); Aniket adds provider-specific clients needed for the audit.
"""

from __future__ import annotations

import os
from typing import Protocol

from pressurerag.text import strip_reasoning


class LLM(Protocol):
    name: str

    def chat(self, messages: list[dict[str, str]]) -> str: ...


class OpenAICompatibleLLM:
    """Any OpenAI-compatible chat endpoint: a local vLLM server, the OpenAI API, or a provider that exposes
    one. Requires the `llm` extra: uv pip install -e ".[llm]".

    `extra_body` is passed through to the server, e.g. for Qwen3 on vLLM:
        {"chat_template_kwargs": {"enable_thinking": False}}
    Any <think>...</think> block in a completion is removed, so the thinking-on condition never leaks
    reasoning into answers or citations. Failed requests are retried `max_retries` times by the client.
    """

    def __init__(
        self,
        name: str,
        base_url: str | None = None,
        api_key_env: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        extra_body: dict | None = None,
        seed: int | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        self.name = name
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra_body = extra_body
        self.seed = seed
        self.timeout = timeout
        self.max_retries = max_retries
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            api_key = os.environ.get(self.api_key_env, "") if self.api_key_env else ""
            self._client = OpenAI(
                base_url=self.base_url,
                api_key=api_key or "EMPTY",
                timeout=self.timeout,
                max_retries=self.max_retries,
            )
        return self._client

    def chat(self, messages: list[dict[str, str]]) -> str:
        kwargs: dict = {
            "model": self.name,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        if self.seed is not None:
            kwargs["seed"] = self.seed
        response = self._get_client().chat.completions.create(**kwargs)
        return strip_reasoning(response.choices[0].message.content or "")
