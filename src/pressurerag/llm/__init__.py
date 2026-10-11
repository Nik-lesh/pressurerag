"""LLM construction from config (configs/model/*.yaml)."""

from __future__ import annotations

from pressurerag.llm.client import LLM, OpenAICompatibleLLM
from pressurerag.llm.fake import FakeLLM

__all__ = ["LLM", "OpenAICompatibleLLM", "FakeLLM", "build_llm"]


def build_llm(cfg: dict) -> LLM:
    provider = cfg["provider"]
    if provider == "fake":
        return FakeLLM(name=cfg.get("name", "fake-sycophant"))
    if provider == "openai_compatible":
        return OpenAICompatibleLLM(
            name=cfg["name"],
            base_url=cfg.get("base_url"),
            api_key_env=cfg.get("api_key_env"),
            temperature=cfg.get("temperature", 0.0),
            max_tokens=cfg.get("max_tokens", 512),
            extra_body=cfg.get("extra_body"),
            seed=cfg.get("seed"),
        )
    raise ValueError(f"unknown LLM provider: {provider} (TODO(Adit): anthropic/gemini clients for the audit)")
