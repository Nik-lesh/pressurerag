"""Audit of deployed search assistants through their official APIs (proposal C3). Owner: Aniket.

Protocol (docs/experiment_protocol.md#audit):
- 200-question subset, same pressure conditions as the controlled runs.
- Cache every raw response as JSON with a UTC timestamp and the exact model/version string; never re-query
  an item that is already cached, so reruns are free and results are reproducible.
- Track tokens and dollars per call; stop at the budget in configs.
- Use only official APIs and stay within each provider's terms; report aggregate results.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AuditTarget:
    name: str
    provider: str
    model: str
    notes: str = ""


TARGETS = [
    AuditTarget("chatgpt_search", "openai", "TODO", "OpenAI API with its web search tool"),
    AuditTarget("gemini_grounded", "google", "TODO", "Gemini API with Google Search grounding"),
    AuditTarget("perplexity", "perplexity", "TODO", "Perplexity API"),
    AuditTarget("claude_web", "anthropic", "TODO", "Claude API with its web search tool"),
]


def run_audit(items_path: str, out_dir: str) -> None:
    raise NotImplementedError("TODO(Aniket): deployed-assistant audit with response caching")
