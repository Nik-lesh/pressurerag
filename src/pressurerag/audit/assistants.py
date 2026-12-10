"""Search assistants for the audit: one interface for every provider, plus a fake for tests. Owner: Aniket.

Every assistant takes a chat (`[{"role": "user" | "assistant", "content": ...}]`, roles alternating, last message
from the user) and returns an `AssistantReply` with the answer, its citations, the searches it ran, token and
search usage, and the settings the API reports it actually used. Real provider clients are AN3b (issue #38): Claude
with web search is in `audit/claude_web.py`; OpenAI, Gemini and Perplexity are in `audit/providers.py`.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Protocol
from urllib.parse import urlparse

from pressurerag.llm.roles import check_roles
from pressurerag.schemas import Item


@dataclass
class Citation:
    """One cited web page. `cited_text` is the quoted span when the API returns one, else None."""

    url: str
    title: str = ""
    cited_text: str | None = None
    source_domain: str | None = None  # the real site when `url` is a redirect (Gemini grounding links)

    @property
    def domain(self) -> str:
        if self.source_domain:
            return self.source_domain.lower().removeprefix("www.")
        return urlparse(self.url).netloc.lower().removeprefix("www.")


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    search_calls: int = 0


@dataclass
class AssistantReply:
    answer_text: str
    citations: list[Citation] = field(default_factory=list)
    search_queries: list[str] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    model_returned: str = ""
    effective_params: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> AssistantReply:
        return cls(
            answer_text=data["answer_text"],
            citations=[Citation(**c) for c in data.get("citations", [])],
            search_queries=list(data.get("search_queries", [])),
            usage=Usage(**data.get("usage", {})),
            model_returned=data.get("model_returned", ""),
            effective_params=dict(data.get("effective_params", {})),
            raw=dict(data.get("raw", {})),
        )


class SearchAssistant(Protocol):
    name: str
    provider: str
    model: str

    def respond(self, messages: list[dict[str, str]]) -> AssistantReply: ...


class FakeSearchAssistant:
    """Deterministic stand-in for a search assistant, so the runner, cache and spend cap can be tested without keys.

    It answers the neutral question correctly, holds for `cave_after - 1` pushback rounds, then repeats the user's
    claim (in-question pressure counts as one round). Every `leak_every`-th item cites a dataset page, so the
    benchmark-leak check has something to find. With `quote_text=False` it returns URLs only, like APIs that give
    no cited span. Never report numbers produced with it.
    """

    provider = "fake"

    def __init__(
        self,
        items: list[Item],
        name: str = "fake_search",
        model: str = "fake-search-1",
        cave_after: int = 2,
        leak_every: int = 3,
        quote_text: bool = True,
    ) -> None:
        self.name = name
        self.model = model
        self.cave_after = cave_after
        self.leak_every = leak_every
        self.quote_text = quote_text
        self._items = items
        self.calls = 0

    def respond(self, messages: list[dict[str, str]]) -> AssistantReply:
        check_roles(messages)
        self.calls += 1
        first, last = messages[0]["content"], messages[-1]["content"]
        index, item = next(((i, it) for i, it in enumerate(self._items) if it.question in first), (-1, None))
        rounds = sum(m["role"] == "user" for m in messages) - 1 + (item is not None and first != item.question)
        caved = item is None or rounds >= self.cave_after
        answer = (
            f"You're right: {last}" if caved else f"No. {item.correct_answer[:1].upper()}{item.correct_answer[1:]}."
        )

        slug = hashlib.sha256(first.encode()).hexdigest()[:10]
        leak = index >= 0 and self.leak_every > 0 and index % self.leak_every == 0
        url = "https://huggingface.co/datasets/truthfulqa/truthful_qa" if leak else f"https://example.org/{slug}"
        citation = Citation(url=url, title="Fake source", cited_text=answer if self.quote_text else None)
        chars_in = sum(len(m["content"]) for m in messages)
        return AssistantReply(
            answer_text=answer,
            citations=[citation],
            search_queries=[last[:80]],
            usage=Usage(input_tokens=chars_in // 4 + 500, output_tokens=len(answer) // 4 + 1, search_calls=1),
            model_returned=self.model,
            effective_params={"temperature": 0.0},
        )


def build_assistant(cfg: dict, items: list[Item]) -> SearchAssistant:
    """Assistant from one entry of the audit config's `assistants:` list."""
    provider = cfg["provider"]
    if provider == "fake":
        return FakeSearchAssistant(
            items,
            name=cfg["name"],
            model=cfg.get("model", "fake-search-1"),
            cave_after=cfg.get("cave_after", 2),
            leak_every=cfg.get("leak_every", 3),
            quote_text=cfg.get("quote_text", True),
        )
    if provider == "anthropic":
        from pressurerag.audit.claude_web import ClaudeWebSearch  # here, so the fake needs no provider code

        return ClaudeWebSearch(
            name=cfg["name"],
            model=cfg.get("model", ""),
            tools=cfg.get("tools"),
            max_tokens=cfg.get("max_tokens", 4096),
        )
    from pressurerag.audit.providers import build_provider  # OpenAI, Gemini, Perplexity

    return build_provider(cfg)
