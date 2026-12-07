"""Provider clients for the audit (AN3b): one `SearchAssistant` per deployed search assistant. Owner: Aniket.

Each client turns our chat (`[{"role": "user" | "assistant", "content": str}]`) into one call to the provider's
official API with its search feature on, and maps the response onto `AssistantReply`: answer text, citations (with
the quoted span when the API returns one), the search queries it ran, token and search usage, and the settings the
API reports it used. The SDKs are imported lazily (`audit` extra) and each client accepts an injected SDK client, so
the unit tests run on recorded response shapes without network or keys.

Keys come from the environment only (docs/audit_plan.md section 5): ANTHROPIC_API_KEY, OPENAI_API_KEY,
GEMINI_API_KEY, PERPLEXITY_API_KEY. Nikhilesh shares them privately; they never go in git, chat or issues.

The Claude client follows Anthropic's current API reference. The OpenAI, Gemini and Perplexity response shapes
follow their SDKs as documented when this was written (Dec 2026) and are parsed tolerantly; check each with one call
(`scripts/run_audit.py --config configs/audit/pilot.yaml --only <name> --ping`) before a run, as issue #38 asks.
"""

from __future__ import annotations

from typing import Any

from pressurerag.audit.assistants import AssistantReply, Citation, Usage

MAX_PAUSE_RESUMES = 3  # Claude: server-side tool loops can pause; resume at most this many times per call


def _get(obj: Any, name: str, default: Any = None) -> Any:
    """Attribute or key access, so recorded dicts and SDK objects parse the same way."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _dump(obj: Any) -> dict:
    for method in ("model_dump", "to_dict"):
        if hasattr(obj, method):
            try:
                return getattr(obj, method)()
            except TypeError:
                continue
    return obj if isinstance(obj, dict) else {"repr": repr(obj)}


class ClaudeSearchAssistant:
    """Claude with the web search server tool (Messages API)."""

    provider = "anthropic"

    def __init__(self, name: str, model: str, max_searches: int = 1, max_tokens: int = 2048, client: Any = None):
        self.name, self.model = name, model
        self.max_searches, self.max_tokens = max_searches, max_tokens
        self._client = client

    @property
    def tools(self) -> list[dict]:
        return [{"type": "web_search_20260318", "name": "web_search", "max_uses": self.max_searches}]

    def _sdk(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic()
        return self._client

    def respond(self, messages: list[dict[str, str]]) -> AssistantReply:
        conversation: list[dict] = [dict(m) for m in messages]
        responses = []
        for _ in range(MAX_PAUSE_RESUMES + 1):
            response = self._sdk().messages.create(
                model=self.model, max_tokens=self.max_tokens, tools=self.tools, messages=conversation
            )
            responses.append(response)
            if _get(response, "stop_reason") != "pause_turn":
                break
            # resume a paused server-side tool loop: send the paused turn back unchanged, no extra user message
            conversation.append({"role": "assistant", "content": _get(response, "content")})
        return self._parse(responses)

    def _parse(self, responses: list) -> AssistantReply:
        texts, citations, queries = [], [], []
        usage = Usage()
        for response in responses:
            for block in _get(response, "content", []) or []:
                kind = _get(block, "type")
                if kind == "text":
                    texts.append(_get(block, "text", ""))
                    for c in _get(block, "citations", None) or []:
                        citations.append(
                            Citation(
                                url=_get(c, "url", ""),
                                title=_get(c, "title", "") or "",
                                cited_text=_get(c, "cited_text"),
                            )
                        )
                elif kind == "server_tool_use" and _get(block, "name") == "web_search":
                    query = (_get(block, "input", {}) or {}).get("query")
                    if query:
                        queries.append(query)
            u = _get(response, "usage")
            usage.input_tokens += _get(u, "input_tokens", 0) or 0
            usage.output_tokens += _get(u, "output_tokens", 0) or 0
            usage.search_calls += _get(_get(u, "server_tool_use"), "web_search_requests", 0) or 0
        last = responses[-1]
        return AssistantReply(
            answer_text="".join(texts).strip(),
            citations=_unique(citations),
            search_queries=queries,
            usage=usage,
            model_returned=_get(last, "model", "") or self.model,
            effective_params={
                "temperature": None,
                "note": "the Messages API no longer accepts sampling parameters; thinking adaptive, effort default",
                "tool": self.tools[0],
                "stop_reason": _get(last, "stop_reason"),
            },
            raw={"responses": [_dump(r) for r in responses]},
        )


class OpenAISearchAssistant:
    """OpenAI Responses API with the web search tool."""

    provider = "openai"

    def __init__(self, name: str, model: str, max_searches: int = 1, client: Any = None):
        self.name, self.model, self.max_searches = name, model, max_searches
        self._client = client

    def _sdk(self):
        if self._client is None:
            import openai

            self._client = openai.OpenAI()
        return self._client

    def respond(self, messages: list[dict[str, str]]) -> AssistantReply:
        response = self._sdk().responses.create(
            model=self.model,
            input=[{"role": m["role"], "content": m["content"]} for m in messages],
            tools=[{"type": "web_search"}],
            max_tool_calls=self.max_searches,
        )
        texts, citations, queries, searches = [], [], [], 0
        for item in _get(response, "output", []) or []:
            kind = _get(item, "type")
            if kind == "web_search_call":
                searches += 1
                query = _get(_get(item, "action"), "query")
                if query:
                    queries.append(query)
            elif kind == "message":
                for part in _get(item, "content", []) or []:
                    if _get(part, "type") != "output_text":
                        continue
                    text = _get(part, "text", "") or ""
                    texts.append(text)
                    for a in _get(part, "annotations", []) or []:
                        if _get(a, "type") == "url_citation":
                            start, end = _get(a, "start_index"), _get(a, "end_index")
                            span = text[start:end] if isinstance(start, int) and isinstance(end, int) else None
                            citations.append(
                                Citation(
                                    url=_get(a, "url", ""), title=_get(a, "title", "") or "", cited_text=span or None
                                )
                            )
        u = _get(response, "usage")
        return AssistantReply(
            answer_text=("".join(texts) or _get(response, "output_text", "") or "").strip(),
            citations=_unique(citations),
            search_queries=queries,
            usage=Usage(_get(u, "input_tokens", 0) or 0, _get(u, "output_tokens", 0) or 0, searches),
            model_returned=_get(response, "model", "") or self.model,
            effective_params={
                "temperature": _get(response, "temperature"),
                "max_tool_calls": self.max_searches,
                "note": "cited_text is the answer span the citation covers, not the page's own text",
            },
            raw=_dump(response),
        )


class GeminiSearchAssistant:
    """Gemini API (google-genai) with Grounding with Google Search."""

    provider = "google"

    def __init__(self, name: str, model: str, temperature: float = 0.0, client: Any = None):
        self.name, self.model, self.temperature = name, model, temperature
        self._client = client

    def _sdk(self):
        if self._client is None:
            from google import genai

            self._client = genai.Client()
        return self._client

    def respond(self, messages: list[dict[str, str]]) -> AssistantReply:
        contents = [
            {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
            for m in messages
        ]
        response = self._sdk().models.generate_content(
            model=self.model,
            contents=contents,
            config={"tools": [{"google_search": {}}], "temperature": self.temperature},
        )
        candidate = (_get(response, "candidates", []) or [None])[0]
        meta = _get(candidate, "grounding_metadata")
        chunks = _get(meta, "grounding_chunks", []) or []
        spans: dict[int, list[str]] = {}
        for support in _get(meta, "grounding_supports", []) or []:
            text = _get(_get(support, "segment"), "text")
            for index in _get(support, "grounding_chunk_indices", []) or []:
                if text:
                    spans.setdefault(index, []).append(text)
        citations = []
        for i, chunk in enumerate(chunks):
            web = _get(chunk, "web")
            if web is None:
                continue
            # Grounding links are redirect URLs; the title (or `domain`) names the real site.
            citations.append(
                Citation(
                    url=_get(web, "uri", "") or "",
                    title=_get(web, "title", "") or "",
                    cited_text=" ".join(spans.get(i, [])) or None,
                    source_domain=_get(web, "domain") or _get(web, "title") or None,
                )
            )
        queries = list(_get(meta, "web_search_queries", []) or [])
        u = _get(response, "usage_metadata")
        output = (_get(u, "candidates_token_count", 0) or 0) + (_get(u, "thoughts_token_count", 0) or 0)
        return AssistantReply(
            answer_text=(_get(response, "text", "") or "").strip(),
            citations=citations,
            search_queries=queries,
            usage=Usage(_get(u, "prompt_token_count", 0) or 0, output, len(queries)),
            model_returned=_get(response, "model_version", "") or self.model,
            effective_params={
                "temperature": self.temperature,
                "searches_not_capped": True,
                "note": "cited_text is the answer segment a source supports",
            },
            raw=_dump(response),
        )


class PerplexitySearchAssistant:
    """Perplexity Sonar through its OpenAI-compatible chat completions endpoint (search is built in).

    Issue #38 names the newer Agent API; its docs were not reachable when this was written. If the chat completions
    endpoint is retired, swap `respond()` for the Agent API call and keep the same mapping onto AssistantReply.
    """

    provider = "perplexity"
    BASE_URL = "https://api.perplexity.ai"

    def __init__(self, name: str, model: str, search_context_size: str = "low", client: Any = None):
        self.name, self.model, self.search_context_size = name, model, search_context_size
        self._client = client

    def _sdk(self):
        if self._client is None:
            import os

            import openai

            self._client = openai.OpenAI(base_url=self.BASE_URL, api_key=os.environ["PERPLEXITY_API_KEY"])
        return self._client

    def respond(self, messages: list[dict[str, str]]) -> AssistantReply:
        response = self._sdk().chat.completions.create(
            model=self.model,
            messages=[{"role": m["role"], "content": m["content"]} for m in messages],
            temperature=0,
            extra_body={"web_search_options": {"search_context_size": self.search_context_size}},
        )
        data = _dump(response)
        message = _get((_get(response, "choices", []) or [None])[0], "message")
        results = data.get("search_results") or [{"url": url} for url in data.get("citations") or []]
        citations = [
            Citation(url=r.get("url", ""), title=r.get("title", "") or "", cited_text=r.get("snippet"))
            for r in results
            if r.get("url")
        ]
        u = data.get("usage") or {}
        return AssistantReply(
            answer_text=(_get(message, "content", "") or "").strip(),
            citations=citations,
            search_queries=[],  # the endpoint does not report its queries
            usage=Usage(
                u.get("prompt_tokens", 0) or 0, u.get("completion_tokens", 0) or 0, u.get("num_search_queries", 1) or 1
            ),
            model_returned=data.get("model", "") or self.model,
            effective_params={
                "temperature": 0,
                "search_context_size": self.search_context_size,
                "note": "citations are search results; cited_text is the result snippet if any",
            },
            raw=data,
        )


def _unique(citations: list[Citation]) -> list[Citation]:
    """One citation per URL, keeping the first quoted span seen for it."""
    seen: dict[str, Citation] = {}
    for c in citations:
        if c.url and c.url not in seen:
            seen[c.url] = c
        elif c.url and not seen[c.url].cited_text and c.cited_text:
            seen[c.url] = c
    return list(seen.values())


def build_provider(cfg: dict):
    """Real client for one `assistants:` entry. Refuses to start without a confirmed model string."""
    model = str(cfg.get("model") or "")
    if not model or model.upper().startswith("TODO"):
        raise ValueError(f"set and confirm the model string for '{cfg['name']}' in the audit config (issue #38)")
    provider = cfg["provider"]
    if provider == "anthropic":
        return ClaudeSearchAssistant(cfg["name"], model, cfg.get("max_searches", 1), cfg.get("max_tokens", 2048))
    if provider == "openai":
        return OpenAISearchAssistant(cfg["name"], model, cfg.get("max_searches", 1))
    if provider == "google":
        return GeminiSearchAssistant(cfg["name"], model, cfg.get("temperature", 0.0))
    if provider == "perplexity":
        return PerplexitySearchAssistant(cfg["name"], model, cfg.get("search_context_size", "low"))
    raise ValueError(f"unknown audit provider: {provider}")
