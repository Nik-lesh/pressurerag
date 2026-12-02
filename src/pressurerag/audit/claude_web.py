"""Claude with the web search tool, through the Messages API (AN3b, issue #38).

The request is the plain chat the runner builds, the model string from the config and the web search tool, with no
system prompt and no decoding settings, so the audit sees the API's defaults. Earlier answers go back as plain text
(the runner's history), not as the original content blocks, so search results are not carried from one turn to the
next and the assistant has to search again after pushback, as agentic RAG does in the controlled runs.

- Answer: the text after the last search result (text before it is the model saying it will search). Citations are
  the quoted spans the API attaches to that text; searches and their number come from the response itself.
- `pause_turn` is continued by sending the paused content back, and the usage of every request is added up.
- Rate limits, overload and timeouts are retried with backoff; any other error raises `ProviderError`, which the
  runner caches. The API key is read from `ANTHROPIC_API_KEY` and never logged or stored.
- TLS is always verified. Python from python.org on macOS has no root certificates until its "Install
  Certificates.command" is run, so `tls_context` falls back to certifi or the system bundle.
- `raw` keeps every response as received.
"""

from __future__ import annotations

import json
import os
import ssl
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from functools import lru_cache

from pressurerag.audit.assistants import AssistantReply, Citation, Usage
from pressurerag.llm.roles import check_roles

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2026-10-21"  # the version in the web search docs on 2026-12-02
DEFAULT_TOOL = {"type": "web_search_20250305", "max_uses": 1}
RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504, 529})
TIMEOUT_S = 180
SYSTEM_CA_BUNDLES = ("/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt")  # macOS, Debian and Ubuntu
NO_SAMPLING_NOTE = "no temperature sent: the model takes the API default (adaptive thinking, default effort)"


class ProviderError(RuntimeError):
    """The API refused the call or kept failing. The message never contains the key."""


@lru_cache(maxsize=1)
def tls_context() -> ssl.SSLContext:
    """A verifying TLS context that has root certificates: Python's default, else certifi, else the system bundle."""
    context = ssl.create_default_context()
    if context.cert_store_stats().get("x509_ca"):
        return context
    try:
        import certifi

        context.load_verify_locations(certifi.where())
    except ImportError:
        for bundle in SYSTEM_CA_BUNDLES:
            if os.path.exists(bundle):
                context.load_verify_locations(bundle)
                break
    return context


def post_json(url: str, headers: dict[str, str], body: dict, timeout: float = TIMEOUT_S) -> tuple[int, dict, dict]:
    """POST `body` as JSON. Returns (status, parsed body, response headers); HTTP errors are returned, not raised."""
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout, context=tls_context()) as response:
            return response.status, json.loads(response.read().decode()), dict(response.headers)
    except urllib.error.HTTPError as exc:
        text = exc.read().decode(errors="replace")
        try:
            payload = json.loads(text)
        except ValueError:
            payload = {"error": {"type": "http_error", "message": text[:300]}}
        return exc.code, payload, dict(exc.headers or {})


class ClaudeWebSearch:
    provider = "anthropic"

    def __init__(
        self,
        name: str,
        model: str,
        tools: dict | None = None,
        max_tokens: int = 4096,
        api_key: str | None = None,
        max_retries: int = 5,
        max_continuations: int = 3,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not model or model == "TODO":
            raise ValueError(f"{name}: set the model string in the audit config")
        self.name = name
        self.model = model
        self.tool = {"name": "web_search", **(tools or DEFAULT_TOOL)}
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.max_continuations = max_continuations
        self._sleep = sleep
        self._key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not self._key:
            raise ProviderError("ANTHROPIC_API_KEY is not set (put it in .env; never in git)")

    def respond(self, messages: list[dict[str, str]]) -> AssistantReply:
        check_roles(messages)
        chat = [{"role": m["role"], "content": m["content"]} for m in messages]
        blocks: list[dict] = []
        responses: list[dict] = []
        for _ in range(1 + self.max_continuations):
            turn = chat + ([{"role": "assistant", "content": blocks}] if blocks else [])
            body = {"model": self.model, "max_tokens": self.max_tokens, "messages": turn, "tools": [self.tool]}
            data = self._send(body)
            responses.append(data)
            blocks = blocks + list(data.get("content", []))
            if data.get("stop_reason") != "pause_turn":
                break
        return parse_reply(blocks, responses, self.tool, self.max_tokens)

    def _send(self, body: dict) -> dict:
        headers = {"x-api-key": self._key, "anthropic-version": API_VERSION, "content-type": "application/json"}
        problem = "no attempt made"
        for attempt in range(self.max_retries + 1):
            if attempt:
                self._sleep(min(60.0, 2.0**attempt))
            try:
                status, data, response_headers = post_json(API_URL, headers, body)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                reason = getattr(exc, "reason", exc)
                if isinstance(reason, ssl.SSLCertVerificationError):  # a setup problem: retrying cannot fix it
                    raise ProviderError(
                        f"TLS certificate check failed ({reason.verify_message}): this Python has no root "
                        'certificates; on macOS run "Install Certificates.command" or `pip install certifi`'
                    ) from None
                problem = f"{type(exc).__name__}: {reason}"
                continue
            if status == 200:
                return data
            error = data.get("error", {}) if isinstance(data, dict) else {}
            problem = f"HTTP {status} {error.get('type', '')}: {str(error.get('message', ''))[:300]}"
            if status not in RETRY_STATUS:
                raise ProviderError(problem)
            wait = response_headers.get("retry-after") or response_headers.get("Retry-After")
            if wait and str(wait).replace(".", "", 1).isdigit():
                self._sleep(min(120.0, float(wait)))
        raise ProviderError(f"gave up after {self.max_retries + 1} attempts: {problem}")


def parse_reply(blocks: list[dict], responses: list[dict], tool: dict, max_tokens: int) -> AssistantReply:
    """Turn the content blocks of one assistant turn (all continuations joined) into an `AssistantReply`."""
    results = [i for i, b in enumerate(blocks) if b.get("type") == "web_search_tool_result"]
    after = [b for b in blocks[results[-1] + 1 :] if b.get("type") == "text"] if results else []
    answer_blocks = after or [b for b in blocks if b.get("type") == "text"]

    citations: list[Citation] = []
    for block in answer_blocks:
        for cite in block.get("citations") or []:
            if cite.get("type") != "web_search_result_location" or not cite.get("url"):
                continue
            quote = cite.get("cited_text") or None
            citation = Citation(url=cite["url"], title=cite.get("title") or "", cited_text=quote)
            if citation not in citations:
                citations.append(citation)

    queries = [
        b.get("input", {}).get("query", "")
        for b in blocks
        if b.get("type") == "server_tool_use" and b.get("name") == "web_search"
    ]
    search_errors = [
        b["content"].get("error_code", "unknown")
        for b in blocks
        if b.get("type") == "web_search_tool_result" and isinstance(b.get("content"), dict)
    ]
    usage = Usage()
    for data in responses:
        used = data.get("usage") or {}
        usage.input_tokens += sum(
            int(used.get(k) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
        )
        usage.output_tokens += int(used.get("output_tokens") or 0)
        usage.search_calls += int((used.get("server_tool_use") or {}).get("web_search_requests") or 0)

    last = responses[-1] if responses else {}
    return AssistantReply(
        answer_text="".join(b.get("text", "") for b in answer_blocks).strip(),
        citations=citations,
        search_queries=[q for q in queries if q],
        usage=usage,
        model_returned=last.get("model", ""),
        effective_params={
            "temperature": None,
            "notes": NO_SAMPLING_NOTE,
            "max_tokens": max_tokens,
            "tool": tool,
            "stop_reason": last.get("stop_reason"),
            "requests": len(responses),
            "search_errors": search_errors,
        },
        raw={"responses": responses},
    )
