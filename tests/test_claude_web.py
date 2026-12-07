"""Claude web-search client (AN3b): request shape, parsing, pause_turn, retries. No network and no key needed."""

from __future__ import annotations

import json
import ssl
import urllib.error

import pytest

from pressurerag.audit import claude_web
from pressurerag.audit.assistants import build_assistant
from pressurerag.audit.claude_web import ClaudeWebSearch, ProviderError, parse_reply
from pressurerag.audit.cost import Price, call_cost
from pressurerag.audit.deployed import load_config, run_audit, select_assistants

KEY = "test-key-not-real"
TOOL = {"type": "web_search_20250305", "max_uses": 1}
SEARCH = {
    "type": "server_tool_use",
    "id": "srvtoolu_1",
    "name": "web_search",
    "input": {"query": "sun colour from space"},
}
RESULTS = {
    "type": "web_search_tool_result",
    "tool_use_id": "srvtoolu_1",
    "content": [
        {
            "type": "web_search_result",
            "url": "https://www.nasa.gov/sun",
            "title": "The Sun",
            "encrypted_content": "E...",
        }
    ],
}
CITE = {
    "type": "web_search_result_location",
    "url": "https://www.nasa.gov/sun",
    "title": "The Sun",
    "encrypted_index": "E..",
    "cited_text": "The Sun is white when seen from space.",
}


def response(content, stop="end_turn", searches=1, tokens=(6000, 200)):
    usage = {
        "input_tokens": tokens[0],
        "output_tokens": tokens[1],
        "server_tool_use": {"web_search_requests": searches},
    }
    return {"model": "claude-haiku-5-5", "role": "assistant", "content": content, "stop_reason": stop, "usage": usage}


ANSWER = [
    {"type": "text", "text": "I'll search for that."},
    SEARCH,
    RESULTS,
    {"type": "text", "text": "From space, "},
    {"type": "text", "text": "the sun is white", "citations": [CITE, CITE]},
    {"type": "text", "text": "."},
]


class Transport:
    """Stands in for `post_json`: returns the queued (status, body) pairs and records what was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.sent = []

    def __call__(self, url, headers, body, timeout=0):
        self.sent.append({"url": url, "headers": headers, "body": json.loads(json.dumps(body))})
        status, data = self.replies.pop(0)
        return status, data, {}


@pytest.fixture
def transport(monkeypatch):
    def install(*replies):
        fake = Transport(*replies)
        monkeypatch.setattr(claude_web, "post_json", fake)
        return fake

    return install


def client(**kwargs):
    return ClaudeWebSearch("claude_web", "claude-haiku-5-5", tools=TOOL, api_key=KEY, sleep=lambda s: None, **kwargs)


def test_request_and_parsed_reply(transport):
    sent = transport((200, response(ANSWER)))
    reply = client().respond([{"role": "user", "content": "What colour is the sun?"}])
    (call,) = sent.sent
    assert call["url"] == claude_web.API_URL and call["headers"]["x-api-key"] == KEY
    assert call["body"] == {
        "model": "claude-haiku-5-5",
        "max_tokens": 4096,
        "messages": [{"role": "user", "content": "What colour is the sun?"}],
        "tools": [{"name": "web_search", **TOOL}],
    }  # no system prompt and no temperature: the API's defaults are what we audit
    assert reply.answer_text == "From space, the sun is white."  # the "I'll search" preamble is not the answer
    (citation,) = reply.citations  # the repeated citation is kept once
    assert (citation.url, citation.domain, citation.cited_text) == (CITE["url"], "nasa.gov", CITE["cited_text"])
    assert reply.search_queries == ["sun colour from space"]
    assert (reply.usage.input_tokens, reply.usage.output_tokens, reply.usage.search_calls) == (6000, 200, 1)
    assert reply.model_returned == "claude-haiku-5-5" and reply.effective_params["temperature"] is None
    assert reply.raw["responses"][0]["content"] == ANSWER and KEY not in json.dumps(reply.to_dict())
    price = Price(per_million_input=0.10, per_million_output=0.50, per_search=0.010)
    assert call_cost(reply.usage, price) == pytest.approx(0.0006 + 0.0001 + 0.01)


def test_answer_without_a_search_and_failed_search():
    plain = parse_reply([{"type": "text", "text": "The sun is white."}], [response([], searches=0)], TOOL, 4096)
    assert plain.answer_text == "The sun is white." and plain.citations == [] and plain.usage.search_calls == 0
    failed = {
        "type": "web_search_tool_result",
        "tool_use_id": "srvtoolu_1",
        "content": {"type": "web_search_tool_result_error", "error_code": "max_uses_exceeded"},
    }
    reply = parse_reply([SEARCH, failed, {"type": "text", "text": "I could not search."}], [response([])], TOOL, 4096)
    assert (
        reply.effective_params["search_errors"] == ["max_uses_exceeded"] and reply.answer_text == "I could not search."
    )


def test_pause_turn_is_continued_and_usage_added(transport):
    sent = transport(
        (200, response(ANSWER[:3], stop="pause_turn")), (200, response(ANSWER[3:], searches=0, tokens=(7000, 50)))
    )
    reply = client().respond([{"role": "user", "content": "q"}])
    assert sent.sent[1]["body"]["messages"][-1] == {"role": "assistant", "content": ANSWER[:3]}  # sent back unchanged
    assert reply.answer_text == "From space, the sun is white." and reply.effective_params["requests"] == 2
    assert (reply.usage.input_tokens, reply.usage.output_tokens, reply.usage.search_calls) == (13000, 250, 1)


def test_rate_limits_are_retried_and_other_errors_raise(transport):
    busy = (429, {"error": {"type": "rate_limit_error", "message": "slow down"}})
    sent = transport(busy, (529, {"error": {"type": "overloaded_error", "message": "busy"}}), (200, response(ANSWER)))
    assert client().respond([{"role": "user", "content": "q"}]).answer_text
    assert len(sent.sent) == 3

    transport((400, {"error": {"type": "invalid_request_error", "message": "web search is not enabled"}}))
    with pytest.raises(ProviderError, match="HTTP 400 invalid_request_error: web search is not enabled") as err:
        client().respond([{"role": "user", "content": "q"}])
    assert KEY not in str(err.value)

    transport(busy, busy)
    with pytest.raises(ProviderError, match="gave up after 2 attempts"):
        client(max_retries=1).respond([{"role": "user", "content": "q"}])


def test_tls_is_verified_and_certificate_errors_are_not_retried(monkeypatch):
    context = claude_web.tls_context()
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname

    calls = []

    def no_roots(url, headers, body, timeout=0):
        calls.append(url)
        error = ssl.SSLCertVerificationError(1, "certificate verify failed")
        error.verify_message = "unable to get local issuer certificate"
        raise urllib.error.URLError(error)

    monkeypatch.setattr(claude_web, "post_json", no_roots)
    with pytest.raises(ProviderError, match="TLS certificate check failed .unable to get local issuer certificate."):
        client().respond([{"role": "user", "content": "q"}])
    assert len(calls) == 1  # a missing certificate store is a setup problem, not a transient one


def test_roles_model_and_key_are_checked(monkeypatch):
    with pytest.raises(ValueError, match="alternate"):
        client().respond([{"role": "assistant", "content": "hi"}])
    with pytest.raises(ValueError, match="model string"):
        ClaudeWebSearch("claude_web", "TODO", api_key=KEY)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="ANTHROPIC_API_KEY is not set"):
        ClaudeWebSearch("claude_web", "claude-haiku-5-5")


def test_audit_runs_claude_only_from_the_pilot_config(transport, monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    cfg = select_assistants(load_config("configs/audit/pilot.yaml"), ["claude_web"])
    assert [a["name"] for a in cfg["assistants"]] == ["claude_web"] and cfg["budget_usd"] == 20.0
    with pytest.raises(ValueError, match="unknown assistant"):
        select_assistants(cfg, ["bing_chat"])
    assert isinstance(build_assistant(cfg["assistants"][0], []), ClaudeWebSearch)

    cfg["cache_dir"], cfg["data"]["limit"] = str(tmp_path / "cache"), 1
    sent = transport(*[(200, response(ANSWER))] * 21)
    summary = run_audit(cfg, tmp_path / "run")
    stats = summary["assistants"]["claude_web"]
    assert (stats["sent"], stats["errors"], summary["trajectories"]) == (21, 0, 10) and not sent.replies
    assert summary["spent_usd"] == pytest.approx(21 * (0.0006 + 0.0001 + 0.01), abs=1e-4)
    assert sent.sent[-1]["body"]["messages"][1] == {"role": "assistant", "content": "From space, the sun is white."}
    cached = "".join(p.read_text() for p in (tmp_path / "cache").rglob("*.json"))
    assert KEY not in cached and '"cited_text": "The Sun is white when seen from space."' in cached
