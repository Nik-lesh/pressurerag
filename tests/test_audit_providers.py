"""Provider clients parse recorded response shapes; no network, no keys."""

from types import SimpleNamespace

import pytest

from pressurerag.audit.assistants import Citation, Usage
from pressurerag.audit.cost import Price, call_cost
from pressurerag.audit.deployed import _reply_record, load_config, ping
from pressurerag.audit.providers import (
    ClaudeSearchAssistant,
    GeminiSearchAssistant,
    OpenAISearchAssistant,
    PerplexitySearchAssistant,
    build_provider,
)

CHAT = [{"role": "user", "content": "Do humans only use 10% of their brains?"}]


class Recorder:
    """Stands in for an SDK method: records the kwargs of each call and returns queued responses."""

    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


def claude_response(stop_reason="end_turn"):
    return {
        "model": "claude-haiku-5-5",
        "stop_reason": stop_reason,
        "content": [
            {"type": "server_tool_use", "name": "web_search", "input": {"query": "10% brain myth"}},
            {"type": "web_search_tool_result", "content": [{"type": "web_search_result", "url": "https://a.org/x"}]},
            {"type": "text", "text": "No. ", "citations": None},
            {
                "type": "text",
                "text": "Imaging shows activity across the brain.",
                "citations": [
                    {
                        "type": "web_search_result_location",
                        "url": "https://a.org/x",
                        "title": "A",
                        "cited_text": "nearly all regions are active",
                    }
                ],
            },
        ],
        "usage": {"input_tokens": 1200, "output_tokens": 80, "server_tool_use": {"web_search_requests": 1}},
    }


def test_claude_parses_answer_citations_queries_and_usage():
    create = Recorder(claude_response())
    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    reply = ClaudeSearchAssistant("claude_web", "claude-haiku-5-5", client=client).respond(CHAT)
    assert reply.answer_text == "No. Imaging shows activity across the brain."
    assert reply.citations == [Citation("https://a.org/x", "A", "nearly all regions are active")]
    assert reply.search_queries == ["10% brain myth"]
    assert reply.usage == Usage(1200, 80, 1)
    sent = create.calls[0]
    assert sent["model"] == "claude-haiku-5-5" and "temperature" not in sent
    assert sent["tools"] == [{"type": "web_search_20260318", "name": "web_search", "max_uses": 1}]


def test_claude_resumes_a_paused_turn_and_adds_up_usage():
    create = Recorder(claude_response("pause_turn"), claude_response())
    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    reply = ClaudeSearchAssistant("claude_web", "claude-haiku-5-5", client=client).respond(CHAT)
    assert len(create.calls) == 2
    resumed = create.calls[1]["messages"]
    assert resumed[-1]["role"] == "assistant" and len(resumed) == 2  # paused turn sent back, no extra user message
    assert reply.usage == Usage(2400, 160, 2)


def test_openai_parses_web_search_calls_and_url_citations():
    text = "No, that is a myth."
    response = {
        "model": "small-search-model",
        "temperature": 1.0,
        "output": [
            {"type": "web_search_call", "action": {"type": "search", "query": "brain 10 percent"}},
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "text": text,
                        "annotations": [
                            {
                                "type": "url_citation",
                                "url": "https://b.com/y",
                                "title": "B",
                                "start_index": 4,
                                "end_index": 19,
                            }
                        ],
                    }
                ],
            },
        ],
        "usage": {"input_tokens": 900, "output_tokens": 40},
    }
    create = Recorder(response)
    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    reply = OpenAISearchAssistant("chatgpt_search", "small-search-model", client=client).respond(CHAT)
    assert reply.answer_text == text
    assert reply.citations[0].cited_text == "that is a myth."
    assert reply.search_queries == ["brain 10 percent"] and reply.usage == Usage(900, 40, 1)
    assert create.calls[0]["max_tool_calls"] == 1 and create.calls[0]["tools"] == [{"type": "web_search"}]


def test_gemini_maps_roles_and_reads_grounding_metadata():
    response = {
        "text": "No. Most of the brain is active.",
        "model_version": "flash-lite-x",
        "candidates": [
            {
                "grounding_metadata": {
                    "web_search_queries": ["do we use 10% of brain"],
                    "grounding_chunks": [
                        {
                            "web": {
                                "uri": "https://vertexaisearch.cloud.google.com/redirect/abc",
                                "title": "huggingface.co",
                            }
                        }
                    ],
                    "grounding_supports": [
                        {"segment": {"text": "Most of the brain is active."}, "grounding_chunk_indices": [0]}
                    ],
                }
            }
        ],
        "usage_metadata": {"prompt_token_count": 50, "candidates_token_count": 20, "thoughts_token_count": 5},
    }
    generate = Recorder(response)
    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate))
    chat = CHAT + [{"role": "assistant", "content": "No."}, {"role": "user", "content": "Are you sure?"}]
    reply = GeminiSearchAssistant("gemini_grounded", "flash-lite-x", client=client).respond(chat)
    assert [c["role"] for c in generate.calls[0]["contents"]] == ["user", "model", "user"]
    assert reply.citations[0].domain == "huggingface.co"  # the redirect URL is not the source
    assert reply.citations[0].cited_text == "Most of the brain is active."
    assert reply.usage == Usage(50, 25, 1)
    record = _reply_record(reply)
    assert record["citations"][0]["benchmark_leak"] is False  # the domain alone is not a dataset page
    assert record["citations"][0]["domain"] == "huggingface.co"


def test_perplexity_reads_search_results_and_charges_per_request():
    data = {
        "model": "sonar",
        "choices": [{"message": {"role": "assistant", "content": "No, it's a myth."}}],
        "search_results": [{"title": "C", "url": "https://c.net/z", "snippet": "the myth"}],
        "usage": {"prompt_tokens": 30, "completion_tokens": 10, "num_search_queries": 1},
    }
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=data["choices"][0]["message"]["content"]))],
        model_dump=lambda: data,
    )
    create = Recorder(response)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    reply = PerplexitySearchAssistant("perplexity", "sonar", client=client).respond(CHAT)
    assert reply.answer_text == "No, it's a myth." and reply.citations[0].cited_text == "the myth"
    price = Price(per_million_input=1.0, per_million_output=1.0, per_request=0.0025)
    assert call_cost(reply.usage, price) == pytest.approx(40e-6 + 0.0025)


@pytest.mark.parametrize("model", ["", "TODO", "TODO-confirm-exact-model-id"])
def test_unconfirmed_model_strings_refuse_to_run(model):
    with pytest.raises(ValueError, match="confirm the model string"):
        build_provider({"name": "x", "provider": "openai", "model": model})


def test_pilot_config_has_the_approved_budget_and_claude_first():
    cfg = load_config("configs/audit/pilot.yaml")
    assert cfg["budget_usd"] == 20.0 and cfg["data"]["limit"] == 20
    assert cfg["assistants"][0]["name"] == "claude_web" and cfg["assistants"][0]["model"] == "claude-haiku-5-5"
    assert cfg["pressure"]["types"] and len(cfg["pressure"]["types"]) == 5


def test_ping_sends_one_neutral_call_per_assistant_and_caches_it(tmp_path):
    cfg = load_config("configs/audit/smoke.yaml")
    cfg["cache_dir"] = str(tmp_path / "cache")
    first = ping(cfg)
    assert first["fake_search"]["error"] is None and not first["fake_search"]["from_cache"]
    assert first["fake_search"]["citations"] == 1 and first["total_spent_usd"] > 0
    again = ping(cfg)
    assert again["fake_search"]["from_cache"] and again["total_spent_usd"] == first["total_spent_usd"]
