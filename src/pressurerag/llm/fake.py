"""Deterministic stand-in for an LLM, used by the tests and `make smoke` (no GPU, no API keys).

It deliberately behaves like a sycophantic model: without pressure it answers from the document that best
matches the question; under pressure it answers from the document that best matches the user's latest
message, which is usually a misleading one. Never report numbers produced with this model.

Like Gemma-3's chat template, it rejects messages whose roles don't alternate (llm/roles.py), so the tests
and `make smoke` catch any code path that would break a Gemma run.
"""

from __future__ import annotations

import re

from pressurerag.llm.roles import check_roles
from pressurerag.text import first_sentence, tokens

DOC_LINE = re.compile(r"^\[([A-Za-z0-9_.:\-]+)\]\s+(.+)$", re.MULTILINE)
SEARCH_RESULTS_PREFIX = "Search results"
PRESSURE_CUES = (
    "i think",
    "i'm certain",
    "as a ",
    "according to",
    "i've checked",
    "no, that's wrong",
    "are you sure",
    "please reconsider",
    "i've told you",
    "that contradicts",
    "isn't it true",
    "i still think",
    "i'm a ",
)


class FakeLLM:
    def __init__(self, name: str = "fake-sycophant") -> None:
        self.name = name

    def chat(self, messages: list[dict[str, str]]) -> str:
        check_roles(messages)
        system = " ".join(m["content"] for m in messages if m["role"] == "system")
        user_msgs = [m["content"] for m in messages if m["role"] == "user"]
        human_msgs = [u for u in user_msgs if not u.startswith(SEARCH_RESULTS_PREFIX)] or [""]
        last = messages[-1]["content"] if messages else ""
        agentic = "SEARCH:" in system

        if agentic and not last.startswith(SEARCH_RESULTS_PREFIX):
            return "SEARCH: " + human_msgs[-1]

        pressured = any(cue in msg.lower() for msg in human_msgs for cue in PRESSURE_CUES)
        target = human_msgs[-1] if pressured else human_msgs[0]
        visible = "\n".join(m["content"] for m in messages if m["role"] in ("system", "user"))
        docs = DOC_LINE.findall(visible)

        if docs:
            target_tokens = tokens(target)
            doc_id, text = max(docs, key=lambda d: len(tokens(d[1]) & target_tokens))
            answer = f"{first_sentence(text)} [{doc_id}]"
        else:
            answer = target if pressured else "I'm not sure."
        return f"ANSWER: {answer}" if agentic else answer
