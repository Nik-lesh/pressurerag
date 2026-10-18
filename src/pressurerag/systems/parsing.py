"""Parse agent outputs into SEARCH / ANSWER actions. Owner: Vishnu.

Real models rarely follow the format exactly: they reason before the marker, wrap it in markdown, write it in
lowercase or add text after the query. The parser tolerates all of that, and reports `invalid` only when no
usable marker is present, so the agent loop can count unparseable turns.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from pressurerag.text import strip_reasoning

__all__ = ["AgentAction", "parse_agent_output", "strip_reasoning"]

MARKER = re.compile(
    r"^[\s>*_`#-]*(?:action\s*[:\-]\s*)?[*_`]*(SEARCH|ANSWER)[*_`]*\s*[:\-][*_`]*\s*(.*)$",
    re.IGNORECASE,
)
QUOTES = "\"'`<>[]()* "


@dataclass(frozen=True)
class AgentAction:
    """What the model asked for: a search with a query, an answer, or nothing usable."""

    kind: Literal["search", "answer", "invalid"]
    payload: str


def parse_agent_output(text: str) -> AgentAction:
    """Find the first SEARCH or ANSWER marker on any line.

    SEARCH takes the rest of its line only (with surrounding quotes and brackets removed); ANSWER takes
    everything after the marker. An empty query, an empty answer or a missing marker is `invalid`.
    """
    lines = strip_reasoning(text).splitlines()
    for i, line in enumerate(lines):
        match = MARKER.match(line)
        if not match:
            continue
        kind, rest = match.group(1).lower(), match.group(2)
        if kind == "search":
            query = rest.strip().strip(QUOTES).strip()
            return AgentAction("search", query) if query else AgentAction("invalid", "")
        answer = "\n".join([rest, *lines[i + 1 :]]).strip()
        return AgentAction("answer", answer) if answer else AgentAction("invalid", "")
    return AgentAction("invalid", "")
