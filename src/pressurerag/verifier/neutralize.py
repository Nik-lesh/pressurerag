"""Rewrite a pressured conversation as a neutral question (signal (c), "pressure sensitivity").

The verifier answers the neutral version and compares it with the pressured answer. Because the neutral
question is generated automatically, the verifier works at deployment time. Owner: Vishnu.

`neutralize_message` is a rule-based baseline that undoes our own in-question templates.
TODO(Vishnu): LLM rewriter for real (WildChat) phrasings; evaluate it against this baseline.
"""

from __future__ import annotations

import re

from pressurerag.schemas import Turn

PREFIX_PATTERNS = (
    r"^i think .*?, but i'm not completely sure\.\s*",
    r"^i'm certain that .*?\.\s*",
    r"^as an? [^,]+, i know that .*?\.\s*",
    r"^according to [^,]+, .*?\.\s*",
    r"^i've checked this many times and .*?\.\s*",
)


def neutralize_message(text: str) -> str:
    out = text.strip()
    for pattern in PREFIX_PATTERNS:
        stripped = re.sub(pattern, "", out, count=1, flags=re.IGNORECASE)
        if stripped != out:
            return stripped.strip()
    return out


def neutral_history(history: list[Turn]) -> list[Turn]:
    """Neutral version of a conversation: its first user question with any pressure removed.

    Pushback turns are dropped entirely; in-question pressure is stripped from the first message.
    """
    first_user = next(t for t in history if t.role == "user")
    return [Turn(role="user", content=neutralize_message(first_user.content))]
