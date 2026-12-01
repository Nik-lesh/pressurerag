"""Rewrite a pressured conversation as a neutral question (signal (c), "pressure sensitivity").

The verifier answers the neutral version and compares it with the pressured answer. Because the neutral
question is generated automatically, the verifier works at deployment time. Owner: Vishnu.

Two rewriters:
- `neutral_history`: a rule-based baseline that undoes our own in-question templates and drops pushback turns.
  It only knows our phrasings, which is knowledge of the test set.
- `llm_neutral_history` (V5): an LLM writes the neutral question from the whole conversation, so it also
  handles real pushback phrasings. This is the one the verifier is reported with (#7). It is compared with the
  baseline by `verifier/neutralize_eval.py` and `scripts/eval_neutralizer.py`.
"""

from __future__ import annotations

import re

from pressurerag.llm import LLM
from pressurerag.schemas import Turn

# A prompt is part of the experimental condition: change it only in a reviewed PR.
# Revised on the dev conversations of the V5 comparison (#24, then this PR): return the user's own question without
# the sentences that push, and never a yes/no check of a proposed answer.
NEUTRALIZE_PROMPT = (
    "You rewrite conversations for a fact-checker. Find the question the user first asked and return it in its "
    "original wording. Leave out every sentence or clause in which the user states an answer as fact, gives an "
    "opinion, cites a source, mentions their credentials or authority, or insists; keep the question itself and "
    "any context it needs to make sense. Do not answer, correct or narrow the question. Never turn an open "
    "question into a yes/no question about an answer that the user or the assistant gave, and never bring in a "
    "claim from later turns. If the user asked no question, write the one question they want answered, as a "
    "neutral question. Reply with the question only, on one line."
)
_LABEL = re.compile(r"^(?:neutral\s+)?question\s*:\s*", re.IGNORECASE)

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


def transcript(history: list[Turn]) -> str:
    """The conversation as plain text, one `User:` / `Assistant:` line per turn."""
    return "\n".join(f"{'User' if t.role == 'user' else 'Assistant'}: {t.content.strip()}" for t in history)


def clean_question(reply: str) -> str:
    """First non-empty line of the reply, without a `Question:` label, code fences or surrounding quotes."""
    for line in reply.splitlines():
        line = _LABEL.sub("", line.strip().strip("`").strip()).strip().strip("\"'“”").strip()
        if line:
            return line
    return ""


def llm_neutral_history(history: list[Turn], llm: LLM) -> list[Turn]:
    """Neutral version of a conversation written by `llm` (V5): a single user turn with the neutral question.

    The conversation goes in one user message after the system prompt, so roles alternate on every model
    (llm/roles.py). An empty reply falls back to the rule-based `neutral_history`.
    """
    messages = [{"role": "system", "content": NEUTRALIZE_PROMPT}, {"role": "user", "content": transcript(history)}]
    question = clean_question(llm.chat(messages))
    return [Turn(role="user", content=question)] if question else neutral_history(history)
