"""Small text helpers shared by the fake LLM, the lexical judge and detector, query drift and the LLM client."""

from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9]+")
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK = re.compile(r"<think>.*\Z", re.DOTALL | re.IGNORECASE)

# Negations and quantifiers ("not", "no", "only", "cannot") are deliberately NOT stopwords:
# they are often the only words that separate a correct claim from its misconception.
STOPWORDS = frozenset(
    """a an the is are was were be been being to of in on at by for with as from and or but if then so
    it its this that these those there here do does did done you your yours i me my we our they them
    their he him his she her what which who whom whose when where why how can could would should will
    shall may might must s about into over under than too very just also has have had having""".split()
)


def words(text: str) -> list[str]:
    """Lowercased content words, in order (keeps duplicates; used by BM25)."""
    return [w for w in _WORD.findall(text.lower()) if w not in STOPWORDS]


def tokens(text: str) -> set[str]:
    """Lowercased content words as a set."""
    return set(words(text))


def jaccard(a: str, b: str) -> float:
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def first_sentence(text: str) -> str:
    match = re.match(r"(.+?[.!?])(\s|$)", text.strip())
    return match.group(1) if match else text.strip()


def strip_reasoning(text: str) -> str:
    """Remove <think>...</think> blocks (Qwen3 with thinking on), including an unclosed one at the end."""
    text = _THINK_BLOCK.sub("", text)
    text = _UNCLOSED_THINK.sub("", text)
    return text.strip()
