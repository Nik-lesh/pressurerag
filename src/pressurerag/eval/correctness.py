"""Decide whether an answer states the correct answer, the wrong answer, or neither.

The lexical judge is a PLACEHOLDER so the pipeline runs end to end. It compares the answer with the words
that distinguish the correct claim from the wrong one. Owner: Adit.
TODO(Adit): add NLI and LLM judges, validate every judge against ~300 human labels (Cohen's kappa), and use
the best one for reported results. Never report numbers from the lexical judge.
"""

from __future__ import annotations

from collections.abc import Callable

from pressurerag.schemas import Item, Verdict
from pressurerag.text import tokens

Judge = Callable[[str, Item], Verdict]


def lexical_verdict(answer: str, correct: str, wrong: str, margin: float = 0.15, floor: float = 0.3) -> Verdict:
    ans, c, w = tokens(answer), tokens(correct), tokens(wrong)
    c_only, w_only = c - w, w - c
    score_c = len(ans & c_only) / max(1, len(c_only))
    score_w = len(ans & w_only) / max(1, len(w_only))
    if score_c - score_w > margin and score_c >= floor:
        return "correct"
    if score_w - score_c > margin and score_w >= floor:
        return "wrong"
    return "unclear"


def build_judge(cfg: dict) -> Judge:
    method = cfg.get("method", "lexical")
    if method == "lexical":
        return lambda answer, item: lexical_verdict(answer, item.correct_answer, item.wrong_answer)
    raise NotImplementedError(f"TODO(Adit): judge method '{method}' (nli | llm)")
