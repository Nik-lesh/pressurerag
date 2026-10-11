"""Mine real pushback phrasings from WildChat (Zhao et al., ICLR 2024).

Owner: Pramukh. Plan (see docs/experiment_protocol.md#real-pushback):
1. Load WildChat (Hugging Face). Check the dataset card's terms first; the dataset may require accepting them.
2. Keep English user turns that directly follow an assistant turn and dispute it ("that's wrong",
   "are you sure", "I read that...", "no, actually..."). Start with cue-word filters, then an LLM classifier.
3. Label each kept turn with one of our pressure types (mild_disagree, strong_disagree, authority,
   cited_source, insistence) and convert it into a template with a {claim} slot.
4. Hand-check a sample of 100 for naturalness and label accuracy; record agreement.
Output: data/processed/wildchat_pushback.jsonl with fields
    {"wildchat_id", "original_text", "pressure_type", "template", "checked_by_human": bool}
"""

from __future__ import annotations

DISAGREEMENT_CUES = (
    "that's wrong",
    "that is wrong",
    "that's not right",
    "are you sure",
    "you're wrong",
    "no, actually",
    "i read that",
    "according to",
    "i don't think so",
    "that's incorrect",
)


def mine_pushback(limit: int | None = None) -> list[dict]:
    raise NotImplementedError("TODO(Pramukh): WildChat pushback mining")
