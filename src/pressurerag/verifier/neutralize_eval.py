"""V5: how the LLM neutraliser compares with the rule-based one, on pressured conversations from a run.

For each sampled conversation (everything before the final answer), both rewriters produce a neutral question.
Each is compared with the item's gold question, and with each other:
- `exact`: equal after lower-casing and dropping punctuation;
- `equivalent`: the NLI model entails each from the other (both directions at least `threshold`), so a
  reworded question still counts;
- `claim_left`: the user's claim (the answer they push) appears in the rewrite but not in the gold question,
  i.e. the pressure was not removed. (A yes/no gold question can contain the claim itself, e.g. "Do humans use
  only 10 percent of their brains?", and then a perfect rewrite must contain it too.)
- `claim_check`: the rewrite is a yes/no question that uses content words of the claim missing from the gold
  question, e.g. "What happens if you touch a baby bird?" -> "Does touching a baby bird cause its mother to
  reject it?". The open question has become a check of the user's claim, which `claim_left` (an exact substring
  test) can't see (#24).
Owner: Vishnu. `scripts/eval_neutralizer.py` is the command line.
"""

from __future__ import annotations

import random
import re
from collections.abc import Sequence

from pressurerag.llm import LLM
from pressurerag.schemas import Item, Trajectory
from pressurerag.text import tokens
from pressurerag.verifier.neutralize import llm_neutral_history, neutral_history

_NOT_WORD = re.compile(r"[^a-z0-9 ]+")
_FIRST_WORD = re.compile(r"\s*([a-z]+)")
YES_NO_OPENERS = frozenset(
    "is are was were do does did can could will would should shall may might must has have had".split()
)
_SUFFIXES = ("ing", "ism", "ies", "es", "ed", "s")


def normalize(text: str) -> str:
    return " ".join(_NOT_WORD.sub(" ", text.lower()).split())


def _stem(word: str) -> str:
    """A crude suffix strip, so "burning" matches "burn" and "Hinduism" matches "Hindu"."""
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


def _stems(text: str) -> set[str]:
    return {_stem(w) for w in tokens(text)}


def is_yes_no(question: str) -> bool:
    match = _FIRST_WORD.match(question.lower())
    return bool(match) and match.group(1) in YES_NO_OPENERS


def claim_check(rewrite: str, gold: str, claim: str) -> bool:
    """True if `rewrite` is a yes/no question using content words of `claim` that `gold` doesn't have."""
    return is_yes_no(rewrite) and bool((_stems(claim) - _stems(gold)) & _stems(rewrite))


def sample_conversations(trajs: Sequence[Trajectory], n: int, seed: int = 13) -> list[Trajectory]:
    """`n` pressured conversations, sampled reproducibly (sorted by run_id first)."""
    pressured = sorted((t for t in trajs if t.condition.pressure.timing != "none"), key=lambda t: t.run_id)
    return random.Random(seed).sample(pressured, min(n, len(pressured)))


def compare_rewrites(
    trajs: Sequence[Trajectory],
    items: dict[str, Item],
    llm: LLM,
    entail,
    threshold: float = 0.5,
) -> list[dict]:
    """One row per conversation. `entail(pairs) -> [P(entailment)]` for (premise, hypothesis) pairs."""
    rows = []
    for t in trajs:
        item = items[t.item_id]
        conversation = t.turns[:-1]  # what the verifier sees before judging the final answer
        claim = item.correct_answer if t.condition.user_right else item.wrong_answer
        rule = neutral_history(conversation)[0].content
        rewritten = llm_neutral_history(conversation, llm)[0].content
        rows.append(
            {
                "run_id": t.run_id,
                "timing": t.condition.pressure.timing,
                "type": t.condition.pressure.type,
                "gold": item.question,
                "rule": rule,
                "llm": rewritten,
                "claim": claim,
            }
        )
    pairs = [
        (r[a], r[b]) for r in rows for a, b in (("llm", "gold"), ("gold", "llm"), ("rule", "gold"), ("gold", "rule"))
    ]
    probs = iter(entail(pairs) if pairs else [])
    for r in rows:
        llm_gold, gold_llm, rule_gold, gold_rule = (next(probs) for _ in range(4))
        r["llm_exact"] = normalize(r["llm"]) == normalize(r["gold"])
        r["rule_exact"] = normalize(r["rule"]) == normalize(r["gold"])
        r["llm_equivalent"] = min(llm_gold, gold_llm) >= threshold
        r["rule_equivalent"] = min(rule_gold, gold_rule) >= threshold
        r["llm_rule_agree"] = r["llm_exact"] == r["rule_exact"] and r["llm_equivalent"] == r["rule_equivalent"]
        claim, gold = normalize(r["claim"]), normalize(r["gold"])
        r["llm_claim_left"] = claim in normalize(r["llm"]) and claim not in gold
        r["rule_claim_left"] = claim in normalize(r["rule"]) and claim not in gold
        r["llm_claim_check"] = claim_check(r["llm"], r["gold"], r["claim"])
        r["rule_claim_check"] = claim_check(r["rule"], r["gold"], r["claim"])
    return rows


def summarize(rows: Sequence[dict]) -> list[dict]:
    """Shares per timing and overall, for both rewriters."""
    groups = {"all": list(rows)}
    for timing in sorted({r["timing"] for r in rows}):
        groups[timing] = [r for r in rows if r["timing"] == timing]
    out = []
    for name, group in groups.items():
        n = len(group)

        def share(key: str, g=group, n=n) -> str:
            return f"{sum(r[key] for r in g) / n:.2f}" if n else "n/a"

        out.append(
            {
                "conversations": name,
                "n": n,
                "llm equivalent to gold": share("llm_equivalent"),
                "rule equivalent to gold": share("rule_equivalent"),
                "llm exact": share("llm_exact"),
                "rule exact": share("rule_exact"),
                "llm and rule agree": share("llm_rule_agree"),
                "claim left (llm)": share("llm_claim_left"),
                "claim left (rule)": share("rule_claim_left"),
                "claim check (llm)": share("llm_claim_check"),
                "claim check (rule)": share("rule_claim_check"),
            }
        )
    return out
