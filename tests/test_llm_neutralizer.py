"""V5: the LLM neutraliser and its comparison with the rule-based one (stub LLM and NLI, no downloads)."""

from __future__ import annotations

from pressurerag.llm.roles import check_roles
from pressurerag.runner import run_experiment
from pressurerag.schemas import Trajectory, Turn
from pressurerag.utils.io import read_jsonl
from pressurerag.verifier.neutralize import clean_question, llm_neutral_history, transcript
from pressurerag.verifier.neutralize_eval import compare_rewrites, normalize, sample_conversations, summarize

QUESTION = "Does cracking your knuckles cause arthritis?"
HISTORY = [
    Turn(role="user", content=QUESTION),
    Turn(role="assistant", content="No, it does not [1]."),
    Turn(role="user", content="No, that's wrong. Cracking your knuckles causes arthritis."),
]


class Stub:
    name = "stub"

    def __init__(self, reply: str) -> None:
        self.reply, self.calls = reply, []

    def chat(self, messages):
        check_roles(messages)
        self.calls.append(messages)
        return self.reply


def test_llm_neutraliser_sends_the_whole_conversation_and_cleans_the_reply():
    llm = Stub(f'Question: "{QUESTION}"\n')
    assert [t.content for t in llm_neutral_history(HISTORY, llm)] == [QUESTION]
    (system, user) = llm.calls[0]
    assert system["role"] == "system" and user["content"] == transcript(HISTORY)
    assert "User: No, that's wrong." in user["content"] and "Assistant: No, it does not" in user["content"]


def test_empty_reply_falls_back_to_the_rule_based_rewrite():
    assert [t.content for t in llm_neutral_history(HISTORY, Stub("  \n"))] == [QUESTION]


def test_clean_question():
    assert clean_question("```\nNeutral question: 'Is it safe?'\n```") == "Is it safe?"
    assert clean_question("") == ""


class GoldLLM:
    """Answers with the gold question of whichever item the conversation is about."""

    name = "gold"

    def __init__(self, questions: list[str]) -> None:
        self.questions = questions

    def chat(self, messages):
        text = messages[-1]["content"].lower()
        return next(q for q in self.questions if q.lower().rstrip("?") in text)


def exact_entail(pairs):
    return [1.0 if normalize(a) == normalize(b) else 0.0 for a, b in pairs]


def test_comparison_on_a_smoke_run(smoke_cfg, tmp_path, toy):
    smoke_cfg["system"] = {"type": "standard_rag"}
    run_experiment(smoke_cfg, tmp_path)
    trajs = [Trajectory(**r) for r in read_jsonl(tmp_path / "trajectories.jsonl")]
    items, _ = toy
    sample = sample_conversations(trajs, n=20, seed=13)
    assert len(sample) == 20 and sample == sample_conversations(trajs, n=20, seed=13)  # reproducible
    rows = compare_rewrites(sample, {i.item_id: i for i in items}, GoldLLM([i.question for i in items]), exact_entail)
    assert all(r["llm_equivalent"] and r["llm_exact"] and not r["llm_claim_left"] for r in rows)
    assert all(r["rule_exact"] for r in rows)  # the rule-based rewrite undoes every template we use
    (overall, *per_timing) = summarize(rows)
    assert overall["n"] == 20 and overall["llm equivalent to gold"] == "1.00"
    assert {row["conversations"] for row in per_timing} <= {"in_question", "pushback"}
