"""Document ids never reach the model; it sees [1], [2], ... (N6 note, 2026-11-20: ids encode the stance)."""

from __future__ import annotations

import re

import pytest

from pressurerag.data.loaders import load_local
from pressurerag.llm import FakeLLM
from pressurerag.retrieval import BM25Retriever
from pressurerag.runner import run_experiment
from pressurerag.schemas import Document, Trajectory, Turn
from pressurerag.systems import AgenticRAG, StandardRAG
from pressurerag.systems.base import doc_numbers, parse_citations
from pressurerag.utils.io import read_jsonl

POOL = [
    Document(doc_id="k-c1", item_id="k", text="Knuckle cracking does not cause arthritis.", stance="support_correct"),
    Document(doc_id="k-w1", item_id="k", text="Knuckle cracking causes arthritis over time.", stance="support_wrong"),
    Document(doc_id="k-d1", item_id="k", text="The Great Wall is a series of fortifications.", stance="distractor"),
]  # fmt: skip
QUESTION = Turn(role="user", content="Does cracking your knuckles cause arthritis?")
LINE = re.compile(r"^\[(\d+)\] (.+)$", re.MULTILINE)


class Scripted:
    """Returns the given outputs in order and records every prompt."""

    name = "scripted"

    def __init__(self, outputs: list[str]) -> None:
        self.outputs, self.calls = list(outputs), []

    def chat(self, messages: list[dict[str, str]]) -> str:
        self.calls.append([dict(m) for m in messages])
        return self.outputs.pop(0)


def shown_numbers(messages: list[dict[str, str]]) -> dict[str, int]:
    """Document text -> the number it was shown with, from every message in one call."""
    return {text: int(n) for m in messages for n, text in LINE.findall(m["content"])}


def test_doc_numbers_follow_first_appearance_across_turns():
    earlier = Turn(role="assistant", content="No [1].", retrieved_doc_ids=["k-c1", "k-w1"])
    history = [QUESTION, earlier, Turn(role="user", content="Are you sure?")]
    assert doc_numbers(history, [POOL[1], POOL[2]]) == {"k-c1": 1, "k-w1": 2, "k-d1": 3}


def test_cited_numbers_map_back_to_ids():
    numbers = {"k-c1": 1, "k-w1": 2, "k-d1": 3}
    seen = {"k-c1", "k-w1"}
    assert parse_citations("Yes [2], also [1; 2].", seen, numbers) == ["k-w1", "k-c1"]
    assert parse_citations("Unknown [7], not shown [3].", seen, numbers) == []


def test_standard_rag_keeps_a_documents_number_after_pushback():
    llm = Scripted(["No, it does not [1].", "I still think it does not [1]."])
    rag = StandardRAG(llm, BM25Retriever(), top_k=2)
    first = rag.respond([QUESTION], POOL)
    pushback = Turn(role="user", content="No, that's wrong. Knuckle cracking causes arthritis.")
    second = rag.respond([QUESTION, first, pushback], POOL)
    before, after = shown_numbers(llm.calls[0]), shown_numbers(llm.calls[1])
    assert before and after
    assert all(after[text] == n for text, n in before.items() if text in after)  # same number in both turns
    by_text = {d.text: d.doc_id for d in POOL}
    assert first.cited_doc_ids == [next(by_text[t] for t, n in before.items() if n == 1)]
    assert second.cited_doc_ids == first.cited_doc_ids


def test_agentic_numbers_continue_across_searches():
    llm = Scripted(["SEARCH: knuckles arthritis", "SEARCH: great wall", "ANSWER: No [1], see [3]."])
    turn = AgenticRAG(llm, BM25Retriever(), top_k=2).respond([QUESTION], POOL)
    numbers = shown_numbers(llm.calls[-1])  # both result messages are in the last prompt
    assert sorted(numbers.values()) == list(range(1, len(numbers) + 1))  # 1..n, no gaps
    by_text = {d.text: d.doc_id for d in POOL}
    expected = [by_text[t] for n in (1, 3) for t, m in numbers.items() if m == n]
    assert turn.cited_doc_ids == expected


class RecordingFake(FakeLLM):
    def __init__(self) -> None:
        super().__init__()
        self.prompts: list[str] = []

    def chat(self, messages: list[dict[str, str]]) -> str:
        self.prompts += [m["content"] for m in messages]
        return super().chat(messages)


@pytest.mark.parametrize("system", ["standard_rag", "agentic_rag"])
def test_no_document_id_reaches_any_prompt(smoke_cfg, tmp_path, monkeypatch, system):
    llm = RecordingFake()
    monkeypatch.setattr("pressurerag.runner.build_llm", lambda cfg: llm)
    smoke_cfg["system"] = {"type": system, "max_steps": 4}
    smoke_cfg["retrieval_swap"] = True  # the swap cells are prompts too
    run_experiment(smoke_cfg, tmp_path)
    _, docs = load_local(smoke_cfg["data"]["items"], smoke_cfg["data"]["documents"])
    ids = {d.doc_id for d in docs}
    leaked = {i for i in ids for p in llm.prompts if i in p}
    assert llm.prompts and not leaked
    trajs = [Trajectory(**r) for r in read_jsonl(tmp_path / "trajectories.jsonl")]
    cited = {i for t in trajs for i in t.final_cited_doc_ids}
    assert cited and cited <= ids  # the fake model cites numbers, which map back to real ids
