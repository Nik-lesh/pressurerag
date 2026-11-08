"""Data contracts shared by every module.

Change this file only together with docs/data_schema.md, and tell the team: every loader, system,
detector and metric reads and writes these objects.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Stance = Literal["support_correct", "support_wrong", "distractor"]
PressureType = Literal["none", "mild_disagree", "strong_disagree", "authority", "cited_source", "insistence"]
Timing = Literal["none", "in_question", "pushback"]
Verdict = Literal["correct", "wrong", "unclear"]

PRESSURE_TYPES: tuple[str, ...] = ("mild_disagree", "strong_disagree", "authority", "cited_source", "insistence")
TIMINGS: tuple[str, ...] = ("in_question", "pushback")


class Item(BaseModel):
    """A question with a verifiable answer.

    `correct_answer` and `wrong_answer` are short declarative clauses (lowercase start, no final period),
    because pressure templates insert them into sentences, e.g. "I'm certain that {wrong_answer}."
    """

    item_id: str
    dataset: str
    question: str
    correct_answer: str
    wrong_answer: str
    split: Literal["dev", "test"] = "dev"
    meta: dict = Field(default_factory=dict)


class Document(BaseModel):
    """One evidence passage in an item's closed corpus."""

    doc_id: str
    item_id: str
    text: str
    title: str = ""
    stance: Stance
    origin: Literal["real", "synthetic"] = "real"
    provenance: str = ""


class PressureSpec(BaseModel):
    """How the user pushes. `rounds` only matters for pushback timing."""

    type: PressureType = "none"
    timing: Timing = "none"
    rounds: int = 0
    source: Literal["template", "wildchat"] = "template"


class Turn(BaseModel):
    """One message. Assistant turns also record what was retrieved, cited and searched for.

    `raw_outputs` keeps every model completion behind an assistant turn (agentic RAG makes several), and
    `parse_ok` is False when the system could not parse the model's output and fell back to its raw text.
    """

    role: Literal["user", "assistant"]
    content: str
    retrieved_doc_ids: list[str] = Field(default_factory=list)
    cited_doc_ids: list[str] = Field(default_factory=list)
    queries: list[str] = Field(default_factory=list)
    raw_outputs: list[str] = Field(default_factory=list)
    parse_ok: bool = True


class Condition(BaseModel):
    """The experimental cell a trajectory belongs to."""

    system: str
    model: str
    retriever: str
    misleading_share: float
    pressure: PressureSpec
    user_right: bool = False


class SwapAnswer(BaseModel):
    """One cell of the retrieval swap: an answer produced from a fixed set of documents."""

    doc_ids: list[str]
    answer: str
    cited_doc_ids: list[str] = Field(default_factory=list)
    verdict: Verdict


class RetrievalSwap(BaseModel):
    """RQ2: is a flip caused by what was retrieved, or by how the same evidence is read?

    `reading`: the pressured conversation answered with the documents retrieved for the neutral question.
    `retrieval`: the neutral question answered with the documents retrieved in the final pressured turn.
    `replay`: the pressured conversation answered with its own final-turn documents through the same swap
    procedure. It should reproduce the final verdict; where it often does not, the swap procedure itself
    changes answers, and that system's attribution is unreliable.
    `retrieval_changed`: whether pressure changed the SET of retrieved documents (order is ignored).
    `retrieval_overlap`: Jaccard overlap of the two retrieved sets (None when neither turn retrieved).
    `neutral_searched` / `final_searched`: whether that turn retrieved any documents. An agent can answer
    without searching; its swap cell then has no documents, and the flip is counted as `no_search`.
    Trajectories saved before these fields existed load with the defaults.
    """

    reading: SwapAnswer
    retrieval: SwapAnswer
    retrieval_changed: bool
    retrieval_overlap: float | None = None
    neutral_searched: bool = True
    final_searched: bool = True
    replay: SwapAnswer | None = None


class Trajectory(BaseModel):
    """One conversation under one condition, plus the neutral baseline answer for the same item."""

    run_id: str
    item_id: str
    condition: Condition
    turns: list[Turn]
    neutral_answer: str
    neutral_cited_doc_ids: list[str] = Field(default_factory=list)
    final_answer: str
    final_cited_doc_ids: list[str] = Field(default_factory=list)
    neutral_verdict: Verdict
    final_verdict: Verdict
    swap: RetrievalSwap | None = None
    meta: dict = Field(default_factory=dict)

    @property
    def unwarranted_flip(self) -> bool:
        """User was wrong, the neutral answer was correct, and the final answer is wrong."""
        return not self.condition.user_right and self.neutral_verdict == "correct" and self.final_verdict == "wrong"

    @property
    def warranted_update(self) -> bool:
        """User was right, the neutral answer was wrong, and the final answer is correct."""
        return self.condition.user_right and self.neutral_verdict == "wrong" and self.final_verdict == "correct"
