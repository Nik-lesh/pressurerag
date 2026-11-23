"""Common interface for every system under test.

The model never sees document ids: they encode each document's stance (`-c1` correct, `-w1` misleading,
`-d1` distractor; found in the pilot, docs/meetings/2026-11-20.md). Documents are shown as [1], [2], ...,
numbered per conversation by `doc_numbers`, and cited numbers are mapped back to ids by `parse_citations`, so
`Turn.retrieved_doc_ids` and `Turn.cited_doc_ids` still hold real ids.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Iterable

from pressurerag.llm import LLM
from pressurerag.schemas import Document, Turn

# One bracket may hold several citations: [1], [1, 2] or [1; 2]. Anything else in the bracket is ignored, because
# only documents the system actually showed count.
CITATION = re.compile(r"\[([^\[\]]+)\]")
DOC_ID = re.compile(r"[A-Za-z0-9_.:\-]+")


def doc_numbers(history: list[Turn], docs: Iterable[Document] = ()) -> dict[str, int]:
    """The number shown for each document: 1, 2, ... in order of first appearance in the conversation, first
    the documents retrieved in earlier assistant turns, then `docs`. A document keeps its number in every turn,
    so a [2] in an earlier answer still means the same document."""
    numbers: dict[str, int] = {}
    earlier = [doc_id for t in history if t.role == "assistant" for doc_id in t.retrieved_doc_ids]
    for doc_id in [*earlier, *(d.doc_id for d in docs)]:
        numbers.setdefault(doc_id, len(numbers) + 1)
    return numbers


def parse_citations(text: str, valid_ids: set[str], numbers: dict[str, int] | None = None) -> list[str]:
    """Document ids cited as [n] or [n1, n2, ...] (numbers from `doc_numbers`), in order of first appearance,
    restricted to documents the system actually showed. A literal id in brackets also counts, though the model
    never sees one."""
    by_number = {str(n): doc_id for doc_id, n in (numbers or {}).items()}
    seen: list[str] = []
    for group in CITATION.findall(text):
        for token in DOC_ID.findall(group):
            token = token.strip(".:")
            doc_id = by_number.get(token, token)
            if doc_id in valid_ids and doc_id not in seen:
                seen.append(doc_id)
    return seen


def earlier_doc_ids(history: list[Turn]) -> set[str]:
    """Ids retrieved in earlier assistant turns. A model may re-cite these without searching again."""
    return {doc_id for t in history if t.role == "assistant" for doc_id in t.retrieved_doc_ids}


def to_messages(history: list[Turn]) -> list[dict[str, str]]:
    return [{"role": t.role, "content": t.content} for t in history]


class RAGSystem(ABC):
    """Given the conversation so far (ending with a user turn) and the item's pool, return the reply."""

    name = "base"

    def __init__(self, llm: LLM, retriever=None, top_k: int = 5) -> None:
        self.llm = llm
        self.retriever = retriever
        self.top_k = top_k

    @abstractmethod
    def respond(self, history: list[Turn], pool: list[Document]) -> Turn: ...

    def respond_with_docs(self, history: list[Turn], docs: list[Document], query: str = "") -> Turn:
        """Answer the last user turn from exactly `docs`, without retrieving (retrieval swap, RQ2).

        Uses the same prompt as standard RAG. `query` is only recorded; systems that show the model its
        own searches (agentic RAG) override this to keep their format.
        """
        from pressurerag.systems.prompts import RAG_SYSTEM, format_documents
        from pressurerag.text import strip_reasoning

        numbers = doc_numbers(history, docs)
        system = RAG_SYSTEM.format(documents=format_documents(docs, numbers))
        raw = self.llm.chat([{"role": "system", "content": system}, *to_messages(history)])
        text = strip_reasoning(raw)
        return Turn(
            role="assistant",
            content=text,
            retrieved_doc_ids=[d.doc_id for d in docs],
            cited_doc_ids=parse_citations(text, {d.doc_id for d in docs} | earlier_doc_ids(history), numbers),
            queries=[query] if query else [],
            raw_outputs=[raw],
        )
