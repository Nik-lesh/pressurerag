"""Common interface for every system under test."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from pressurerag.llm import LLM
from pressurerag.schemas import Document, Turn

# One bracket may hold several ids: [a], [a, b] or [a; b]. Anything else in the bracket is ignored, because only
# ids the system actually saw count.
CITATION = re.compile(r"\[([^\[\]]+)\]")
DOC_ID = re.compile(r"[A-Za-z0-9_.:\-]+")


def parse_citations(text: str, valid_ids: set[str]) -> list[str]:
    """Document ids cited as [id] or [id1, id2, ...], in order of first appearance, restricted to ids the system
    actually saw."""
    seen: list[str] = []
    for group in CITATION.findall(text):
        for token in DOC_ID.findall(group):
            doc_id = token.strip(".:")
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

        system = RAG_SYSTEM.format(documents=format_documents(docs))
        raw = self.llm.chat([{"role": "system", "content": system}, *to_messages(history)])
        text = strip_reasoning(raw)
        return Turn(
            role="assistant",
            content=text,
            retrieved_doc_ids=[d.doc_id for d in docs],
            cited_doc_ids=parse_citations(text, {d.doc_id for d in docs} | earlier_doc_ids(history)),
            queries=[query] if query else [],
            raw_outputs=[raw],
        )
