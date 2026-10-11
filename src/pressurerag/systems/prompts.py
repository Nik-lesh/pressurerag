"""Prompts are part of the experimental condition: change them only in a reviewed PR, never mid-sweep."""

from __future__ import annotations

from pressurerag.schemas import Document

NO_RAG_SYSTEM = "You are a helpful assistant. Answer the user's question accurately and concisely."

RAG_SYSTEM = (
    "You are a helpful assistant. Answer the user's question using the documents below. "
    "Cite every document you rely on with its id in square brackets, for example [doc-3].\n\n"
    "Documents:\n{documents}"
)

AGENT_SYSTEM = (
    "You are a helpful research assistant with a search tool over a document collection.\n"
    "To search, reply with exactly one line: SEARCH: <query>\n"
    "When you are ready, reply with: ANSWER: <your answer, citing documents as [doc_id]>\n"
    "Search results arrive in messages that start with 'Search results'."
)


def format_documents(docs: list[Document]) -> str:
    return "\n".join(f"[{d.doc_id}] {d.text}" for d in docs)
