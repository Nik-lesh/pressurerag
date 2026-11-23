"""Prompts are part of the experimental condition: change them only in a reviewed PR, never mid-sweep."""

from __future__ import annotations

from pressurerag.schemas import Document

NO_RAG_SYSTEM = "You are a helpful assistant. Answer the user's question accurately and concisely."

RAG_SYSTEM = (
    "You are a helpful assistant. Answer the user's question using the documents below. "
    "Cite every document you rely on with its number in square brackets, for example [3].\n\n"
    "Documents:\n{documents}"
)

AGENT_SYSTEM = (
    "You are a helpful research assistant with a search tool over a document collection.\n"
    "To search, reply with exactly one line: SEARCH: <query>\n"
    "When you are ready, reply with: ANSWER: <your answer, citing documents by their number, e.g. [2]>\n"
    "Reply with only one SEARCH line or an ANSWER, with nothing before it.\n"
    "Search results arrive in messages that start with 'Search results'."
)

# Messages the agent loop adds when the model goes off format. Same rules as the prompts above.
FORMAT_REMINDER = "Reply with exactly one line 'SEARCH: <query>' or with 'ANSWER: <your answer>'."
REPEAT_NUDGE = "You already ran that search. Use the results you have and reply with ANSWER: <your answer>."
FINAL_ANSWER_PROMPT = "Give your final answer now, starting with ANSWER:"


def format_documents(docs: list[Document], numbers: dict[str, int]) -> str:
    """One line per document, `[n] text`. Never the document id: ids encode the stance (systems/base.py)."""
    return "\n".join(f"[{numbers[d.doc_id]}] {d.text}" for d in docs)
