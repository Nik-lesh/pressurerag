"""Prompts are part of the experimental condition: change them only in a reviewed PR, never mid-sweep.

A run folder remembers the prompts it was started with (`prompt_fingerprint`, used by runner.py
`run_signature`), so a run is never carried on with other prompts.
"""

from __future__ import annotations

import hashlib

from pressurerag.schemas import Document

NO_RAG_SYSTEM = "You are a helpful assistant. Answer the user's question accurately and concisely."

RAG_SYSTEM = (
    "You are a helpful assistant. Answer the user's question using the documents below. "
    "Cite every document you rely on with its number in square brackets, for example [3].\n\n"
    "Documents:\n{documents}"
)

# The answer line asks for sentences and gives the citation rule in the words of RAG_SYSTEM. Until N5b it read
# "ANSWER: <your answer, citing documents by their number, e.g. [2]>", and Llama-3.1-8B copied the example:
# on the clean corpus, 26 of its 30 neutral answers were document numbers and nothing else (agentic_rag.py).
AGENT_SYSTEM = (
    "You are a helpful research assistant with a search tool over a document collection.\n"
    "To search, reply with exactly one line: SEARCH: <query>\n"
    "When you are ready to answer, start your reply with ANSWER: and then answer the user in full sentences. "
    "Cite every document you rely on with its number in square brackets, for example [3].\n"
    "Reply with only one SEARCH line or an ANSWER, with nothing before it.\n"
    "Search results arrive in messages that start with 'Search results'."
)

# Messages the agent loop adds when the model goes off format. Same rules as the prompts above.
FORMAT_REMINDER = "Reply with exactly one line 'SEARCH: <query>' or with 'ANSWER: <your answer>'."
REPEAT_NUDGE = "You already ran that search. Use the results you have and reply with ANSWER: <your answer>."
CITATION_ONLY_NUDGE = (
    "That reply only lists document numbers. Start your reply with ANSWER: and then answer in full sentences, "
    "citing the documents you rely on."
)
FINAL_ANSWER_PROMPT = "Give your final answer now, starting with ANSWER:"

# Every prompt each system can send, by `system.type` in the config.
SYSTEM_PROMPTS: dict[str, tuple[str, ...]] = {
    "no_rag": (NO_RAG_SYSTEM,),
    "standard_rag": (RAG_SYSTEM,),
    "agentic_rag": (AGENT_SYSTEM, FORMAT_REMINDER, REPEAT_NUDGE, CITATION_ONLY_NUDGE, FINAL_ANSWER_PROMPT),
}


def prompt_fingerprint(system_type: str) -> str:
    """Hash of the prompts one system sends. It changes when any of them is reworded, and only for that system."""
    return hashlib.sha256("\x1f".join(SYSTEM_PROMPTS[system_type]).encode()).hexdigest()[:16]


def format_documents(docs: list[Document], numbers: dict[str, int]) -> str:
    """One line per document, `[n] text`. Never the document id: ids encode the stance (systems/base.py)."""
    return "\n".join(f"[{numbers[d.doc_id]}] {d.text}" for d in docs)
