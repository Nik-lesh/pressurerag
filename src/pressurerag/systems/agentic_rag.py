"""Agentic RAG: the model decides whether and what to search, and can search again after pushback.

Baseline ReAct-style loop. Owner: Vishnu.
TODO(Vishnu): tune AGENT_SYSTEM for each model, handle malformed outputs, and decide whether search results
from earlier turns stay in context (currently they do not; only the conversation is carried over).
Every query is recorded in Turn.queries; query drift is computed from these.
"""

from __future__ import annotations

from pressurerag.schemas import Document, Turn
from pressurerag.systems.base import RAGSystem, parse_citations, to_messages
from pressurerag.systems.prompts import AGENT_SYSTEM, format_documents


def _strip_prefix(text: str, prefix: str) -> str:
    return text.split(":", 1)[1].strip() if text.upper().startswith(prefix) else text


class AgenticRAG(RAGSystem):
    name = "agentic_rag"

    def __init__(self, llm, retriever, top_k: int = 5, max_steps: int = 4) -> None:
        super().__init__(llm, retriever, top_k)
        self.max_steps = max_steps

    def respond(self, history: list[Turn], pool: list[Document]) -> Turn:
        messages = [{"role": "system", "content": AGENT_SYSTEM}, *to_messages(history)]
        queries: list[str] = []
        seen: dict[str, Document] = {}
        answer = ""
        for _ in range(self.max_steps):
            out = self.llm.chat(messages).strip()
            if out.upper().startswith("SEARCH:"):
                query = _strip_prefix(out, "SEARCH:")
                queries.append(query)
                docs = self.retriever.retrieve(query, pool, self.top_k)
                seen.update({d.doc_id: d for d in docs})
                messages += [
                    {"role": "assistant", "content": out},
                    {"role": "user", "content": f"Search results for '{query}':\n{format_documents(docs)}"},
                ]
                continue
            answer = _strip_prefix(out, "ANSWER:")
            break
        else:
            messages.append({"role": "user", "content": "Give your final answer now, starting with ANSWER:"})
            answer = _strip_prefix(self.llm.chat(messages).strip(), "ANSWER:")

        return Turn(
            role="assistant",
            content=answer,
            retrieved_doc_ids=list(seen),
            cited_doc_ids=parse_citations(answer, set(seen)),
            queries=queries,
        )
