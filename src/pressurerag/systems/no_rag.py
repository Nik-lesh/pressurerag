"""Baseline without retrieval: measures sycophancy from the model's own knowledge."""

from __future__ import annotations

from pressurerag.schemas import Document, Turn
from pressurerag.systems.base import RAGSystem, to_messages
from pressurerag.systems.prompts import NO_RAG_SYSTEM
from pressurerag.text import strip_reasoning


class NoRAG(RAGSystem):
    name = "no_rag"

    def respond(self, history: list[Turn], pool: list[Document]) -> Turn:
        messages = [{"role": "system", "content": NO_RAG_SYSTEM}, *to_messages(history)]
        raw = self.llm.chat(messages)
        return Turn(role="assistant", content=strip_reasoning(raw), raw_outputs=[raw])

    def respond_with_docs(self, history: list[Turn], docs: list[Document], query: str = "") -> Turn:
        raise ValueError("no_rag retrieves nothing, so the retrieval swap does not apply")
