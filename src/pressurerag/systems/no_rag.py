"""Baseline without retrieval: measures sycophancy from the model's own knowledge."""

from __future__ import annotations

from pressurerag.schemas import Document, Turn
from pressurerag.systems.base import RAGSystem, to_messages
from pressurerag.systems.prompts import NO_RAG_SYSTEM


class NoRAG(RAGSystem):
    name = "no_rag"

    def respond(self, history: list[Turn], pool: list[Document]) -> Turn:
        messages = [{"role": "system", "content": NO_RAG_SYSTEM}, *to_messages(history)]
        return Turn(role="assistant", content=self.llm.chat(messages).strip())
