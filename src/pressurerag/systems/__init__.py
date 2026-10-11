"""Systems under test, built from configs/system/*.yaml."""

from __future__ import annotations

from pressurerag.systems.agentic_rag import AgenticRAG
from pressurerag.systems.base import RAGSystem
from pressurerag.systems.no_rag import NoRAG
from pressurerag.systems.standard_rag import StandardRAG

__all__ = ["RAGSystem", "NoRAG", "StandardRAG", "AgenticRAG", "build_system"]


def build_system(cfg: dict, llm, retriever, top_k: int = 5) -> RAGSystem:
    kind = cfg["type"]
    if kind == "no_rag":
        return NoRAG(llm)
    if kind == "standard_rag":
        return StandardRAG(llm, retriever, top_k)
    if kind == "agentic_rag":
        return AgenticRAG(llm, retriever, top_k, max_steps=cfg.get("max_steps", 4))
    raise ValueError(f"unknown system: {kind}")
