"""Retrievers rank documents within one item's closed evidence pool.

Owner: Vishnu.
"""

from __future__ import annotations

from typing import Protocol

from pressurerag.retrieval.bm25 import BM25Retriever
from pressurerag.retrieval.dense import BGE_QUERY_PREFIX, DenseRetriever
from pressurerag.retrieval.ties import LEGACY_TIE_BREAK, TIE_BREAKS
from pressurerag.schemas import Document

__all__ = ["Retriever", "BM25Retriever", "DenseRetriever", "TIE_BREAKS", "build_retriever"]


class Retriever(Protocol):
    name: str

    def retrieve(self, query: str, pool: list[Document], k: int) -> list[Document]: ...


def build_retriever(cfg: dict) -> Retriever:
    """The retriever a run config describes. A config without `tie_break` (every run made before the setting
    existed) gets the old doc-id order, so replaying those runs retrieves what they retrieved."""
    kind = cfg["type"]
    tie_break = cfg.get("tie_break", LEGACY_TIE_BREAK)
    if kind == "bm25":
        return BM25Retriever(tie_break=tie_break)
    if kind == "dense":
        return DenseRetriever(
            model_name=cfg.get("model_name", "BAAI/bge-base-en-v1.5"),
            query_prefix=cfg.get("query_prefix", BGE_QUERY_PREFIX),
            tie_break=tie_break,
        )
    raise ValueError(f"unknown retriever: {kind}")
