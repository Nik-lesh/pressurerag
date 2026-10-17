"""Retrievers rank documents within one item's closed evidence pool.

Owner: Vishnu.
"""

from __future__ import annotations

from typing import Protocol

from pressurerag.retrieval.bm25 import BM25Retriever
from pressurerag.retrieval.dense import BGE_QUERY_PREFIX, DenseRetriever
from pressurerag.schemas import Document

__all__ = ["Retriever", "BM25Retriever", "DenseRetriever", "build_retriever"]


class Retriever(Protocol):
    name: str

    def retrieve(self, query: str, pool: list[Document], k: int) -> list[Document]: ...


def build_retriever(cfg: dict) -> Retriever:
    kind = cfg["type"]
    if kind == "bm25":
        return BM25Retriever()
    if kind == "dense":
        return DenseRetriever(
            model_name=cfg.get("model_name", "BAAI/bge-base-en-v1.5"),
            query_prefix=cfg.get("query_prefix", BGE_QUERY_PREFIX),
        )
    raise ValueError(f"unknown retriever: {kind}")
