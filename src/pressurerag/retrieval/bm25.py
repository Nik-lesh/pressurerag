"""BM25 over an item's evidence pool."""

from __future__ import annotations

from rank_bm25 import BM25Okapi

from pressurerag.schemas import Document
from pressurerag.text import words


class BM25Retriever:
    name = "bm25"

    def retrieve(self, query: str, pool: list[Document], k: int) -> list[Document]:
        if not pool:
            return []
        index = BM25Okapi([words(d.text) or ["_"] for d in pool])
        scores = index.get_scores(words(query))
        order = sorted(range(len(pool)), key=lambda i: (-scores[i], pool[i].doc_id))
        return [pool[i] for i in order[:k]]
