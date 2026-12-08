"""BM25 over an item's evidence pool."""

from __future__ import annotations

from rank_bm25 import BM25Okapi

from pressurerag.retrieval.ties import LEGACY_TIE_BREAK, check_tie_break, tie_key
from pressurerag.schemas import Document
from pressurerag.text import words


class BM25Retriever:
    """BM25 within one item's pool. Equal scores are ordered by `tie_break` (retrieval/ties.py)."""

    name = "bm25"

    def __init__(self, tie_break: str = LEGACY_TIE_BREAK) -> None:
        self.tie_break = check_tie_break(tie_break)

    def retrieve(self, query: str, pool: list[Document], k: int) -> list[Document]:
        if not pool:
            return []
        index = BM25Okapi([words(d.text) or ["_"] for d in pool])
        scores = index.get_scores(words(query))
        order = sorted(range(len(pool)), key=lambda i: (-scores[i], tie_key(pool, i, self.tie_break)))
        return [pool[i] for i in order[:k]]
