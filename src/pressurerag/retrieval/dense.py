"""Dense retrieval (e.g. bge or e5 embeddings). Requires the `retrieval` extra.

TODO(Vishnu): embed pool documents once per item (cache by doc_id), embed the query, return top-k by cosine
similarity. Keep the same interface as BM25Retriever so systems and configs need no other changes.
"""

from __future__ import annotations

from pressurerag.schemas import Document


class DenseRetriever:
    name = "dense"

    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5") -> None:
        self.model_name = model_name

    def retrieve(self, query: str, pool: list[Document], k: int) -> list[Document]:
        raise NotImplementedError("TODO(Vishnu): dense retriever (sentence-transformers + cosine / FAISS)")
