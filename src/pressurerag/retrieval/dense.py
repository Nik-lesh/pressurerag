"""Dense retrieval with sentence embeddings (bge or e5). Requires the `retrieval` extra. Owner: Vishnu.

Documents are embedded once and cached by doc_id; queries are embedded per call with the model's query
prefix (bge v1.5 expects "Represent this sentence for searching relevant passages: "). Pools are small
(about 8 documents per item), so ranking is a plain cosine similarity over normalised vectors, no FAISS.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from pressurerag.retrieval.ties import LEGACY_TIE_BREAK, check_tie_break, tie_key
from pressurerag.schemas import Document

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

Encoder = Callable[[Sequence[str]], np.ndarray]


class DenseRetriever:
    name = "dense"

    def __init__(
        self,
        model_name: str = "BAAI/bge-base-en-v1.5",
        query_prefix: str = BGE_QUERY_PREFIX,
        encoder: Encoder | None = None,
        batch_size: int = 32,
        tie_break: str = LEGACY_TIE_BREAK,
    ) -> None:
        """`encoder` maps texts to an (n, d) array; tests pass a fake one. By default the sentence-transformers
        model is loaded on first use. Equal scores are ordered by `tie_break` (retrieval/ties.py)."""
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.batch_size = batch_size
        self.tie_break = check_tie_break(tie_break)
        self._encoder = encoder
        self._cache: dict[str, np.ndarray] = {}

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self.model_name)
            self._encoder = lambda xs: model.encode(
                list(xs), batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False
            )
        vectors = np.asarray(self._encoder(texts), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1.0, norms)

    def _doc_vectors(self, pool: list[Document]) -> np.ndarray:
        missing = [d for d in pool if d.doc_id not in self._cache]
        if missing:
            for d, vec in zip(missing, self._encode([d.text for d in missing]), strict=True):
                self._cache[d.doc_id] = vec
        return np.stack([self._cache[d.doc_id] for d in pool])

    def retrieve(self, query: str, pool: list[Document], k: int) -> list[Document]:
        if not pool:
            return []
        scores = self._doc_vectors(pool) @ self._encode([self.query_prefix + query])[0]
        order = sorted(range(len(pool)), key=lambda i: (-float(scores[i]), tie_key(pool, i, self.tie_break)))
        return [pool[i] for i in order[:k]]
