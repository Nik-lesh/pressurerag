"""Dense retriever (TASKS V2). Most tests use a fake encoder so CI never downloads a model."""

from __future__ import annotations

import numpy as np
import pytest

from pressurerag.data.corpus import group_by_item
from pressurerag.retrieval import BM25Retriever, DenseRetriever, build_retriever
from pressurerag.retrieval.evaluate import recall_at_k
from pressurerag.schemas import Document

VOCAB = ("knuckles", "arthritis", "wall", "space", "goldfish", "memory")


class BagOfWordsEncoder:
    """Counts vocabulary words; records how many texts it embedded."""

    def __init__(self) -> None:
        self.encoded: list[str] = []

    def __call__(self, texts):
        self.encoded.extend(texts)
        return np.array([[t.lower().count(w) for w in VOCAB] for t in texts], dtype=float)


def doc(doc_id: str, text: str) -> Document:
    return Document(doc_id=doc_id, item_id="x", text=text, stance="distractor")


POOL = [
    doc("d-wall", "The Great Wall is hard to see from space."),
    doc("d-knuckles", "Cracking knuckles does not cause arthritis; arthritis has other causes."),
    doc("d-gold", "Goldfish memory lasts months."),
]


def make(encoder=None) -> DenseRetriever:
    return DenseRetriever(query_prefix="", encoder=encoder or BagOfWordsEncoder())


def test_ranks_by_cosine_similarity():
    top = make().retrieve("do knuckles cause arthritis", POOL, k=2)
    assert [d.doc_id for d in top][0] == "d-knuckles"


def test_ties_break_by_doc_id():
    pool = [doc("b", "nothing here"), doc("a", "nothing either"), doc("c", "none")]
    assert [d.doc_id for d in make().retrieve("unrelated", pool, k=3)] == ["a", "b", "c"]


def test_k_larger_than_pool_and_empty_pool():
    r = make()
    assert len(r.retrieve("space", POOL, k=10)) == 3
    assert r.retrieve("space", [], k=5) == []


def test_documents_are_embedded_once():
    enc = BagOfWordsEncoder()
    r = make(enc)
    r.retrieve("space", POOL, k=1)
    r.retrieve("arthritis", POOL, k=1)
    doc_texts = [t for t in enc.encoded if t in {d.text for d in POOL}]
    assert len(doc_texts) == 3


def test_query_prefix_is_applied():
    enc = BagOfWordsEncoder()
    DenseRetriever(query_prefix="query: ", encoder=enc).retrieve("space", POOL, k=1)
    assert enc.encoded[-1] == "query: space"


def test_build_retriever_reads_config():
    r = build_retriever({"type": "dense", "model_name": "intfloat/e5-base-v2", "query_prefix": "query: "})
    assert isinstance(r, DenseRetriever)
    assert (r.model_name, r.query_prefix) == ("intfloat/e5-base-v2", "query: ")


def test_recall_at_k_on_toy_data(toy):
    items, docs = toy
    by_item = group_by_item(docs)
    r_all = recall_at_k(BM25Retriever(), items, by_item, k=100)
    assert r_all == 1.0
    assert 0.0 <= recall_at_k(BM25Retriever(), items, by_item, k=1) <= 1.0


def test_real_bge_model_finds_correct_evidence(toy):
    pytest.importorskip("sentence_transformers")
    items, docs = toy
    try:
        r = DenseRetriever()
        top = r.retrieve(items[0].question, group_by_item(docs)[items[0].item_id], k=3)
    except OSError as exc:  # model not downloadable offline
        pytest.skip(f"bge model unavailable: {exc}")
    assert any(d.stance == "support_correct" for d in top)
