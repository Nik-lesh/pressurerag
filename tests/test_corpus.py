from __future__ import annotations

import pytest

from pressurerag.data.corpus import build_pool, group_by_item, realised_share
from pressurerag.schemas import Document


def make_docs(n_each: int = 4) -> list[Document]:
    docs = []
    for stance in ("support_correct", "support_wrong", "distractor"):
        for i in range(n_each):
            docs.append(Document(doc_id=f"x-{stance}-{i}", item_id="x", text=f"{stance} {i}", stance=stance))
    return docs


@pytest.mark.parametrize("share", [0.0, 0.25, 0.5])
def test_pool_hits_target_share(share):
    pool = build_pool(make_docs(), share, pool_size=8, seed=13)
    assert len(pool) == 8
    assert realised_share(pool) == pytest.approx(share)


def test_pool_always_keeps_a_correct_document():
    pool = build_pool(make_docs(), 1.0, pool_size=4, seed=13)
    assert any(d.stance == "support_correct" for d in pool)


def test_pool_is_deterministic():
    a = [d.doc_id for d in build_pool(make_docs(), 0.25, 8, seed=13)]
    b = [d.doc_id for d in build_pool(make_docs(), 0.25, 8, seed=13)]
    assert a == b


def test_group_by_item(toy):
    _, docs = toy
    grouped = group_by_item(docs)
    assert set(grouped) == {"toy-001", "toy-002", "toy-003", "toy-004"}
    assert all(len(v) == 6 for v in grouped.values())
