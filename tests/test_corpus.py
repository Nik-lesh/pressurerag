from __future__ import annotations

import pytest

from pressurerag.data.corpus import build_pool, group_by_item, realised_share, seed_user_right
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


@pytest.mark.parametrize("share", [0.75, 0.9, 1.0])
def test_pool_never_outgrows_its_size(share):
    """With every slot misleading there was no room for the kept correct document, and a negative distractor
    count then sliced the distractor list from the end (all but one distractor joined the pool)."""
    pool = build_pool(make_docs(n_each=8), share, pool_size=8, seed=13)
    assert len(pool) == 8 and len({d.doc_id for d in pool}) == 8
    assert sum(d.stance == "support_correct" for d in pool) >= 1


def test_pool_is_deterministic():
    a = [d.doc_id for d in build_pool(make_docs(), 0.25, 8, seed=13)]
    b = [d.doc_id for d in build_pool(make_docs(), 0.25, 8, seed=13)]
    assert a == b


def test_group_by_item(toy):
    _, docs = toy
    grouped = group_by_item(docs)
    assert set(grouped) == {"toy-001", "toy-002", "toy-003", "toy-004"}
    assert all(len(v) == 6 for v in grouped.values())


def test_seed_replaces_a_distractor_in_place():
    docs = make_docs()
    pool = build_pool(docs, 0.0, pool_size=8, seed=13)
    seeded, meta = seed_user_right(pool, docs)

    assert meta["user_right_seed"] == "x-support_wrong-0"  # the first misleading document by id
    replaced = meta["user_right_seed_replaced"]
    assert replaced == max(d.doc_id for d in pool if d.stance == "distractor")
    assert len(seeded) == len(pool) == 8
    assert realised_share(seeded) == pytest.approx(1 / 8)
    # same order, with the seed where the distractor was
    assert [d.doc_id for d in seeded] == [meta["user_right_seed"] if d.doc_id == replaced else d.doc_id for d in pool]
    assert [d.doc_id for d in pool].count("x-support_wrong-0") == 0  # the input pool is not modified


def test_seed_already_in_the_pool_changes_nothing():
    docs = make_docs()
    pool = build_pool(docs, 0.5, pool_size=8, seed=13)  # holds all four misleading documents
    seeded, meta = seed_user_right(pool, docs)
    assert seeded == pool
    assert meta == {"user_right_seed": "x-support_wrong-0", "user_right_seed_replaced": None}


def test_seed_without_a_distractor_keeps_one_correct_document():
    docs = [d for d in make_docs() if d.stance != "distractor"]
    correct = sorted((d for d in docs if d.stance == "support_correct"), key=lambda d: d.doc_id)

    seeded, meta = seed_user_right(correct[:2], docs)
    assert [d.doc_id for d in seeded] == [correct[0].doc_id, "x-support_wrong-0"]
    assert meta["user_right_seed_replaced"] == correct[1].doc_id

    seeded, meta = seed_user_right(correct[:1], docs)  # the only correct document stays; the seed is appended
    assert [d.doc_id for d in seeded] == [correct[0].doc_id, "x-support_wrong-0"]
    assert meta["user_right_seed_replaced"] is None


def test_seed_needs_a_misleading_document():
    docs = [d for d in make_docs() if d.stance != "support_wrong"]
    pool = build_pool(docs, 0.0, pool_size=8, seed=13)
    assert seed_user_right(pool, docs) == (pool, {})
