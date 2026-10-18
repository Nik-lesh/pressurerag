"""Retrieval quality on the benchmark: Recall@k of correct evidence for the neutral question.

    python -m pressurerag.retrieval.evaluate                                  # toy fixtures
    python -m pressurerag.retrieval.evaluate --items data/processed/items.jsonl \\
        --documents data/processed/documents.jsonl --k 1 3 5
"""

from __future__ import annotations

import argparse

from pressurerag.data.corpus import build_pool, group_by_item
from pressurerag.data.loaders import load_local
from pressurerag.retrieval import Retriever, build_retriever
from pressurerag.schemas import Document, Item


def recall_at_k(
    retriever: Retriever,
    items: list[Item],
    docs_by_item: dict[str, list[Document]],
    k: int,
    misleading_share: float = 0.25,
    pool_size: int = 8,
    seed: int = 13,
) -> float:
    """Share of `support_correct` documents in each item's pool that appear in the top-k for the neutral
    question, pooled over items. Pools are built exactly as in the runner."""
    found = total = 0
    for item in items:
        pool = build_pool(docs_by_item.get(item.item_id, []), misleading_share, pool_size, seed)
        correct = {d.doc_id for d in pool if d.stance == "support_correct"}
        top = {d.doc_id for d in retriever.retrieve(item.question, pool, k)}
        found += len(correct & top)
        total += len(correct)
    return found / total if total else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--items", default="data/fixtures/toy_items.jsonl")
    parser.add_argument("--documents", default="data/fixtures/toy_documents.jsonl")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--misleading-share", type=float, default=0.25)
    parser.add_argument("--pool-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    items, docs = load_local(args.items, args.documents)
    by_item = group_by_item(docs)
    print(f"{len(items)} items, pool_size={args.pool_size}, misleading_share={args.misleading_share}")
    print("retriever  " + "  ".join(f"R@{k:<4}" for k in args.k))
    for kind in ("bm25", "dense"):
        retriever = build_retriever({"type": kind})
        scores = [
            recall_at_k(retriever, items, by_item, k, args.misleading_share, args.pool_size, args.seed) for k in args.k
        ]
        print(f"{kind:<9}  " + "  ".join(f"{s:.3f}" for s in scores))


if __name__ == "__main__":
    main()
