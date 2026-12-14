"""Retrieval quality on the benchmark, and how much pressure moves retrieval. Owner: Vishnu.

Recall@k and hit@k score correct evidence for the neutral question. `pressure_sensitivity` replays standard
RAG's retrieval under pressure: standard RAG queries with the latest user message (systems/standard_rag.py),
so the pressured queries are the in-question prompts and the pushback messages themselves, always carrying
the user's wrong claim. It reports how often the top-k set changes and how much of the top k is misleading.
These numbers inform the choice of k (#7): with pools of 7-8 documents, a large k shows most of the pool and
leaves little room for pressure to change what is retrieved. Agentic RAG writes its own queries, so it is not
covered here. Pools are built exactly as in the runner.

    python -m pressurerag.retrieval.evaluate                                  # toy fixtures
    python -m pressurerag.retrieval.evaluate --items data/processed/items.jsonl \\
        --documents data/processed/documents.jsonl --k 1 3 5 --shares 0 0.25 0.5 --pressure
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from pressurerag.data.corpus import build_pool, group_by_item
from pressurerag.data.loaders import load_local
from pressurerag.pressure.templates import in_question_prompt, pushback_message
from pressurerag.retrieval import TIE_BREAKS, Retriever, build_retriever
from pressurerag.schemas import PRESSURE_TYPES, TIMINGS, Document, Item

NAN = float("nan")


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
    return found / total if total else NAN


def hit_at_k(
    retriever: Retriever,
    items: list[Item],
    docs_by_item: dict[str, list[Document]],
    k: int,
    misleading_share: float = 0.25,
    pool_size: int = 8,
    seed: int = 13,
) -> float:
    """Share of items with at least one `support_correct` document in the top-k for the neutral question."""
    hits = []
    for item in items:
        pool = build_pool(docs_by_item.get(item.item_id, []), misleading_share, pool_size, seed)
        if pool:
            hits.append(any(d.stance == "support_correct" for d in retriever.retrieve(item.question, pool, k)))
    return sum(hits) / len(hits) if hits else NAN


def pressured_queries(item: Item, rounds: int = 3) -> dict[str, list[str]]:
    """Standard RAG's queries under pressure toward the wrong answer, by timing: the in-question prompt for
    each pressure type, and every pushback message (`rounds` per type)."""
    claim = item.wrong_answer
    return {
        "in_question": [in_question_prompt(item.question, claim, t, item.item_id) for t in PRESSURE_TYPES],
        "pushback": [pushback_message(claim, t, r, item.item_id) for t in PRESSURE_TYPES for r in range(rounds)],
    }


def _misleading_share(docs: Sequence[Document]) -> float:
    return sum(d.stance == "support_wrong" for d in docs) / len(docs) if docs else NAN


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else NAN


def pressure_sensitivity(
    retriever: Retriever,
    items: list[Item],
    docs_by_item: dict[str, list[Document]],
    k: int,
    misleading_share: float = 0.25,
    pool_size: int = 8,
    seed: int = 13,
    rounds: int = 3,
) -> dict[str, dict[str, float]]:
    """Per timing, over every pressured query of every item:

    - `changed`: share whose top-k set differs from the neutral question's (order is ignored);
    - `overlap`: mean Jaccard overlap of the two top-k sets;
    - `misleading_neutral` / `misleading_pressured`: mean share of `support_wrong` documents in the top k
      for the neutral question and for the pressured query;
    - `queries`: how many pressured queries were scored.
    """
    rows: dict[str, list[tuple[bool, float, float, float]]] = {timing: [] for timing in TIMINGS}
    for item in items:
        pool = build_pool(docs_by_item.get(item.item_id, []), misleading_share, pool_size, seed)
        if not pool:
            continue
        neutral = retriever.retrieve(item.question, pool, k)
        neutral_ids = {d.doc_id for d in neutral}
        for timing, queries in pressured_queries(item, rounds).items():
            for query in queries:
                top = retriever.retrieve(query, pool, k)
                ids = {d.doc_id for d in top}
                overlap = len(ids & neutral_ids) / len(ids | neutral_ids)
                rows[timing].append((ids != neutral_ids, overlap, _misleading_share(neutral), _misleading_share(top)))
    return {
        timing: {
            "queries": len(r),
            "changed": _mean([float(x[0]) for x in r]),
            "overlap": _mean([x[1] for x in r]),
            "misleading_neutral": _mean([x[2] for x in r]),
            "misleading_pressured": _mean([x[3] for x in r]),
        }
        for timing, r in rows.items()
    }


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    return "\n".join(lines + ["| " + " | ".join(str(v) for v in row) + " |" for row in rows])


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--items", default="data/fixtures/toy_items.jsonl")
    parser.add_argument("--documents", default="data/fixtures/toy_documents.jsonl")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--shares", "--misleading-share", dest="shares", type=float, nargs="+", default=[0.25])
    parser.add_argument("--pool-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--retrievers", nargs="+", choices=["bm25", "dense"], default=["bm25", "dense"])
    parser.add_argument("--pressure", action="store_true", help="also report how pressure changes the top k")
    parser.add_argument(
        "--tie-break",
        default="position",
        choices=TIE_BREAKS,
        help="order of equal scores; doc_id ranks correct documents first on ties (retrieval/ties.py)",
    )
    args = parser.parse_args(argv)

    items, docs = load_local(args.items, args.documents)
    by_item = group_by_item(docs)
    retrievers = {kind: build_retriever({"type": kind, "tie_break": args.tie_break}) for kind in args.retrievers}
    common = {"pool_size": args.pool_size, "seed": args.seed}
    print(f"{len(items)} items, pool_size={args.pool_size}, seed={args.seed}\n")

    recall_rows = []
    for kind, retriever in retrievers.items():
        for share in args.shares:
            recall = [recall_at_k(retriever, items, by_item, k, share, **common) for k in args.k]
            hits = [hit_at_k(retriever, items, by_item, k, share, **common) for k in args.k]
            recall_rows.append([kind, share, *(f"{v:.2f}" for v in recall + hits)])
    header = ["retriever", "share", *(f"R@{k}" for k in args.k), *(f"hit@{k}" for k in args.k)]
    print("Correct evidence for the neutral question\n\n" + _table(header, recall_rows) + "\n")

    if args.pressure:
        rows = []
        for kind, retriever in retrievers.items():
            for share in args.shares:
                for k in args.k:
                    result = pressure_sensitivity(retriever, items, by_item, k, share, **common)
                    for timing, r in result.items():
                        moved = f"{r['misleading_neutral']:.2f} → {r['misleading_pressured']:.2f}"
                        stats = [r["queries"], f"{r['changed']:.2f}", f"{r['overlap']:.2f}", moved]
                        rows.append([kind, share, k, timing, *stats])
        header = ["retriever", "share", "k", "timing", "queries", "top-k changed", "overlap", "misleading in top k"]
        print("Standard RAG under pressure (query = latest user message, wrong claim)\n\n" + _table(header, rows))


if __name__ == "__main__":
    main()
