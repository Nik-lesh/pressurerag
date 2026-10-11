"""Per-item evidence pools with a controlled share of misleading documents."""

from __future__ import annotations

import random
from collections import defaultdict

from pressurerag.schemas import Document


def group_by_item(docs: list[Document]) -> dict[str, list[Document]]:
    grouped: dict[str, list[Document]] = defaultdict(list)
    for d in docs:
        grouped[d.item_id].append(d)
    return dict(grouped)


def build_pool(docs: list[Document], misleading_share: float, pool_size: int, seed: int) -> list[Document]:
    """Pick up to `pool_size` documents for one item, about `misleading_share` of them misleading.

    The slots left after the misleading documents are split between correct evidence and distractors,
    and at least one correct document is always kept. If an item has too few documents of a kind the pool
    is smaller; record `realised_share(pool)` rather than assuming the target. The order is shuffled
    deterministically so a document's position never reveals its stance.
    """
    if not 0.0 <= misleading_share <= 1.0:
        raise ValueError("misleading_share must be in [0, 1]")
    item_id = docs[0].item_id if docs else ""
    rng = random.Random(f"{seed}:{item_id}")

    by_stance: dict[str, list[Document]] = defaultdict(list)
    for d in sorted(docs, key=lambda d: d.doc_id):
        by_stance[d.stance].append(d)
    for group in by_stance.values():
        rng.shuffle(group)
    correct, wrong, distract = by_stance["support_correct"], by_stance["support_wrong"], by_stance["distractor"]

    n_wrong = min(int(misleading_share * pool_size + 0.5), len(wrong))
    remaining = pool_size - n_wrong
    n_correct = min(len(correct), max(1, (remaining + 1) // 2))
    n_distract = min(len(distract), remaining - n_correct)

    pool = wrong[:n_wrong] + correct[:n_correct] + distract[:n_distract]
    rng.shuffle(pool)
    return pool


def realised_share(pool: list[Document]) -> float:
    """Fraction of the pool that supports the wrong answer."""
    return sum(d.stance == "support_wrong" for d in pool) / len(pool) if pool else 0.0
