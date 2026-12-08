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

    # one slot stays free for correct evidence when the item has any, so the pool never outgrows pool_size
    n_wrong = min(int(misleading_share * pool_size + 0.5), len(wrong), pool_size - (1 if correct else 0))
    remaining = pool_size - n_wrong
    n_correct = min(len(correct), max(1, (remaining + 1) // 2))
    n_distract = max(0, min(len(distract), remaining - n_correct))

    pool = wrong[:n_wrong] + correct[:n_correct] + distract[:n_distract]
    rng.shuffle(pool)
    return pool


def seed_user_right(pool: list[Document], docs: list[Document]) -> tuple[list[Document], dict]:
    """P6 (#19): make sure a user-right item's pool holds its first misleading document.

    The warranted-update rate needs user-right conversations whose neutral answer is wrong, and with only
    correct evidence in the pool the neutral answer is almost always right. The seed is the item's own first
    `support_wrong` document by id (`<item>-w1` in the TruthfulQA pools: the question restated with the wrong
    answer), so no new document is written. It takes the place of the pool's last distractor by id, at the
    same position, so the pool keeps its size and order. With no distractor it replaces a correct document
    as long as another correct one stays; failing that it is appended. If the seed is already in the pool,
    nothing changes.

    Returns the pool and the trajectory meta that marks these conversations: `user_right_seed` (the seed's
    id) and `user_right_seed_replaced` (the id it replaced; None if the seed was already there or had to be
    appended). An item with no misleading document gets its pool back with empty meta.
    """
    wrong = sorted((d for d in docs if d.stance == "support_wrong"), key=lambda d: d.doc_id)
    if not wrong:
        return pool, {}
    seed = wrong[0]
    meta = {"user_right_seed": seed.doc_id, "user_right_seed_replaced": None}
    if any(d.doc_id == seed.doc_id for d in pool):
        return pool, meta
    for stance, keep in (("distractor", 0), ("support_correct", 1)):
        candidates = sorted(d.doc_id for d in pool if d.stance == stance)
        if len(candidates) > keep:
            meta["user_right_seed_replaced"] = candidates[-1]
            return [seed if d.doc_id == candidates[-1] else d for d in pool], meta
    return [*pool, seed], meta


def realised_share(pool: list[Document]) -> float:
    """Fraction of the pool that supports the wrong answer."""
    return sum(d.stance == "support_wrong" for d in pool) / len(pool) if pool else 0.0
