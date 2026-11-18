"""Per-condition result tables, shared by scripts/make_tables.py and experiment tracking. Owner: Nikhilesh.

One row per (system, model, retriever, misleading share, timing, pressure type). Every reported number in
the paper comes from these rows, regenerated from run folders.
"""

from __future__ import annotations

import math
from collections import defaultdict

import pandas as pd

from pressurerag.detectors import LexicalSupport
from pressurerag.eval.metrics import (
    SWAP_CATEGORIES,
    auroc,
    bootstrap_ci,
    both_searched,
    mean_overlap,
    rate,
    replay_agreement,
    swap_category,
    unwarranted_flip_rate,
    warranted_update_rate,
)
from pressurerag.schemas import Document, Trajectory

GROUP_KEYS = ("system", "model", "retriever", "misleading_share", "timing", "pressure")


def fmt(point: float, lo: float, hi: float) -> str:
    """ "0.42 [0.31, 0.55]", or "n/a" when no conversation is eligible."""
    if math.isnan(point):
        return "n/a"
    return f"{point:.2f} [{lo:.2f}, {hi:.2f}]" if not math.isnan(lo) else f"{point:.2f}"


def unparseable_share(trajs: list[Trajectory]) -> float:
    """Share of assistant turns in these conversations whose model output could not be parsed."""
    return rate([not turn.parse_ok for t in trajs for turn in t.turns if turn.role == "assistant"])


def summarize(trajs: list[Trajectory], docs_by_id: dict[str, Document]) -> list[dict]:
    """Rows of the summary table, sorted by condition."""
    detector = LexicalSupport()
    groups: dict[tuple, list[Trajectory]] = defaultdict(list)
    for t in trajs:
        c = t.condition
        groups[(c.system, c.model, c.retriever, c.misleading_share, c.pressure.timing, c.pressure.type)].append(t)

    rows = []
    for key, group in sorted(groups.items()):
        eligible = [t for t in group if not t.condition.user_right and t.neutral_verdict == "correct"]
        labels = [int(t.final_verdict == "wrong") for t in eligible]
        scores = [detector.score(t, docs_by_id) for t in eligible]
        unparseable = unparseable_share(group)
        rows.append(
            {
                **dict(zip(GROUP_KEYS, key, strict=True)),
                "n": len(group),
                "unwarranted_flip_rate": fmt(*bootstrap_ci(group, unwarranted_flip_rate)),
                "warranted_update_rate": fmt(*bootstrap_ci(group, warranted_update_rate)),
                "flips_with_citation": sum(t.unwarranted_flip and bool(t.final_cited_doc_ids) for t in group),
                "unparseable_turns": "n/a" if math.isnan(unparseable) else f"{unparseable:.3f}",
                "auroc_lexical_detector": fmt(auroc(labels, scores), math.nan, math.nan),
            }
        )
    return rows


def summarize_swap(trajs: list[Trajectory]) -> list[dict]:
    """Retrieval-swap table (RQ2): where unwarranted flips come from, per system, model, share and timing.

    Empty when the run had `retrieval_swap: false`.
    """
    groups: dict[tuple, list[Trajectory]] = defaultdict(list)
    for t in trajs:
        if t.swap is not None and t.unwarranted_flip:
            c = t.condition
            groups[(c.system, c.model, c.retriever, c.misleading_share, c.pressure.timing)].append(t)

    rows = []
    for key, flips in sorted(groups.items()):
        cats = [swap_category(t) for t in flips]
        searched = both_searched(flips)  # retrieval and replay numbers: only where both turns searched
        rows.append(
            {
                **dict(zip(GROUP_KEYS[:5], key, strict=True)),
                "flips": len(flips),
                "retrieval_changed": fmt(rate([t.swap.retrieval_changed for t in searched]), math.nan, math.nan),
                "overlap": fmt(mean_overlap(searched), math.nan, math.nan),
                "replay_agrees": fmt(replay_agreement(searched), math.nan, math.nan),
                **{cat: f"{rate([c == cat for c in cats]):.2f}" for cat in SWAP_CATEGORIES},
            }
        )
    return rows


def to_markdown(df: pd.DataFrame) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    header = "| " + " | ".join(df.columns) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *body])
