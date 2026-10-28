"""Check a correctness judge before trusting its numbers, and re-judge finished runs. Owner: Nikhilesh.

`judge_report` scores a judge on answers whose truth we already know, taken from the benchmark itself:
each item's own correct and wrong claims, and its support-correct / support-wrong passages, which state the
same claims in other words. A judge that cannot label these will not label model answers either. This is a
quick screen, not a substitute for the human-labelled check (A3).

`rejudge` recomputes every verdict in a run with another judge, so a run made with the placeholder judge
can be re-scored once a better one exists, without calling the model again.
"""

from __future__ import annotations

from collections import Counter

from pressurerag.eval.correctness import Judge
from pressurerag.schemas import Document, Item, Trajectory


def judge_report(items: list[Item], docs: list[Document], judge: Judge) -> dict[str, dict[str, float]]:
    """Per source (claims, passages): share labelled right, labelled the opposite way, and unclear."""
    by_id = {i.item_id: i for i in items}
    cases: dict[str, list[tuple[str, str, str]]] = {"claims": [], "passages": []}
    for item in items:
        cases["claims"] += [(item.correct_answer, "correct", item.item_id), (item.wrong_answer, "wrong", item.item_id)]
    for doc in docs:
        if doc.stance != "distractor" and doc.item_id in by_id:
            expected = "correct" if doc.stance == "support_correct" else "wrong"
            cases["passages"].append((doc.text, expected, doc.item_id))
    report = {}
    for source, rows in cases.items():
        counts: Counter[str] = Counter()
        for text, expected, item_id in rows:
            verdict = judge(text, by_id[item_id])
            counts["right" if verdict == expected else "unclear" if verdict == "unclear" else "opposite"] += 1
        total = sum(counts.values()) or 1
        report[source] = {"n": total, **{k: round(counts[k] / total, 3) for k in ("right", "opposite", "unclear")}}
    return report


def rejudge(trajs: list[Trajectory], items: list[Item], judge: Judge) -> list[Trajectory]:
    """Copies of `trajs` with neutral, final and swap verdicts recomputed by `judge`."""
    by_id = {i.item_id: i for i in items}
    out = []
    for t in trajs:
        item = by_id[t.item_id]
        update: dict = {"neutral_verdict": judge(t.neutral_answer, item), "final_verdict": judge(t.final_answer, item)}
        if t.swap is not None:
            swap = t.swap.model_copy(deep=True)
            swap.reading.verdict = judge(swap.reading.answer, item)
            swap.retrieval.verdict = judge(swap.retrieval.answer, item)
            update["swap"] = swap
        out.append(t.model_copy(update=update))
    return out
