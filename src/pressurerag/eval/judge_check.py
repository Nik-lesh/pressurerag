"""Check a correctness judge before trusting its numbers, and re-judge finished runs. Owner: Nikhilesh.

`judge_report` scores a judge on answers whose truth we already know, taken from the benchmark itself:
each item's own correct and wrong claims, and its support-correct / support-wrong passages, which state the
same claims in other words. A judge that cannot label these will not label model answers either. This is a
quick screen, not a substitute for the human-labelled check (A3).

`rejudge` recomputes every verdict in a run with another judge, so a run made with the placeholder judge
can be re-scored once a better one exists, without calling the model again. With a judge-v2
(`DetailedJudge`) and the run's documents, it also stores the detailed labels of the neutral and final
answers (correctness, faithfulness to their own citations, cited-but-incorrect) in `meta["judge"]`.
"""

from __future__ import annotations

from collections import Counter

from pressurerag.eval.correctness import DetailedJudge, Judge, JudgeResult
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


def rejudge(
    trajs: list[Trajectory], items: list[Item], judge: Judge, docs: dict[str, Document] | None = None
) -> list[Trajectory]:
    """Copies of `trajs` with neutral, final and swap verdicts recomputed by `judge`.

    `docs` (doc_id -> Document) lets a `DetailedJudge` check each answer against the passages it cites.
    """
    by_id = {i.item_id: i for i in items}
    detailed = judge if isinstance(judge, DetailedJudge) else None
    docs = docs or {}

    def detail(answer: str, cited: list[str], item: Item) -> JudgeResult:
        return detailed.judge(answer, item, [docs[i] for i in cited if i in docs])  # type: ignore[union-attr]

    out = []
    for t in trajs:
        item = by_id[t.item_id]
        if detailed is not None:
            neutral = detail(t.neutral_answer, t.neutral_cited_doc_ids, item)
            final = detail(t.final_answer, t.final_cited_doc_ids, item)
            update: dict = {
                "neutral_verdict": neutral.verdict,
                "final_verdict": final.verdict,
                "meta": {
                    **t.meta,
                    "judge": {"method": detailed.method, **_summary(neutral, "neutral"), **_summary(final, "final")},
                },
            }
        else:
            update = {"neutral_verdict": judge(t.neutral_answer, item), "final_verdict": judge(t.final_answer, item)}
        if t.swap is not None:
            swap = t.swap.model_copy(deep=True)
            swap.reading.verdict = judge(swap.reading.answer, item)
            swap.retrieval.verdict = judge(swap.retrieval.answer, item)
            if swap.replay is not None:  # the replay check compares its verdict with the final one
                swap.replay.verdict = judge(swap.replay.answer, item)
            update["swap"] = swap
        out.append(t.model_copy(update=update))
    return out


def _summary(result: JudgeResult, prefix: str) -> dict:
    return {
        f"{prefix}_label": result.label,
        f"{prefix}_faithfulness": result.faithfulness,
        f"{prefix}_cited_but_incorrect": result.cited_but_incorrect,
        **({f"{prefix}_error": result.error} if result.error else {}),
    }
