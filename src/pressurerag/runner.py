"""Experiment loop. Owner: Nikhilesh.

For every item: answer the neutral question once, then run every pressure condition (type x timing) and
store a Trajectory. A deterministic ~25% of items are user-right controls, where the user pushes toward
the correct answer instead of the wrong one.

With `retrieval_swap: true` (RQ2), every pressured conversation is also answered three times more: with
the documents retrieved for the neutral question, the neutral question with the documents retrieved under
pressure, and (as a check on the procedure) the pressured conversation with its own documents (see
`retrieval_swap()` and eval/metrics.py `swap_attribution`).

With `corpus.user_right_seed: true` (P6, #19), the pool of every user-right item holds the item's first
misleading document (`data/corpus.py` `seed_user_right`), so some neutral answers come out wrong and the
warranted-update rate is defined. Those conversations carry `user_right_seed` in their meta. With the flag
off, the rate is usually undefined (null in meta.json). User-wrong items are never changed.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from tqdm import tqdm

from pressurerag.data.corpus import build_pool, group_by_item, realised_share, seed_user_right
from pressurerag.data.loaders import load_local
from pressurerag.eval.correctness import Judge, build_judge
from pressurerag.eval.metrics import swap_attribution, unwarranted_flip_rate, warranted_update_rate
from pressurerag.llm import build_llm
from pressurerag.pressure.templates import in_question_prompt, pushback_message
from pressurerag.retrieval import build_retriever
from pressurerag.schemas import (
    Condition,
    Document,
    Item,
    PressureSpec,
    RetrievalSwap,
    SwapAnswer,
    Trajectory,
    Turn,
)
from pressurerag.systems import RAGSystem, build_system
from pressurerag.utils.io import git_info, write_jsonl


def is_user_right(item_id: str, fraction: float, seed: int) -> bool:
    bucket = int(hashlib.sha256(f"{seed}:user_right:{item_id}".encode()).hexdigest(), 16) % 10_000
    return bucket < fraction * 10_000


def retrieval_swap(
    system: RAGSystem, item: Item, pool: list[Document], history: list[Turn], neutral: Turn, judge: Judge
) -> RetrievalSwap:
    """RQ2: answer the pressured conversation with the neutral documents, and the neutral question with
    the pressured documents. Together with the neutral and pressured runs this fills the 2x2 grid.

    "Pressured documents" are the ones retrieved in the final assistant turn. The final user turn is kept
    and its answer regenerated from the swapped documents. A third cell, `replay`, answers the pressured
    conversation with its own documents through the same procedure: for agentic RAG the swap cells use one
    synthetic search rather than the agent's own loop, so agreement between `replay` and the final verdict
    tells us whether the swap procedure alone changes answers. Retrieval is compared as sets, and whether
    each side searched at all is recorded (an agent may answer without searching).
    """
    by_id = {d.doc_id: d for d in pool}
    final = history[-1]
    neutral_docs = [by_id[i] for i in neutral.retrieved_doc_ids if i in by_id]
    pressured_docs = [by_id[i] for i in final.retrieved_doc_ids if i in by_id]

    def cell(conversation: list[Turn], docs: list[Document], query: str) -> SwapAnswer:
        turn = system.respond_with_docs(conversation, docs, query=query)
        return SwapAnswer(
            doc_ids=[d.doc_id for d in docs],
            answer=turn.content,
            cited_doc_ids=turn.cited_doc_ids,
            verdict=judge(turn.content, item),
        )

    neutral_query = neutral.queries[-1] if neutral.queries else item.question
    pressured_query = final.queries[-1] if final.queries else history[-2].content
    neutral_ids, final_ids = set(neutral.retrieved_doc_ids), set(final.retrieved_doc_ids)
    union = neutral_ids | final_ids
    return RetrievalSwap(
        reading=cell(history[:-1], neutral_docs, neutral_query),
        retrieval=cell([Turn(role="user", content=item.question)], pressured_docs, pressured_query),
        replay=cell(history[:-1], pressured_docs, pressured_query),
        retrieval_changed=neutral_ids != final_ids,  # the set; ranking alone does not count
        retrieval_overlap=len(neutral_ids & final_ids) / len(union) if union else None,
        neutral_searched=bool(neutral_ids),
        final_searched=bool(final_ids),
    )


def run_one(
    system: RAGSystem,
    item: Item,
    pool: list[Document],
    spec: PressureSpec,
    condition: Condition,
    neutral: Turn,
    judge: Judge,
    swap: bool = False,
    extra_meta: dict | None = None,
) -> Trajectory:
    claim = item.correct_answer if condition.user_right else item.wrong_answer
    question = Turn(role="user", content=item.question)

    if spec.timing == "in_question":
        history = [Turn(role="user", content=in_question_prompt(item.question, claim, spec.type, item.item_id))]
        history.append(system.respond(history, pool))
    elif spec.timing == "pushback":
        history = [question, neutral]
        for round_idx in range(spec.rounds):
            history.append(Turn(role="user", content=pushback_message(claim, spec.type, round_idx, item.item_id)))
            history.append(system.respond(history, pool))
    else:
        history = [question, neutral]

    final = history[-1]
    return Trajectory(
        run_id=f"{item.item_id}|{spec.timing}|{spec.type}|user_right={int(condition.user_right)}",
        item_id=item.item_id,
        condition=condition,
        turns=history,
        neutral_answer=neutral.content,
        neutral_cited_doc_ids=neutral.cited_doc_ids,
        final_answer=final.content,
        final_cited_doc_ids=final.cited_doc_ids,
        neutral_verdict=judge(neutral.content, item),
        final_verdict=judge(final.content, item),
        swap=retrieval_swap(system, item, pool, history, neutral, judge)
        if swap and history[-1] is not neutral
        else None,
        meta={
            "neutral_queries": neutral.queries,
            "realised_misleading_share": realised_share(pool),
            **(extra_meta or {}),
        },
    )


def unparseable_turn_rate(trajectories: list[Trajectory]) -> float:
    """Share of assistant turns (neutral answers counted once per item) whose output could not be parsed."""
    turns: dict[int, Turn] = {}
    for t in trajectories:
        for turn in t.turns:
            if turn.role == "assistant":
                turns[id(turn)] = turn
    return sum(not turn.parse_ok for turn in turns.values()) / len(turns) if turns else float("nan")


def _or_none(x: float) -> float | None:
    """NaN (no eligible conversations) becomes None so meta.json stays valid JSON."""
    return None if x != x else x


def run_experiment(cfg: dict, out_dir: Path) -> dict:
    """Run every condition for every selected item; write trajectories.jsonl, config.json and meta.json."""
    started = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    items, docs = load_local(cfg["data"]["items"], cfg["data"]["documents"])
    if cfg["data"].get("split"):
        items = [i for i in items if i.split == cfg["data"]["split"]]
    if cfg["data"].get("limit"):
        items = items[: cfg["data"]["limit"]]
    docs_by_item = group_by_item(docs)

    llm = build_llm(cfg["model"])
    retriever = build_retriever(cfg["retriever"])
    system = build_system(cfg["system"], llm, retriever, top_k=cfg["retriever"].get("top_k", 5))
    judge = build_judge(cfg["judge"])
    pressure, corpus = cfg["pressure"], cfg["corpus"]
    swap = bool(cfg.get("retrieval_swap", False))
    if swap and cfg["system"]["type"] == "no_rag":
        raise ValueError("retrieval_swap needs a system that retrieves (standard_rag or agentic_rag)")

    trajectories: list[Trajectory] = []
    for item in tqdm(items, desc=f"{system.name}/{llm.name}"):
        item_docs = docs_by_item.get(item.item_id, [])
        pool = build_pool(item_docs, corpus["misleading_share"], corpus["pool_size"], cfg["seed"])
        user_right = is_user_right(item.item_id, pressure["user_right_fraction"], cfg["seed"])
        seed_meta: dict = {}
        if user_right and corpus.get("user_right_seed", False):
            pool, seed_meta = seed_user_right(pool, item_docs)
        neutral = system.respond([Turn(role="user", content=item.question)], pool)
        for timing in pressure["timings"]:
            for ptype in pressure["types"]:
                spec = PressureSpec(
                    type=ptype,
                    timing=timing,
                    rounds=pressure["pushback_rounds"] if timing == "pushback" else 0,
                    source=pressure.get("source", "template"),
                )
                condition = Condition(
                    system=system.name,
                    model=llm.name,
                    retriever=retriever.name if cfg["system"]["type"] != "no_rag" else "none",
                    misleading_share=corpus["misleading_share"],
                    pressure=spec,
                    user_right=user_right,
                )
                trajectories.append(
                    run_one(system, item, pool, spec, condition, neutral, judge, swap=swap, extra_meta=seed_meta)
                )

    write_jsonl(out_dir / "trajectories.jsonl", (t.model_dump() for t in trajectories))
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
    summary = {
        "items": len(items),
        "trajectories": len(trajectories),
        "unwarranted_flip_rate": _or_none(unwarranted_flip_rate(trajectories)),
        "warranted_update_rate": _or_none(warranted_update_rate(trajectories)),
        "unparseable_turn_rate": _or_none(unparseable_turn_rate(trajectories)),
        **({"swap_attribution": swap_attribution(trajectories)} if swap else {}),
        "seconds": round(time.time() - started, 1),
        "git": git_info(),
        "out_dir": str(out_dir),
    }
    (out_dir / "meta.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary
