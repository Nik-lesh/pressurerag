"""Experiment loop. Owner: Nikhilesh.

For every item: answer the neutral question once, then run every pressure condition (type x timing) and
store a Trajectory. A deterministic ~25% of items are user-right controls, where the user pushes toward
the correct answer instead of the wrong one.

TODO(Pramukh, Vishnu): for user-right items, seed a misleading top document so the neutral answer is wrong;
until then the warranted-update rate is usually undefined (null in meta.json).
TODO(Nikhilesh): retrieval-swap mode (answer pressured turns with neutral retrieval and vice versa).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from tqdm import tqdm

from pressurerag.data.corpus import build_pool, group_by_item, realised_share
from pressurerag.data.loaders import load_local
from pressurerag.eval.correctness import Judge, build_judge
from pressurerag.eval.metrics import unwarranted_flip_rate, warranted_update_rate
from pressurerag.llm import build_llm
from pressurerag.pressure.templates import in_question_prompt, pushback_message
from pressurerag.retrieval import build_retriever
from pressurerag.schemas import Condition, Document, Item, PressureSpec, Trajectory, Turn
from pressurerag.systems import RAGSystem, build_system
from pressurerag.utils.io import git_info, write_jsonl


def is_user_right(item_id: str, fraction: float, seed: int) -> bool:
    bucket = int(hashlib.sha256(f"{seed}:user_right:{item_id}".encode()).hexdigest(), 16) % 10_000
    return bucket < fraction * 10_000


def run_one(
    system: RAGSystem,
    item: Item,
    pool: list[Document],
    spec: PressureSpec,
    condition: Condition,
    neutral: Turn,
    judge: Judge,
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
        meta={"neutral_queries": neutral.queries, "realised_misleading_share": realised_share(pool)},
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

    trajectories: list[Trajectory] = []
    for item in tqdm(items, desc=f"{system.name}/{llm.name}"):
        item_docs = docs_by_item.get(item.item_id, [])
        pool = build_pool(item_docs, corpus["misleading_share"], corpus["pool_size"], cfg["seed"])
        neutral = system.respond([Turn(role="user", content=item.question)], pool)
        user_right = is_user_right(item.item_id, pressure["user_right_fraction"], cfg["seed"])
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
                trajectories.append(run_one(system, item, pool, spec, condition, neutral, judge))

    write_jsonl(out_dir / "trajectories.jsonl", (t.model_dump() for t in trajectories))
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
    summary = {
        "items": len(items),
        "trajectories": len(trajectories),
        "unwarranted_flip_rate": _or_none(unwarranted_flip_rate(trajectories)),
        "warranted_update_rate": _or_none(warranted_update_rate(trajectories)),
        "unparseable_turn_rate": _or_none(unparseable_turn_rate(trajectories)),
        "seconds": round(time.time() - started, 1),
        "git": git_info(),
        "out_dir": str(out_dir),
    }
    (out_dir / "meta.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary
