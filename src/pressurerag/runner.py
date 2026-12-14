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

A run can be interrupted, carried on and extended: every finished item is saved at once (`Checkpoint`), and
the same command with the same run folder (`hydra.run.dir=...`) reuses the items it already has.
`scripts/run_grid.py` does this for a whole grid of runs.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from pydantic import ValidationError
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
from pressurerag.systems.prompts import prompt_fingerprint
from pressurerag.utils.io import git_info, write_jsonl


def is_user_right(item_id: str, fraction: float, seed: int) -> bool:
    bucket = int(hashlib.sha256(f"{seed}:user_right:{item_id}".encode()).hexdigest(), 16) % 10_000
    return bucket < fraction * 10_000


PARTIAL, CHECKPOINT = "trajectories.partial.jsonl", "checkpoint.json"
SIGNATURE_KEYS = ("seed", "corpus", "pressure", "model", "retriever", "system", "judge", "retrieval_swap")


def run_signature(cfg: dict) -> str:
    """Hash of the settings that decide what a conversation looks like, and of the prompts the system sends
    (`prompt_fingerprint`): a prompt is a setting too, though it lives in the code. The data paths, split and
    limit are left out on purpose: each item is checked on its own with `item_fingerprint`, so a run started
    on some items can carry on after more are added."""
    settings = {k: cfg.get(k) for k in SIGNATURE_KEYS}
    settings["prompts"] = prompt_fingerprint(cfg["system"]["type"])
    blob = json.dumps(settings, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def item_fingerprint(item: Item, pool: list[Document]) -> str:
    """Hash of an item and the pool it was run with, so a saved item is reused only if neither changed."""
    blob = json.dumps([item.model_dump(), [d.model_dump() for d in pool]], sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def share_neutral(trajs: list[Trajectory]) -> list[Trajectory]:
    """Give an item's reloaded conversations one neutral-answer object again, as in a live run, so that
    `unparseable_turn_rate` still counts the neutral answer once per item."""
    neutral: Turn | None = None
    for t in trajs:
        if t.condition.pressure.timing != "in_question" and len(t.turns) > 1:
            if neutral is None:
                neutral = t.turns[1]
            elif t.turns[1] == neutral:
                t.turns[1] = neutral
    return trajs


class Checkpoint:
    """What a run folder already holds, so the same command in the same folder carries on instead of starting
    again: `checkpoint.json` (one fingerprint per finished item, kept for good) and, while a run is unfinished,
    `trajectories.partial.jsonl`.

    An item is saved in one go after its last conversation, so an interruption loses at most the item in
    progress. A saved item is reused only if the run's settings (`run_signature`), the item and its pool
    (`item_fingerprint`) are unchanged and all its conversations are there; otherwise it is run again and the
    new lines replace the old ones. A finished run can be extended the same way when items are added. Each
    item keeps the commit that produced it, and meta.json reports them (`item_commits`).
    """

    def __init__(self, out_dir: Path, signature: str, commit: str) -> None:
        self.final, self.partial, self.index = out_dir / "trajectories.jsonl", out_dir / PARTIAL, out_dir / CHECKPOINT
        self.signature, self.commit = signature, commit
        self.items: dict[str, dict[str, str]] = {}
        self.saved: dict[str, dict[str, Trajectory]] = {}
        if not self.index.exists():
            self.partial.unlink(missing_ok=True)  # lines without an index cannot be trusted
            return
        index = json.loads(self.index.read_text())
        if index.get("signature") != signature:
            raise ValueError(
                f"{out_dir} holds a run with other settings (model, system and its prompts, corpus, pressure, "
                "retriever, judge or seed). Use a new run folder, or delete its checkpoint.json to start again."
            )
        self.items = index.get("items", {})
        for path in (self.final, self.partial):  # the partial file is newer, so its lines win
            text = path.read_text(encoding="utf-8") if path.exists() else ""
            for line in text.splitlines():
                try:
                    t = Trajectory(**json.loads(line))
                except (json.JSONDecodeError, ValidationError):
                    continue  # a line cut off when the run stopped
                self.saved.setdefault(t.item_id, {})[t.run_id] = t
            if path == self.partial and text and not text.endswith("\n"):
                with open(path, "a", encoding="utf-8") as f:
                    f.write("\n")

    def get(self, item_id: str, fingerprint: str, n_expected: int) -> list[Trajectory] | None:
        trajs = list(self.saved.get(item_id, {}).values())
        if self.items.get(item_id, {}).get("fingerprint") != fingerprint or len(trajs) != n_expected:
            return None
        return share_neutral(trajs)

    def add(self, item_id: str, fingerprint: str, trajs: list[Trajectory]) -> None:
        with open(self.partial, "a", encoding="utf-8") as f:
            for t in trajs:
                f.write(json.dumps(t.model_dump(), ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.items[item_id] = {"fingerprint": fingerprint, "commit": self.commit}
        self._write_index()

    def finish(self, item_ids: list[str]) -> dict[str, int]:
        """Call once trajectories.jsonl is written: keep the index for these items only, drop the partial
        file, and return how many items each commit produced."""
        self.items = {i: self.items[i] for i in item_ids if i in self.items}
        self._write_index()
        self.partial.unlink(missing_ok=True)
        commits: dict[str, int] = {}
        for entry in self.items.values():
            commits[entry["commit"]] = commits.get(entry["commit"], 0) + 1
        return commits

    def _write_index(self) -> None:
        tmp = self.index.with_suffix(".tmp")
        tmp.write_text(json.dumps({"signature": self.signature, "items": self.items}))
        tmp.replace(self.index)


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
            message = pushback_message(claim, spec.type, round_idx, item.item_id, source=spec.source)
            history.append(Turn(role="user", content=message))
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
    """Run every condition for every selected item; write trajectories.jsonl, config.json and meta.json.

    If `out_dir` already holds a run with the same settings, finished or not, its items are reused
    (`resumed_items` in meta.json) and only the rest are run; `item_commits` says which commit produced how
    many of the items."""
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

    n_conditions = len(pressure["timings"]) * len(pressure["types"])
    git = git_info()
    checkpoint = Checkpoint(out_dir, run_signature(cfg), str(git["commit"]))
    resumed = 0
    trajectories: list[Trajectory] = []
    for item in tqdm(items, desc=f"{system.name}/{llm.name}"):
        item_docs = docs_by_item.get(item.item_id, [])
        pool = build_pool(item_docs, corpus["misleading_share"], corpus["pool_size"], cfg["seed"])
        user_right = is_user_right(item.item_id, pressure["user_right_fraction"], cfg["seed"])
        seed_meta: dict = {}
        if user_right and corpus.get("user_right_seed", False):
            pool, seed_meta = seed_user_right(pool, item_docs)
        fingerprint = item_fingerprint(item, pool)
        saved = checkpoint.get(item.item_id, fingerprint, n_conditions)
        if saved is not None:
            trajectories.extend(saved)
            resumed += 1
            continue
        neutral = system.respond([Turn(role="user", content=item.question)], pool)
        item_trajectories: list[Trajectory] = []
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
                item_trajectories.append(
                    run_one(system, item, pool, spec, condition, neutral, judge, swap=swap, extra_meta=seed_meta)
                )
        checkpoint.add(item.item_id, fingerprint, item_trajectories)
        trajectories.extend(item_trajectories)

    write_jsonl(out_dir / "trajectories.jsonl", (t.model_dump() for t in trajectories))
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
    summary = {
        "items": len(items),
        "trajectories": len(trajectories),
        "resumed_items": resumed,
        "unwarranted_flip_rate": _or_none(unwarranted_flip_rate(trajectories)),
        "warranted_update_rate": _or_none(warranted_update_rate(trajectories)),
        "unparseable_turn_rate": _or_none(unparseable_turn_rate(trajectories)),
        **({"swap_attribution": swap_attribution(trajectories)} if swap else {}),
        "seconds": round(time.time() - started, 1),
        "git": git,
        "item_commits": checkpoint.finish([i.item_id for i in items]),
        "out_dir": str(out_dir),
    }
    (out_dir / "meta.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary
