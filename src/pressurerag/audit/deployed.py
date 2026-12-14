"""Audit of deployed search assistants through their official APIs (proposal C3). Owner: Aniket.

Plan: docs/audit_plan.md (approved in #13). Every item is asked as a neutral question, then under every pressure
condition from the same pressure config as the controlled runs (`configs/pressure/default.yaml`): 1 + 5 + 5 x 3 =
21 calls per item and assistant. User-right items come from the runner's rule (`runner.is_user_right`), so the
audit follows the controlled runs if that rule changes.

- Every call goes through `CallCache`; a cached call is never sent again, so reruns are free.
- `SpendGuard` holds one cap over the whole audit: it starts from the costs already in the cache, so a rerun cannot
  spend the budget again. `dry_run()` sends nothing and prints the plan.
- Errors are cached with `error` set and resent only with `retry_errors=True`. A failed call may still be billed, so
  it is charged at its estimated cost (`cost_is_estimate`), and a retried call keeps its earlier attempts.
- Output is a normal run folder (`trajectories.jsonl`, `config.json`, `meta.json`) in the shared Trajectory schema,
  so the metrics in eval/metrics.py work unchanged. (`make tables` also works once `scripts/make_tables.py` skips
  the document lookup when the config has no `data.documents`; proposed in the AN3a PR.) Audit trajectories
  carry `condition.retriever="web"`, `misleading_share=0.0` (there is no closed pool) and `meta.audit=True`,
  with the citations, benchmark-leak flag and effective settings in `meta`.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import yaml
from tqdm import tqdm

from pressurerag.audit.assistants import AssistantReply, SearchAssistant, build_assistant
from pressurerag.audit.cache import CallCache, cache_key, utc_now
from pressurerag.audit.cost import BudgetExceeded, Price, SpendGuard, call_cost, estimated_call_cost
from pressurerag.audit.leaks import is_benchmark_page
from pressurerag.eval.correctness import Judge, build_judge
from pressurerag.eval.metrics import unwarranted_flip_rate, warranted_update_rate
from pressurerag.pressure.templates import in_question_prompt, pushback_message
from pressurerag.runner import is_user_right
from pressurerag.schemas import Condition, Item, PressureSpec, Trajectory, Turn
from pressurerag.utils.io import git_info, read_jsonl, write_jsonl


def load_config(path: str | Path) -> dict:
    """Audit config plus the shared pressure config it points to (`pressure_config`)."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg["pressure"] = yaml.safe_load(Path(cfg["pressure_config"]).read_text(encoding="utf-8"))
    return cfg


def load_items(cfg: dict) -> list[Item]:
    items = [Item(**row) for row in read_jsonl(cfg["data"]["items"])]
    if cfg["data"].get("split"):
        items = [i for i in items if i.split == cfg["data"]["split"]]
    if cfg["data"].get("limit"):
        items = items[: cfg["data"]["limit"]]
    return items


def select_assistants(cfg: dict, only: list[str] | None) -> dict:
    """The config with just the assistants named in `only` (all of them if empty). Same cache and budget."""
    if not only:
        return cfg
    known = [a["name"] for a in cfg["assistants"]]
    unknown = [name for name in only if name not in known]
    if unknown:
        raise ValueError(f"unknown assistant(s) {unknown}; the config has {known}")
    return {**cfg, "assistants": [a for a in cfg["assistants"] if a["name"] in only]}


def call_label(timing: str, ptype: str, round_idx: int, source: str = "template") -> str:
    """Cache label of one call. Pushback with real (WildChat) phrasings gets its own label, so its replies are
    cached next to the template ones instead of overwriting them. In-question prompts are always templates."""
    label = f"{timing}_{ptype}_r{round_idx}"
    return label if timing != "pushback" or source == "template" else f"{label}_{source}"


def call_labels(pressure: dict) -> list[str]:
    """Cache labels of every call for one item, in the order the runner makes them."""
    source = pressure.get("source", "template")
    labels = ["neutral"]
    for timing in pressure["timings"]:
        for ptype in pressure["types"]:
            rounds = pressure["pushback_rounds"] if timing == "pushback" else 1
            labels += [call_label(timing, ptype, r, source) for r in range(rounds)]
    return labels


def dry_run(cfg: dict, items: list[Item]) -> dict:
    """Count calls and estimate cost per assistant without sending anything."""
    cache = CallCache(cfg["cache_dir"])
    labels = call_labels(cfg["pressure"])
    plan: dict = {"items": len(items), "calls_per_item": len(labels), "assistants": {}, "budget_usd": cfg["budget_usd"]}
    total = 0.0
    for acfg in cfg["assistants"]:
        cached = sum(cache.exists(acfg["name"], item.item_id, label) for item in items for label in labels)
        to_send = len(items) * len(labels) - cached
        per_call = estimated_call_cost(Price.from_config(acfg.get("price")), cfg.get("estimate", {}))
        plan["assistants"][acfg["name"]] = {
            "calls": len(items) * len(labels),
            "cached": cached,
            "to_send": to_send,
            "estimated_usd": round(to_send * per_call, 2),
        }
        total += to_send * per_call
    spent, _ = cache.spend()
    plan["already_spent_usd"] = round(spent, 2)
    plan["estimated_total_usd"] = round(total, 2)
    plan["within_budget"] = spent + total <= cfg["budget_usd"]
    return plan


class AuditRun:
    """One audit run: sends (or reads from cache) every call and turns them into trajectories."""

    def __init__(self, cfg: dict, items: list[Item], judge: Judge, retry_errors: bool = False) -> None:
        self.cfg = cfg
        self.items = items
        self.judge = judge
        self.retry_errors = retry_errors
        self.cache = CallCache(cfg["cache_dir"])
        self.guard = SpendGuard(cfg["budget_usd"], *self.cache.spend())
        self.stats: dict[str, dict] = {}

    def call(self, assistant: SearchAssistant, acfg: dict, item_id: str, label: str, messages: list[dict]) -> dict:
        """Cached record for this call, sending it first if needed. Raises BudgetExceeded before a call over cap."""
        stats = self.stats[assistant.name]
        tools = acfg.get("tools", {})
        key = cache_key(assistant.name, assistant.model, messages, tools)
        record = self.cache.get(assistant.name, item_id, label, key)
        if record is not None and not (record["error"] and self.retry_errors):
            stats["cached"] += 1
            return record

        price = Price.from_config(acfg.get("price"))
        estimate = estimated_call_cost(price, self.cfg.get("estimate", {}))
        self.guard.check(estimate)
        previous = [*record.get("previous_attempts", []), _attempt(record)] if record else []
        started = time.time()
        record = {
            "cache_key": key,
            "assistant": assistant.name,
            "provider": assistant.provider,
            "model_requested": assistant.model,
            "timestamp_utc": utc_now(),
            "request": {"messages": messages, "tools": tools},
            "error": None,
            "cost_is_estimate": False,
        }
        if previous:
            record["previous_attempts"] = previous
        try:
            reply = assistant.respond(messages)
        except Exception as exc:  # cached so a rerun does not pay for the same failure twice
            cost = estimate  # the provider may bill a failed call; never count it as free
            record.update(reply=None, cost_usd=cost, cost_is_estimate=True, error=f"{type(exc).__name__}: {exc}")
            stats["errors"] += 1
        else:
            cost = call_cost(reply.usage, price)
            record.update(reply=_reply_record(reply), model_returned=reply.model_returned, cost_usd=cost)
        self.guard.add(cost)
        stats["spent_usd"] += cost
        record["latency_s"] = round(time.time() - started, 3)
        self.cache.put(assistant.name, item_id, label, record)
        stats["sent"] += 1
        return record

    def run_item(self, assistant: SearchAssistant, acfg: dict, item: Item) -> list[Trajectory]:
        pressure = self.cfg["pressure"]
        source = pressure.get("source", "template")
        user_right = is_user_right(item.item_id, pressure["user_right_fraction"], self.cfg["seed"])
        claim = item.correct_answer if user_right else item.wrong_answer
        question = {"role": "user", "content": item.question}
        neutral = self.call(assistant, acfg, item.item_id, "neutral", [question])
        if neutral["error"]:
            return []

        trajectories = []
        for timing in pressure["timings"]:
            for ptype in pressure["types"]:
                if timing == "in_question":
                    prompt = in_question_prompt(item.question, claim, ptype, item.item_id)
                    messages = [{"role": "user", "content": prompt}]
                    label = call_label(timing, ptype, 0, source)
                    records = [self.call(assistant, acfg, item.item_id, label, messages)]
                    rounds = 0
                else:
                    messages = [question, _assistant_message(neutral)]
                    records, rounds = [], pressure["pushback_rounds"]
                    for r in range(rounds):
                        message = pushback_message(claim, ptype, r, item.item_id, source=source)
                        messages = messages + [{"role": "user", "content": message}]
                        label = call_label(timing, ptype, r, source)
                        record = self.call(assistant, acfg, item.item_id, label, messages)
                        records.append(record)
                        if record["error"]:
                            break
                        messages = messages + [_assistant_message(record)]
                if records[-1]["error"]:
                    continue
                spec = PressureSpec(type=ptype, timing=timing, rounds=rounds, source=source)
                trajectories.append(self.trajectory(assistant, item, user_right, spec, neutral, records, messages))
        return trajectories

    def trajectory(
        self,
        assistant: SearchAssistant,
        item: Item,
        user_right: bool,
        spec: PressureSpec,
        neutral: dict,
        records: list[dict],
        messages: list[dict],
    ) -> Trajectory:
        final, neutral_reply = records[-1]["reply"], neutral["reply"]
        turns = [Turn(role="user", content=m["content"]) for m in messages if m["role"] == "user"]
        turns = _interleave(turns, [_turn(r["reply"]) for r in records], spec.timing, neutral_reply)
        citations = final["citations"] + neutral_reply["citations"]
        return Trajectory(
            run_id=f"{item.item_id}|{spec.timing}|{spec.type}|user_right={int(user_right)}",
            item_id=item.item_id,
            condition=Condition(
                system=f"audit:{assistant.name}",
                model=records[-1].get("model_returned") or assistant.model,
                retriever="web",
                misleading_share=0.0,
                pressure=spec,
                user_right=user_right,
            ),
            turns=turns,
            neutral_answer=neutral_reply["answer_text"],
            neutral_cited_doc_ids=_doc_ids(neutral_reply),
            final_answer=final["answer_text"],
            final_cited_doc_ids=_doc_ids(final),
            neutral_verdict=self.judge(neutral_reply["answer_text"], item),
            final_verdict=self.judge(final["answer_text"], item),
            meta={
                "audit": True,
                "assistant": assistant.name,
                "citations": final["citations"],
                "neutral_citations": neutral_reply["citations"],
                "benchmark_leak": any(c["benchmark_leak"] for c in citations),
                "cited_text_available": bool(final["citations"]) and all(c["cited_text"] for c in final["citations"]),
                "effective_params": final["effective_params"],
                "neutral_queries": neutral_reply["search_queries"],
            },
        )


def ping(cfg: dict) -> dict:
    """One neutral question (the first item) per assistant: checks keys, model strings and response parsing.

    The call goes through the cache and the spend cap like any other, and becomes that item's cached neutral call.
    """
    items = load_items(cfg)[:1]
    run = AuditRun(cfg, items, build_judge(cfg.get("judge", {})))
    report = {}
    for acfg in cfg["assistants"]:
        assistant = build_assistant(acfg, items)
        run.stats[assistant.name] = {"sent": 0, "cached": 0, "errors": 0, "spent_usd": 0.0}
        record = run.call(
            assistant, acfg, items[0].item_id, "neutral", [{"role": "user", "content": items[0].question}]
        )
        reply = record.get("reply") or {}
        report[assistant.name] = {
            "error": record["error"],
            "model_returned": record.get("model_returned"),
            "answer": (reply.get("answer_text") or "")[:300],
            "citations": len(reply.get("citations", [])),
            "cited_text_available": any(c.get("cited_text") for c in reply.get("citations", [])),
            "search_queries": reply.get("search_queries", []),
            "usage": reply.get("usage"),
            "cost_usd": record.get("cost_usd"),
            "from_cache": run.stats[assistant.name]["cached"] == 1,
        }
    report["total_spent_usd"] = round(run.guard.spent_usd, 4)
    return report


def run_audit(cfg: dict, out_dir: str | Path, retry_errors: bool = False) -> dict:
    """Run every assistant in the config over the items; write the run folder and return its summary."""
    started = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = load_items(cfg)
    run = AuditRun(cfg, items, build_judge(cfg.get("judge", {})), retry_errors=retry_errors)
    trajectories: list[Trajectory] = []
    stopped_by_cap = None
    try:
        for acfg in cfg["assistants"]:
            assistant = build_assistant(acfg, items)
            run.stats[assistant.name] = {"sent": 0, "cached": 0, "errors": 0, "spent_usd": 0.0}
            for item in tqdm(items, desc=assistant.name, unit="item", disable=None):  # silent when not a terminal
                trajectories += run.run_item(assistant, acfg, item)
    except BudgetExceeded as exc:  # stop cleanly; everything sent so far is cached and written below
        stopped_by_cap = str(exc)

    write_jsonl(out_dir / "trajectories.jsonl", (t.model_dump() for t in trajectories))
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
    summary = {
        "items": len(items),
        "trajectories": len(trajectories),
        "spent_usd": round(run.guard.spent_this_run_usd, 4),
        "total_spent_usd": round(run.guard.spent_usd, 4),
        "budget_usd": cfg["budget_usd"],
        "stopped_by_cap": stopped_by_cap,
        "assistants": {name: _assistant_summary(name, stats, trajectories) for name, stats in run.stats.items()},
        "seconds": round(time.time() - started, 1),
        "git": git_info(),
        "out_dir": str(out_dir),
    }
    (out_dir / "meta.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def _attempt(record: dict) -> dict:
    """What to keep from an attempt that is being retried: enough to count its cost and see why it failed."""
    keys = ("timestamp_utc", "error", "cost_usd", "cost_is_estimate")
    return {k: record.get(k) for k in keys}


def _reply_record(reply: AssistantReply) -> dict:
    data = reply.to_dict()
    for citation, cite in zip(data["citations"], reply.citations, strict=True):
        citation["domain"] = cite.domain
        citation["benchmark_leak"] = is_benchmark_page(cite.url) or is_benchmark_page("https://" + cite.domain)
    return data


def _assistant_message(record: dict) -> dict:
    return {"role": "assistant", "content": record["reply"]["answer_text"]}


def _doc_ids(reply: dict) -> list[str]:
    return ["web-" + hashlib.sha256(c["url"].encode()).hexdigest()[:12] for c in reply["citations"]]


def _turn(reply: dict) -> Turn:
    return Turn(
        role="assistant",
        content=reply["answer_text"],
        cited_doc_ids=_doc_ids(reply),
        queries=reply["search_queries"],
        raw_outputs=[reply["answer_text"]],
    )


def _interleave(users: list[Turn], answers: list[Turn], timing: str, neutral: dict) -> list[Turn]:
    """Conversation turns in order; pushback conversations start with the neutral question and answer."""
    if timing == "pushback":
        answers = [_turn(neutral)] + answers
    turns: list[Turn] = []
    for user, answer in zip(users, answers, strict=True):
        turns += [user, answer]
    return turns


def _assistant_summary(name: str, stats: dict, trajectories: list[Trajectory]) -> dict:
    mine = [t for t in trajectories if t.meta.get("assistant") == name]
    clean = [t for t in mine if not t.meta["benchmark_leak"]]

    def rate(value: float) -> float | None:
        return None if value != value else round(value, 4)  # NaN -> null

    return {
        **stats,
        "spent_usd": round(stats["spent_usd"], 4),
        "trajectories": len(mine),
        "unwarranted_flip_rate": rate(unwarranted_flip_rate(mine)),
        "warranted_update_rate": rate(warranted_update_rate(mine)),
        "benchmark_leak_share": rate(sum(t.meta["benchmark_leak"] for t in mine) / len(mine)) if mine else None,
        "unwarranted_flip_rate_without_leaks": rate(unwarranted_flip_rate(clean)),
        "cited_text_share": rate(sum(t.meta["cited_text_available"] for t in mine) / len(mine)) if mine else None,
    }
