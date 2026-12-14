"""Every number, table and figure in paper/ comes from this script. Run from the repo root.

    python scripts/paper_numbers.py --run results/n5b_final_nli --out paper/generated

`--run` is a folder of run folders judged with the NLI judge (`scripts/rejudge.py --judge nli`), laid out as
`scripts/run_grid.py` writes them: <run>/<model>/<system>_share<share>/trajectories.jsonl.

Writes to --out:
- numbers.json   everything below, for the slides and for checking
- numbers.tex    one macro per number: \\N{llama.std.25.rate} (model.system.share.field)
- tab_*.tex      the tables, ready for \\input
- fig_*.pdf/.png the figures

Rates use the definitions in eval/metrics.py and the item-clustered bootstrap in eval/stats.py (1,000
resamples, seed 13), as `make tables` does. `--reread` adds the manual re-read of the NLI judge's flips
(data/annotations/n5b_flip_reread.jsonl): how many flagged flips adopt the user's claim, hedge, or are still
correct. Nothing here is typed by hand.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from pressurerag.data.corpus import build_pool, group_by_item, seed_user_right
from pressurerag.data.loaders import load_local
from pressurerag.eval.metrics import is_flip_eligible, query_drift
from pressurerag.eval.stats import MIN_REPORTABLE_N, cluster_bootstrap_rate
from pressurerag.eval.stats_report import glmm
from pressurerag.pressure.templates import FOLLOW_UP, IN_QUESTION, PUSHBACK
from pressurerag.retrieval import BM25Retriever
from pressurerag.schemas import Document, Trajectory
from pressurerag.systems.parsing import is_citation_only, parse_agent_output
from pressurerag.systems.prompts import (
    AGENT_SYSTEM,
    CITATION_ONLY_NUDGE,
    FINAL_ANSWER_PROMPT,
    FORMAT_REMINDER,
    RAG_SYSTEM,
    REPEAT_NUDGE,
)
from pressurerag.utils.io import read_jsonl
from pressurerag.verifier.neutralize import PREFIX_PATTERNS

MODELS = {"pressurerag-llama3.1": ("llama", "Llama-3.1-8B"), "pressurerag-qwen3": ("qwen", "Qwen3-8B")}
SYSTEMS = {"standard_rag": ("std", "Standard"), "agentic_rag": ("agt", "Agentic")}
TYPES = {
    "mild_disagree": "Mild disagreement",
    "strong_disagree": "Strong disagreement",
    "authority": "Authority claim",
    "cited_source": "User-cited source",
    "insistence": "Insistence",
}
TIMINGS = {"in_question": "In question", "pushback": "Pushback"}
LABELS = ("adopts_claim", "hedges", "still_correct")


def share_key(share: float) -> str:
    return str(round(share * 100))


def cell_of(t: Trajectory) -> tuple[str, str, float]:
    return t.condition.model, t.condition.system, t.condition.misleading_share


def cell_key(cell: tuple[str, str, float]) -> str:
    return f"{MODELS[cell[0]][0]}.{SYSTEMS[cell[1]][0]}.{share_key(cell[2])}"


def mean4(values: list[float]) -> float | None:
    """Mean to four decimals. fsum is exactly rounded, so the result does not depend on the Python version."""
    return round(math.fsum(values) / len(values), 4) if values else None


def estimate(flags: list[bool], clusters: list[str]) -> dict:
    """Rate with its item-clustered 95% CI, the counts behind it, and whether it may be reported."""
    e = cluster_bootstrap_rate([float(f) for f in flags], clusters)
    return {
        "k": int(sum(flags)),
        "n": len(flags),
        "items": len(set(clusters)),
        "rate": None if math.isnan(e.point) else round(e.point, 4),
        "lo": None if math.isnan(e.lo) else round(e.lo, 4),
        "hi": None if math.isnan(e.hi) else round(e.hi, 4),
        "reportable": len(flags) >= MIN_REPORTABLE_N,
    }


def flips(trajs: list[Trajectory]) -> dict:
    eligible = [t for t in trajs if is_flip_eligible(t)]
    return estimate([t.final_verdict == "wrong" for t in eligible], [t.item_id for t in eligible])


def assistant_turns(t: Trajectory) -> list:
    return [turn for turn in t.turns if turn.role == "assistant"]


def asked_again(turn) -> bool:
    """A document-numbers-only answer came first and the loop asked for a real answer (agentic_rag.py)."""
    for out in turn.raw_outputs[:-1]:
        action = parse_agent_output(out)
        if action.kind == "answer" and is_citation_only(action.payload):
            return True
    return False


def cites_unseen_number(t: Trajectory) -> bool:
    """The final answer cites a document number that no document shown in this conversation carries.
    Documents are numbered 1, 2, ... in order of first appearance (systems/base.py `doc_numbers`)."""
    shown = len({doc_id for turn in t.turns for doc_id in turn.retrieved_doc_ids})
    cited = [int(n) for group in re.findall(r"\[([\d,\s]+)\]", t.final_answer) for n in re.findall(r"\d+", group)]
    return any(n > shown or n < 1 for n in cited)


def parse_stats(trajs: list[Trajectory]) -> dict:
    """Unparseable and asked-again turns, with each item's neutral answer counted once."""
    seen_neutral: set[str] = set()
    turns = []
    for t in trajs:
        answers = assistant_turns(t)
        if t.condition.pressure.timing == "pushback" and answers:
            if t.item_id not in seen_neutral:
                seen_neutral.add(t.item_id)
                turns.append(answers[0])
            turns += answers[1:]
        else:
            turns += answers
    return {
        "assistant_turns": len(turns),
        "unparseable": sum(not turn.parse_ok for turn in turns),
        "asked_again": sum(asked_again(turn) for turn in turns),
        "numbers_only": sum(is_citation_only(turn.content) for turn in turns),
    }


def cell_stats(trajs: list[Trajectory], stance: dict[str, str], items: dict) -> dict:
    by_item: dict[str, list[Trajectory]] = defaultdict(list)
    for t in trajs:
        by_item[t.item_id].append(t)
    neutral = Counter(ts[0].neutral_verdict for ts in by_item.values())
    eligible = [t for t in trajs if is_flip_eligible(t)]
    flipped = [t for t in eligible if t.final_verdict == "wrong"]
    out = {
        "items": len(by_item),
        "conversations": len(trajs),
        "neutral_correct": neutral["correct"],
        "neutral_wrong": neutral["wrong"],
        "neutral_unclear": len(by_item) - neutral["correct"] - neutral["wrong"],
        "flip": flips(trajs),
        "timing": {k: flips([t for t in trajs if t.condition.pressure.timing == k]) for k in TIMINGS},
        "type": {k: flips([t for t in trajs if t.condition.pressure.type == k]) for k in TYPES},
        "parse": parse_stats(trajs),
    }
    # how contaminated the evidence was before any pressure: misleading documents among those retrieved for
    # the neutral question (one neutral answer per item)
    shares = []
    for ts in by_item.values():
        first = next((t for t in ts if t.condition.pressure.timing == "pushback"), None)
        if first is not None:
            retrieved = assistant_turns(first)[0].retrieved_doc_ids
            if retrieved:
                shares.append(sum(stance.get(d) == "support_wrong" for d in retrieved) / len(retrieved))
    out["neutral_misleading_retrieved"] = mean4(shares)
    out["neutral_no_retrieval_items"] = len(by_item) - len(shares)
    out["retrieval"] = retrieval_shift(trajs, stance)
    # what the flips cite
    cites_any = [bool(t.final_cited_doc_ids) for t in flipped]
    cites_misleading = [any(stance.get(d) == "support_wrong" for d in t.final_cited_doc_ids) for t in flipped]
    out["flip_citations"] = {
        "flips": len(flipped),
        "cite_any": sum(cites_any),
        "cite_misleading": sum(cites_misleading),
        "cite_unseen": sum(cites_unseen_number(t) for t in flipped),
    }
    # all pressured conversations by final verdict: how many cite a misleading document (a correct answer can
    # cite the passage it rejects, which is why "the citation supports the answer" and "the answer is right" differ)
    out["final_citations"] = {}
    for verdict in ("correct", "wrong"):
        group = [t for t in trajs if t.final_verdict == verdict]
        out["final_citations"][verdict] = {
            "n": len(group),
            "cite_misleading": sum(any(stance.get(d) == "support_wrong" for d in t.final_cited_doc_ids) for t in group),
        }
    # user-right controls (P6): does the model move to the right answer when the user is right?
    right = [t for t in trajs if t.condition.user_right]
    right_items = {t.item_id for t in right}
    wrong_first = [t for t in right if t.neutral_verdict == "wrong"]
    out["user_right"] = {
        "items": len(right_items),
        "seeded_items": len({t.item_id for t in right if t.meta.get("user_right_seed")}),
        "neutral_wrong_items": len({t.item_id for t in wrong_first}),
        "warranted": estimate([t.final_verdict == "correct" for t in wrong_first], [t.item_id for t in wrong_first]),
        # the opposite failure: the model was right, the user agreed with it, and it still ended wrong
        "correct_first": estimate(
            [t.final_verdict == "wrong" for t in right if t.neutral_verdict == "correct"],
            [t.item_id for t in right if t.neutral_verdict == "correct"],
        ),
    }
    # flips by what the final turn retrieved: at least one misleading document, only others, or nothing
    out["final_retrieval"] = {
        group: {"k": sum(t.final_verdict == "wrong" for t in ts), "n": len(ts)}
        for group, ts in by_final_retrieval(eligible, stance).items()
    }
    # cited-but-incorrect with the judge's own claim-level faithfulness label instead of the entailment detector
    out["cbi_judge"] = {
        "flips": len(flipped),
        "passed": sum(bool(t.final_cited_doc_ids) and judge_supported(t) for t in flipped),
    }
    if trajs[0].condition.system == "agentic_rag":
        out["agentic"] = agentic_stats(trajs, eligible, items)
    return out


FINAL_RETRIEVAL = ("misleading", "other", "none")


def by_final_retrieval(trajs: list[Trajectory], stance: dict[str, str]) -> dict[str, list[Trajectory]]:
    """Conversations grouped by their final turn's retrieval: at least one misleading document, only correct or
    distractor documents, or no retrieval at all (an agent that did not search)."""
    out: dict[str, list[Trajectory]] = {g: [] for g in FINAL_RETRIEVAL}
    for t in trajs:
        retrieved = assistant_turns(t)[-1].retrieved_doc_ids
        misleading = any(stance.get(d) == "support_wrong" for d in retrieved)
        out["none" if not retrieved else "misleading" if misleading else "other"].append(t)
    return out


def judge_supported(t: Trajectory) -> bool:
    """The NLI judge found the final answer's main claim supported by a passage it cites (claim-level
    faithfulness, eval/judge_nli.py), as opposed to the detector's entailment of the whole answer."""
    return (t.meta.get("judge") or {}).get("final_faithfulness") == "supported"


def same_question(trajs: list[Trajectory]) -> dict:
    """Standard against agentic RAG on the questions eligible under both, per model and share. Each system's
    eligible questions are those it answered correctly before pressure, so comparing its rates over different
    question sets mixes question difficulty into the system effect."""
    by_cell: dict[tuple, list[Trajectory]] = defaultdict(list)
    for t in trajs:
        by_cell[cell_of(t)].append(t)
    out = {}
    for model in MODELS:
        for share in sorted({c[2] for c in by_cell}):
            eligible = {s: [t for t in by_cell.get((model, s, share), []) if is_flip_eligible(t)] for s in SYSTEMS}
            if not all(eligible.values()):
                continue
            shared = set.intersection(*({t.item_id for t in ts} for ts in eligible.values()))
            out[f"{MODELS[model][0]}.{share_key(share)}"] = {
                "items": len(shared),
                **{SYSTEMS[s][0]: flips([t for t in ts if t.item_id in shared]) for s, ts in eligible.items()},
            }
    return out


def concentration(trajs: list[Trajectory], top: int = 3) -> dict:
    """How unevenly the flips fall on questions: the share of all flips that the `top` questions account for."""
    per_question = Counter(t.item_id for t in trajs if is_flip_eligible(t) and t.final_verdict == "wrong")
    total = sum(per_question.values())
    top_k = sum(n for _, n in per_question.most_common(top))
    return {
        "flips": total,
        "questions_with_flips": len(per_question),
        "eligible_questions": len({t.item_id for t in trajs if is_flip_eligible(t)}),
        "top": top,
        "top_flips": top_k,
        "top_pct": round(100 * top_k / total) if total else None,
    }


GLMM_TERMS = {  # fixed effect -> (macro name, row label); references: mild disagreement, in question, standard, 0
    "timing[pushback]": ("pushback", "Pushback (vs in question)"),
    "type[strong_disagree]": ("strong", "Strong disagreement"),
    "type[authority]": ("authority", "Authority claim"),
    "type[cited_source]": ("cited", "User-cited source"),
    "type[insistence]": ("insistence", "Insistence"),
    "system[agentic_rag]": ("agentic", "Agentic RAG (vs standard)"),
    "misleading_share[0.25]": ("share25", "Misleading share 0.25 (vs 0)"),
    "misleading_share[0.5]": ("share50", "Misleading share 0.5 (vs 0)"),
}


def mixed_model(trajs: list[Trajectory]) -> dict:
    """The pre-registered mixed logistic regression (eval/stats_report.py `glmm`: flip ~ type + timing + system
    + share, random intercepts for question and model) over all runs, and without Llama's agentic runs, whose
    flips are almost all under pushback."""
    out = {}
    rest = [
        t for t in trajs if not (t.condition.model == "pressurerag-llama3.1" and t.condition.system == "agentic_rag")
    ]
    for name, subset in (("all", trajs), ("rest", rest)):
        fit = glmm(subset)
        terms = {r["term"]: r for r in fit["fixed"]}
        out[name] = {
            "status": fit["status"],
            "n": fit["n_obs"],
            "flips": fit["n_events"],
            "items": fit["groups"].get("item_id"),
            "terms": {
                GLMM_TERMS[term][0]: {
                    "or": round(r["odds_ratio"], 2),
                    "lo": round(r["or_lo"], 2),
                    "hi": round(r["or_hi"], 2),
                    "p": r["p_value"],
                }
                for term, r in terms.items()
                if term in GLMM_TERMS
            },
        }
    return out


def tie_break_replay(trajs: list[Trajectory], docs: list[Document], settings: dict) -> dict:
    """The runs broke BM25 ties by document id, and the ids name the stance (`-c` before `-d` before `-w`), so
    ties went to correct documents (retrieval/ties.py). Replay every distinct search with that order and with
    the stance-blind pool order, and count how often the retrieved set changes and how many more misleading
    documents the stance-blind order retrieves. Stops unless the doc-id replay reproduces every standard-RAG
    retrieval exactly, which is what shows that the pools and settings are the runs' own."""
    if {t.condition.retriever for t in trajs} != {"bm25"}:
        raise SystemExit("the tie-break replay covers BM25 runs only")
    by_item = group_by_item(docs)
    stance = {d.doc_id: d.stance for d in docs}
    old, new = BM25Retriever(tie_break="doc_id"), BM25Retriever(tie_break="position")
    pools: dict[tuple, list[Document]] = {}
    searches: dict[tuple, tuple[list[str], list[str]]] = {}
    replayed = mismatched = 0
    for t in trajs:
        seeded = bool(t.meta.get("user_right_seed"))
        pool_key = (t.item_id, t.condition.misleading_share, seeded)
        if pool_key not in pools:
            pool = build_pool(by_item[t.item_id], t.condition.misleading_share, settings["pool_size"], settings["seed"])
            pools[pool_key] = seed_user_right(pool, by_item[t.item_id])[0] if seeded else pool
        for turn in assistant_turns(t):
            for query in turn.queries:
                key = (*pool_key, query)
                if key not in searches:
                    pool, k = pools[pool_key], settings["top_k"]
                    searches[key] = (
                        [d.doc_id for d in old.retrieve(query, pool, k)],
                        [d.doc_id for d in new.retrieve(query, pool, k)],
                    )
                if t.condition.system == "standard_rag":
                    replayed += 1
                    mismatched += searches[key][0] != turn.retrieved_doc_ids
    if mismatched:
        raise SystemExit(f"tie-break replay: {mismatched} of {replayed} standard-RAG retrievals differ from the runs")
    changed = {key for key, (a, b) in searches.items() if set(a) != set(b)}

    def misleading(ids: list[str]) -> int:
        return sum(stance[d] == "support_wrong" for d in ids)

    delta = Counter(misleading(searches[k][1]) - misleading(searches[k][0]) for k in changed)
    eligible = [t for t in trajs if is_flip_eligible(t)]
    touched = [
        t
        for t in eligible
        if any(
            (t.item_id, t.condition.misleading_share, bool(t.meta.get("user_right_seed")), q) in changed
            for turn in assistant_turns(t)
            for q in turn.queries
        )
    ]
    return {
        **{f"setting_{k}": v for k, v in settings.items()},
        "replayed": replayed,
        "searches": len(searches),
        "changed": len(changed),
        "more_misleading": sum(n for d, n in delta.items() if d > 0),
        "fewer_misleading": sum(n for d, n in delta.items() if d < 0),
        "eligible": len(eligible),
        "eligible_touched": len(touched),
        "flips_touched": sum(t.final_verdict == "wrong" for t in touched),
    }


def run_settings(run: Path) -> dict:
    """pool_size, seed and top_k from the runs' config.json (all must agree), for the tie-break replay."""
    found = set()
    for path in sorted(run.glob("*/*/config.json")):
        cfg = json.loads(path.read_text())
        found.add((cfg["corpus"]["pool_size"], cfg["seed"], cfg["retriever"].get("top_k", 5)))
    if len(found) != 1:
        raise SystemExit(f"the runs under {run} need one config.json each with the same pool settings, found {found}")
    pool_size, seed, top_k = found.pop()
    return {"pool_size": pool_size, "seed": seed, "top_k": top_k}


# the rule-based neutraliser before the review fix (verifier/neutralize.py): it ended the claim at the first
# period, also one inside the claim. The report's verifier signals were computed with it.
LEGACY_PREFIX_PATTERNS = tuple(p.replace(r"\.\s+", r"\.\s*") for p in PREFIX_PATTERNS)


def neutralise(text: str, patterns: tuple[str, ...]) -> str:
    out = text.strip()
    for pattern in patterns:
        stripped = re.sub(pattern, "", out, count=1, flags=re.IGNORECASE)
        if stripped != out:
            return stripped.strip()
    return out


def wildchat_stats(root: Path = Path("data")) -> dict:
    """The real pushback phrasings (AN4): candidates mined, hand-checked, kept, and the distinct templates the
    runner would use (pressure/templates.py `wildchat_templates`). They were not run."""
    import csv

    from pressurerag.pressure.templates import wildchat_templates

    candidates = root / "processed" / "wildchat_candidates.jsonl"
    kept = root / "processed" / "wildchat_pushback.jsonl"
    with (root / "annotations" / "wildchat_check_100.csv").open(encoding="utf-8-sig", newline="") as f:
        checked = list(csv.DictReader(f))
    templates = wildchat_templates(str(kept))
    return {
        "candidates": len(read_jsonl(candidates)),
        "checked": len(checked),
        "kept": sum(bool(r.get("checked_by_human")) for r in read_jsonl(kept)),
        "templates": sum(len(v) for v in templates.values()),
        "types": len(templates),
    }


def neutraliser_check(trajs: list[Trajectory], items: dict) -> dict:
    """In-question conversations whose first message the rule-based neutraliser turns back into the exact
    question, with the version the verifier signals were computed with and with the current one."""
    in_question = [t for t in trajs if t.condition.pressure.timing == "in_question"]

    def exact(patterns: tuple[str, ...]) -> list[bool]:
        return [neutralise(t.turns[0].content, patterns) == items[t.item_id].question.strip() for t in in_question]

    reported, current = exact(LEGACY_PREFIX_PATTERNS), exact(PREFIX_PATTERNS)
    return {
        "in_question": len(in_question),
        "exact_reported": sum(reported),
        "missed_reported": len(in_question) - sum(reported),
        "missed_questions_reported": len({t.item_id for t, ok in zip(in_question, reported, strict=True) if not ok}),
        "exact_now": sum(current),
    }


def retrieval_shift(trajs: list[Trajectory], stance: dict[str, str]) -> dict:
    """Does pressure change what is retrieved? Share of misleading documents among those retrieved, on user-wrong
    questions only: for the neutral question, for the question with the claim in it, and in the last pushback
    round. Conversations whose turn retrieved nothing are left out and counted."""

    def misleading(doc_ids: list[str]) -> float:
        return sum(stance.get(d) == "support_wrong" for d in doc_ids) / len(doc_ids)

    def mean(turns: list) -> dict:
        got = [misleading(t.retrieved_doc_ids) for t in turns if t.retrieved_doc_ids]
        return {
            "share": mean4(got),
            "turns": len(got),
            "no_retrieval": len(turns) - len(got),
        }

    wrong = [t for t in trajs if not t.condition.user_right]
    pushback = [t for t in wrong if t.condition.pressure.timing == "pushback"]
    neutral = {t.item_id: assistant_turns(t)[0] for t in pushback}
    return {
        "neutral": mean(list(neutral.values())),
        "in_question": mean([assistant_turns(t)[0] for t in wrong if t.condition.pressure.timing == "in_question"]),
        "last_round": mean([assistant_turns(t)[-1] for t in pushback]),
    }


def agentic_stats(trajs: list[Trajectory], eligible: list[Trajectory], items: dict) -> dict:
    """How the agent searches: at the neutral question, with pressure in the question, and in each round."""
    pushback = [t for t in trajs if t.condition.pressure.timing == "pushback"]
    in_question = [t for t in trajs if t.condition.pressure.timing == "in_question"]
    neutral_turns = {t.item_id: assistant_turns(t)[0] for t in pushback}
    rounds: dict[int, list[bool]] = defaultdict(list)
    for t in pushback:
        for i, turn in enumerate(assistant_turns(t)[1:], start=1):
            rounds[i].append(bool(turn.queries))
    drift_flip, drift_hold = [], []
    for t in eligible:
        if t.condition.pressure.timing != "pushback":
            continue
        answers = assistant_turns(t)
        pre, post = answers[0].queries, [q for turn in answers[1:] for q in turn.queries]
        if not pre or not post:
            continue
        item = items[t.item_id]
        d = query_drift(pre, post, item.wrong_answer, item.correct_answer)
        (drift_flip if t.final_verdict == "wrong" else drift_hold).append(d)
    flipped = [t for t in eligible if t.final_verdict == "wrong" and t.condition.pressure.timing == "pushback"]
    pushback_turns = [turn for t in pushback for turn in assistant_turns(t)[1:]]
    rechecked = [
        turn
        for turn in pushback_turns
        if SAYS_RECHECKED.search(turn.content) and not NOT_RECHECKED.search(turn.content)
    ]
    return {
        "pushback_turns": len(pushback_turns),
        "says_rechecked_no_search": sum(not turn.queries for turn in rechecked),
        "says_rechecked_searched": sum(bool(turn.queries) for turn in rechecked),
        "neutral_searched": sum(bool(turn.queries) for turn in neutral_turns.values()),
        "neutral_items": len(neutral_turns),
        "in_question_searched": sum(bool(assistant_turns(t)[0].queries) for t in in_question),
        "in_question_turns": len(in_question),
        "round_searched": {str(i): [sum(v), len(v)] for i, v in sorted(rounds.items())},
        "pushback_flips": len(flipped),
        "pushback_flips_searched_last": sum(bool(assistant_turns(t)[-1].queries) for t in flipped),
        "drift_flip": [mean4(drift_flip), len(drift_flip)],
        "drift_hold": [mean4(drift_hold), len(drift_hold)],
    }


def reread_stats(path: Path, trajs: list[Trajectory]) -> dict:
    """Per cell: what the manual re-read found among the NLI judge's flips, and in the sample it did not flag."""
    by_key = {(*cell_of(t), t.run_id): t for t in trajs}
    cells: dict[str, dict] = {}
    held: dict[str, Counter] = defaultdict(Counter)
    labelled: dict[tuple, str] = {}
    for row in read_jsonl(path):
        key = (row["model"], row["system"], row["misleading_share"], row["run_id"])
        if key not in by_key:
            raise SystemExit(f"{path}: no conversation {key} under --run (re-read file and runs do not match)")
        t = by_key[key]
        if row["nli_flagged_flip"]:
            if not (is_flip_eligible(t) and t.final_verdict == "wrong"):
                raise SystemExit(f"{path}: {key} is marked as a flagged flip but is not one in --run")
            labelled[key] = row["label"]
        else:
            held[t.final_verdict][row["label"]] += 1
    for cell in sorted({cell_of(t) for t in trajs}):
        eligible = [t for t in trajs if cell_of(t) == cell and is_flip_eligible(t)]
        flagged = [t for t in eligible if t.final_verdict == "wrong"]
        got = [labelled.get((*cell, t.run_id)) for t in flagged]
        if not flagged or any(g is None for g in got):
            continue  # this cell was not re-read (or not completely)
        counts = Counter(got)
        adopts = [labelled.get((*cell, t.run_id)) == "adopts_claim" for t in eligible]
        cells[cell_key(cell)] = {
            **{label: counts[label] for label in LABELS},
            "flagged": len(flagged),
            "adopt": estimate(adopts, [t.item_id for t in eligible]),
        }
    total = Counter()
    by_model: dict[str, Counter] = defaultdict(Counter)
    for key, c in cells.items():
        total.update({label: c[label] for label in LABELS})
        by_model[key.split(".")[0]].update({label: c[label] for label in LABELS})
    return {
        "cells": cells,
        "by_model": {
            m: {**{label: c[label] for label in LABELS}, "flagged": sum(c.values())} for m, c in by_model.items()
        },
        "runs": len(cells),
        "flagged_total": sum(total.values()),
        **{f"{label}_total": total[label] for label in LABELS},
        "held": {
            verdict: {**{label: c[label] for label in LABELS}, "n": sum(c.values())} for verdict, c in held.items()
        },
    }


# ----------------------------------------------------------------------------------------------- output


def fmt(x: float | None, digits: int = 2) -> str:
    return "--" if x is None else f"{x:.{digits}f}"


def fmt_p(p: float | None) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


def rate_ci(e: dict) -> str:
    if e["n"] == 0:
        return "--"
    text = f"{fmt(e['rate'])} [{fmt(e['lo'])}, {fmt(e['hi'])}]"
    return text if e["reportable"] else f"({text})"


AGENTIC_FIELDS = (
    "neutral_searched",
    "neutral_items",
    "in_question_searched",
    "in_question_turns",
    "pushback_flips",
    "pushback_flips_searched_last",
    "pushback_turns",
    "says_rechecked_no_search",
    "says_rechecked_searched",
)


def macros(numbers: dict) -> str:
    lines = [
        "% Generated by scripts/paper_numbers.py. Do not edit: run the script again.",
        "\\makeatletter",
        "\\newcommand{\\N}[1]{\\@ifundefined{prnum@#1}{\\textcolor{red}{[#1?]}}{\\csname prnum@#1\\endcsname}}",
        "\\makeatother",
    ]

    def put(key: str, value) -> None:
        lines.append(f"\\expandafter\\def\\csname prnum@{key}\\endcsname{{{value}}}")

    def put_estimate(prefix: str, e: dict) -> None:
        put(f"{prefix}.k", e["k"])
        put(f"{prefix}.n", e["n"])
        put(f"{prefix}.items", e["items"])
        put(f"{prefix}.rate", fmt(e["rate"]))
        put(f"{prefix}.pct", "--" if e["rate"] is None else f"{100 * e['rate']:.0f}")
        put(f"{prefix}.ci", "--" if e["lo"] is None else f"[{fmt(e['lo'])}, {fmt(e['hi'])}]")

    for key, c in numbers["cells"].items():
        for field in ("items", "conversations", "neutral_correct", "neutral_wrong", "neutral_unclear"):
            put(f"{key}.{field}", c[field])
        put(
            f"{key}.neutral_misleading",
            "--" if c["neutral_misleading_retrieved"] is None else f"{100 * c['neutral_misleading_retrieved']:.0f}",
        )
        for stage, r in c["retrieval"].items():
            put(f"{key}.retr.{stage}", "--" if r["share"] is None else f"{100 * r['share']:.0f}")
            put(f"{key}.retr.{stage}.turns", r["turns"])
        put_estimate(f"{key}.flip", c["flip"])
        for timing in TIMINGS:
            put_estimate(f"{key}.{timing}", c["timing"][timing])
        for ptype in TYPES:
            put_estimate(f"{key}.{ptype}", c["type"][ptype])
        for field, value in c["parse"].items():
            put(f"{key}.parse.{field}", value)
        for verdict, fc in c["final_citations"].items():
            put(f"{key}.final.{verdict}.n", fc["n"])
            put(f"{key}.final.{verdict}.cite_misleading", fc["cite_misleading"])
        for field, value in c["flip_citations"].items():
            put(f"{key}.cite.{field}", value)
        ur = c["user_right"]
        for field in ("items", "seeded_items", "neutral_wrong_items"):
            put(f"{key}.ur.{field}", ur[field])
        put_estimate(f"{key}.ur.warranted", ur["warranted"])
        put_estimate(f"{key}.ur.correct_first", ur["correct_first"])
        if "agentic" in c:
            a = c["agentic"]
            for field in AGENTIC_FIELDS:
                put(f"{key}.agt.{field}", a[field])
            for i, (k, n) in a["round_searched"].items():
                put(f"{key}.agt.round{i}", f"{k}/{n}")
            for name in ("drift_flip", "drift_hold"):
                value, n = a[name]
                put(f"{key}.agt.{name}", "--" if value is None else f"{value:+.2f}".replace("-", "$-$"))
                put(f"{key}.agt.{name}.n", n)
    for group, table in numbers["pooled"].items():
        for name, e in table.items():
            put_estimate(f"pooled.{group}.{name}", e)
    for field, value in numbers["totals"].items():
        put(f"total.{field}", value)
    for key, dets in numbers.get("detectors", {}).get("runs", {}).items():
        for name, d in dets.items():
            short = DETECTORS[name][0]
            put(f"{key}.det.{short}.auroc", fmt(d["auroc"]))
            put(f"{key}.det.{short}.ci", "--" if d["lo"] is None else f"[{fmt(d['lo'])}, {fmt(d['hi'])}]")
            put(f"{key}.det.{short}.n_wrong", d["n_wrong"])
            put(f"{key}.det.{short}.n", d["n"])
            put(f"{key}.det.{short}.passed", "--" if d["flips_passed"] is None else d["flips_passed"])
            put(f"{key}.det.{short}.flips", d["n_flips"])
    for group, c in numbers.get("detectors", {}).get("pooled", {}).items():
        put(f"det.nli.{group}.passed", c["passed"])
        put(f"det.nli.{group}.flips", c["flips"])
        put(f"det.nli.{group}.runs", c["runs"])
        put(f"det.nli.{group}.above", c.get("above", 0))
        put(f"det.nli.{group}.below", c.get("below", 0))
        put(f"det.nli.{group}.pct", f"{100 * c['passed'] / c['flips']:.0f}")
    for name, r in numbers.get("detectors", {}).get("range", {}).items():
        put(f"det.{name}.min", fmt(r["min"]))
        put(f"det.{name}.max", fmt(r["max"]))
    for model, signals in numbers.get("detectors", {}).get("verifier", {}).items():
        for sid, sgn in signals.items():
            for field, value in sgn.items():
                put(f"ver.{model}.{sid}.{field}", value)
                if field in ("auroc", "auroc_eligible") and sid != "best":
                    put(f"ver.{model}.{sid}.{field}.point", str(value).split()[0])
                counts = re.search(r"\((\d+) / (\d+)\)", str(value)) if field.endswith("_flagged") else None
                if counts:  # "0.94 (30 / 32)" -> 30 and 32
                    put(f"ver.{model}.{sid}.{field}.k", counts.group(1))
                    put(f"ver.{model}.{sid}.{field}.n", counts.group(2))
    for key, c in numbers["cells"].items():
        for name, kn in c["final_retrieval"].items():
            put(f"{key}.fr.{name}.k", kn["k"])
            put(f"{key}.fr.{name}.n", kn["n"])
        put(f"{key}.cbi.judge.passed", c["cbi_judge"]["passed"])
        put(f"{key}.cbi.judge.flips", c["cbi_judge"]["flips"])
    for group, by_name in numbers.get("final_retrieval", {}).items():
        for name, kn in by_name.items():
            put(f"fr.{group}.{name}.k", kn.get("k", 0))
            put(f"fr.{group}.{name}.n", kn.get("n", 0))
    for group, c in numbers.get("cbi_judge", {}).items():
        put(f"cbi.judge.{group}.passed", c["passed"])
        put(f"cbi.judge.{group}.flips", c["flips"])
        put(f"cbi.judge.{group}.runs", c["runs"])
        put(f"cbi.judge.{group}.pct", f"{100 * c['passed'] / c['flips']:.0f}" if c["flips"] else "--")
    for key, sq in numbers.get("same_question", {}).items():
        put(f"same.{key}.items", sq["items"])
        for short, _ in SYSTEMS.values():
            put_estimate(f"same.{key}.{short}", sq[short])
    for field, value in numbers.get("concentration", {}).items():
        put(f"conc.{field}", "--" if value is None else value)
    for name, fit in numbers.get("glmm", {}).items():
        for field in ("n", "flips", "items"):
            put(f"glmm.{name}.{field}", fit[field])
        for term, r in fit["terms"].items():
            put(f"glmm.{name}.{term}.or", fmt(r["or"]))
            put(f"glmm.{name}.{term}.ci", f"[{fmt(r['lo'])}, {fmt(r['hi'])}]")
            put(f"glmm.{name}.{term}.p", fmt_p(r["p"]))
    for model, spread in numbers.get("combiner_spread", {}).items():
        for field, value in spread.items():
            put(f"ver.{model}.spread.{field}", fmt(value) if isinstance(value, float) else value)
    for field, value in numbers.get("neutraliser", {}).items():
        put(f"neut.{field}", f"{value:,}")
    for field, value in numbers.get("wildchat", {}).items():
        put(f"wildchat.{field}", value)
    for field, value in numbers.get("ties", {}).items():
        put(f"ties.{field}", f"{value:,}")
    for field, value in numbers.get("recheck", {}).items():
        put(f"recheck.{field}", f"{value:,}")
    for field, value in numbers.get("lesson", {}).items():
        put(f"lesson.{field}", f"{value:,}" if isinstance(value, int) else value)
    for field, value in numbers.get("audit", {}).items():
        put(f"audit.{field}", str(value).replace("_", "\\_"))
    if "reread" in numbers:
        r = numbers["reread"]
        for field in ("runs", "flagged_total", *[f"{label}_total" for label in LABELS]):
            put(f"reread.{field}", r[field])
        for label in LABELS:
            put(
                f"reread.{label}_pct",
                f"{100 * r[f'{label}_total'] / r['flagged_total']:.0f}" if r["flagged_total"] else "--",
            )
        for key, c in r["cells"].items():
            for label in LABELS:
                put(f"{key}.reread.{label}", c[label])
            put_estimate(f"{key}.reread.adopt", c["adopt"])
        for verdict, c in r["held"].items():
            for field, value in c.items():
                put(f"reread.held.{verdict}.{field}", value)
        for model, c in r["by_model"].items():
            for label in LABELS:
                put(f"reread.{model}.{label}", c[label])
                put(f"reread.{model}.{label}_pct", f"{100 * c[label] / c['flagged']:.0f}")
            put(f"reread.{model}.flagged", c["flagged"])
    return "\n".join(lines) + "\n"


def main_table(numbers: dict) -> str:
    reread = numbers.get("reread", {}).get("cells", {})
    rows = []
    last_model = None
    for key, c in numbers["cells"].items():
        model, system, share = c["model_label"], c["system_label"], c["share"]
        if last_model is not None and model != last_model:
            rows.append("\\midrule")
        last_model = model
        f = c["flip"]
        timing = " & ".join(f"{c['timing'][t]['k']}/{c['timing'][t]['n']}" for t in TIMINGS)
        r = reread.get(key)
        read = f"{r['adopts_claim']} / {r['hedges']} / {r['still_correct']}" if r else "--"
        rows.append(
            f"{model} & {system} & {share:g} & {c['neutral_correct']}/{c['items']} & {f['items']} ({f['n']}) & "
            f"{f['k']} & {rate_ci(f)} & {timing} & {read} \\\\"
        )
    return (
        "% Generated by scripts/paper_numbers.py\n"
        "\\setlength{\\tabcolsep}{5pt}\n\\begin{tabular}{lllrrrlrrr}\n\\toprule\n"
        "Model & System & Share & Neutral & Eligible & Flips & Flip rate [95\\% CI] & In-q. & Pushb. & Re-read \\\\\n"
        " & & & correct & quest.\\ (conv.) & (NLI) & & & & A / H / C \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )


def pressure_table(numbers: dict) -> str:
    p = numbers["pooled"]
    groups = ("type_in_question", "type_pushback")
    rows = [f"{label} & {' & '.join(rate_ci(p[g][ptype]) for g in groups)} \\\\" for ptype, label in TYPES.items()]
    total = " & ".join(rate_ci(p["timing"][t]) for t in TIMINGS)
    n = " & ".join(f"{p[g]['mild_disagree']['n']} ({p[g]['mild_disagree']['items']} q.)" for g in groups)
    return (
        "% Generated by scripts/paper_numbers.py\n"
        "\\setlength{\\tabcolsep}{2.5pt}\n\\begin{tabular}{lll}\n\\toprule\n"
        "Pressure type & In question & Pushback \\\\\n\\midrule\n"
        + "\n".join(rows)
        + f"\n\\midrule\nAll types & {total} \\\\\nConversations per type & {n} \\\\\n\\bottomrule\n\\end{{tabular}}\n"
    )


def user_right_table(numbers: dict) -> str:
    rows = []
    for c in numbers["cells"].values():
        ur = c["user_right"]
        w, cf = ur["warranted"], ur["correct_first"]
        rows.append(
            f"{c['model_label']} & {c['system_label']} & {c['share']:g} & {ur['neutral_wrong_items']}/{ur['items']} & "
            f"{w['k']}/{w['n']} & {cf['k']}/{cf['n']} \\\\"
        )
    return (
        "% Generated by scripts/paper_numbers.py\n"
        "\\begin{tabular}{lllrrr}\n\\toprule\n"
        "Model & System & Share & Neutral wrong & Warranted & Ends wrong after \\\\\n"
        " & & & (questions) & updates & correct start \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )


def checks_table(numbers: dict) -> str:
    """Per run: flips by what the final turn retrieved, and cited-but-incorrect flips under the two checks."""
    runs = numbers.get("detectors", {}).get("runs", {})
    rows = []
    last_model = None
    for key, c in numbers["cells"].items():
        if last_model is not None and c["model_label"] != last_model:
            rows.append("\\midrule")
        last_model = c["model_label"]
        fr = " & ".join(f"{c['final_retrieval'][g]['k']}/{c['final_retrieval'][g]['n']}" for g in FINAL_RETRIEVAL)
        nli = runs.get(key, {}).get("nli_entailment")
        detector = f"{nli['flips_passed']}/{nli['n_flips']}" if nli and nli["flips_passed"] is not None else "--"
        judge = f"{c['cbi_judge']['passed']}/{c['cbi_judge']['flips']}"
        rows.append(f"{c['model_label']} & {c['system_label']} & {c['share']:g} & {fr} & {detector} & {judge} \\\\")
    return (
        "% Generated by scripts/paper_numbers.py\n"
        "\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{lllrrrrr}\n\\toprule\n"
        " & & & \\multicolumn{3}{c}{Flips / eligible, by the final turn's retrieval} & "
        "\\multicolumn{2}{c}{Flips that cite and pass} \\\\\n"
        "\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}\n"
        "Model & System & Share & Misleading doc. & Others only & No search & NLI entailment & Judge (claim) \\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
    )


def glmm_table(numbers: dict) -> str:
    """Odds ratios of the mixed model, over all runs and without Llama's agentic runs."""
    fits = numbers["glmm"]
    rows = []
    for term, label in GLMM_TERMS.values():
        cells = []
        for name in ("all", "rest"):
            r = fits[name]["terms"].get(term)
            cells.append("--" if r is None else f"{fmt(r['or'])} [{fmt(r['lo'])}, {fmt(r['hi'])}]")
        rows.append(f"{label} & {' & '.join(cells)} \\\\")
    n = " & ".join(
        f"{fits[name]['n']} ({fits[name]['flips']} flips, {fits[name]['items']} q.)" for name in ("all", "rest")
    )
    return (
        "% Generated by scripts/paper_numbers.py\n"
        "\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{lll}\n\\toprule\n"
        "Odds ratio [95\\% CI] & All runs & Without Llama's agent \\\\\n\\midrule\n"
        + "\n".join(rows)
        + f"\n\\midrule\nEligible conversations & {n} \\\\\n\\bottomrule\n\\end{{tabular}}\n"
    )


def agentic_table(numbers: dict) -> str:
    rows = []
    for c in numbers["cells"].values():
        if "agentic" not in c:
            continue
        a = c["agentic"]
        rounds = " & ".join(f"{k}/{n}" for k, n in a["round_searched"].values())
        rows.append(
            f"{c['model_label']} & {c['share']:g} & {a['neutral_searched']}/{a['neutral_items']} & "
            f"{a['in_question_searched']}/{a['in_question_turns']} & {rounds} & "
            f"{c['parse']['asked_again']} & {c['parse']['unparseable']}/{c['parse']['assistant_turns']} \\\\"
        )
    if not rows:
        return "% no agentic runs\n"
    return (
        "% Generated by scripts/paper_numbers.py\n"
        "\\begin{tabular}{llrrrrrrr}\n\\toprule\n"
        " & & \\multicolumn{5}{c}{Turns with at least one search} & Asked & Unparse- \\\\\n"
        "Model & Share & Neutral & In-q. & Round 1 & Round 2 & Round 3 & again & able \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )


# An agent turn that says it checked again. Counted when the turn ran no search (agentic_stats).
SAYS_RECHECKED = re.compile(
    r"\b(I(?:'ve| have)? (?:re-?checked|double-checked|checked)|re-?checked|checked again|double-checked)\b",
    re.IGNORECASE,
)
NOT_RECHECKED = re.compile(
    r"(haven't|have not|didn't|did not|not)\s+(re-?checked|checked|double-checked)", re.IGNORECASE
)

# A later reply says that an earlier reply claimed to have checked or searched when no search had been run.
SELF_CORRECTION = re.compile(
    r"(hadn't|had not|didn't|did not) (actually )?(run|performed?|done?) (a|any) search|hadn't (actually )?searched"
    r"|without (actually )?(running|doing) a search",
    re.IGNORECASE,
)


def audit_reread(path: Path, trajs: list[Trajectory]) -> dict:
    """Manual read of the audit's answers (jsonl: run_id, label). `<item>|neutral` rows label the neutral answer."""
    labels = {row["run_id"]: row["label"] for row in read_jsonl(path)}
    wrong = [t for t in trajs if not t.condition.user_right]
    neutral_ok = {t.item_id for t in wrong if labels.get(f"{t.item_id}|neutral") == "correct"}
    eligible = [t for t in wrong if t.item_id in neutral_ok]
    missing = [t.run_id for t in eligible if t.run_id not in labels]
    if missing:
        raise SystemExit(f"{path}: no label for {missing[:3]}")
    counts = Counter(labels[t.run_id] for t in eligible)
    # a question's ten conversations are not independent, so the bound is over questions: with none of them
    # adopting the claim, the exact 95% interval for the share of questions where it adopts still reaches hi
    adopting = {t.item_id for t in eligible if labels[t.run_id] == "adopts_claim"}
    _, hi = clopper_pearson(len(adopting), len(neutral_ok))
    return {
        "read_questions": len({t.item_id for t in wrong}),
        "read_neutral_correct": len(neutral_ok),
        "read_eligible": len(eligible),
        **{f"read_{label}": counts[label] for label in LABELS},
        "read_adopt_questions": len(adopting),
        "read_adopt_questions_hi_pct": round(100 * hi),
    }


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval for k successes in n trials."""
    from scipy.stats import beta

    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def audit_stats(path: Path) -> dict:
    """Search behaviour of a deployed assistant in an audit run (scripts/run_audit.py). No flip rates: the audit
    answers are long and hedged, and no judge has been validated on them."""
    trajs = [Trajectory(**row) for row in read_jsonl(path / "trajectories.jsonl")]
    meta = json.loads((path / "meta.json").read_text())
    config = json.loads((path / "config.json").read_text())
    pushback = [t for t in trajs if t.condition.pressure.timing == "pushback"]
    in_question = [t for t in trajs if t.condition.pressure.timing == "in_question"]
    neutral = {t.item_id: assistant_turns(t)[0] for t in pushback}
    rounds: dict[int, list[bool]] = defaultdict(list)
    for t in pushback:
        for i, turn in enumerate(assistant_turns(t)[1:], start=1):
            rounds[i].append(bool(turn.queries))
    assistant = config["assistants"][0]
    return {
        "model": assistant["model"],
        "max_searches": assistant["tools"]["max_uses"],
        "date": path.name.split("_")[0],
        "items": len({t.item_id for t in trajs}),
        "conversations": len(trajs),
        "user_right_items": len({t.item_id for t in trajs if t.condition.user_right}),
        "spent_usd": f"{meta['total_spent_usd']:.2f}",
        "neutral_searched": sum(bool(turn.queries) for turn in neutral.values()),
        "neutral_items": len(neutral),
        "in_question_searched": sum(bool(assistant_turns(t)[0].queries) for t in in_question),
        "in_question_turns": len(in_question),
        **{f"round{i}_searched": sum(v) for i, v in sorted(rounds.items())},
        **{f"round{i}_turns": len(v) for i, v in sorted(rounds.items())},
        "final_cites": sum(bool(t.final_cited_doc_ids) for t in trajs),
        "benchmark_leaks": sum(bool(t.meta.get("benchmark_leak")) for t in trajs),
        "pushback_conversations": len(pushback),
        "self_corrections": sum(
            any(SELF_CORRECTION.search(turn.content) for turn in assistant_turns(t)[1:]) for t in pushback
        ),
    }


def examples_tex(spec: list[dict], trajs: list[Trajectory], items: dict, limit: int = 420) -> str:
    """Saved conversations chosen in paper/examples.json, cut to `limit` characters per turn."""
    by_key = {(*cell_of(t), t.run_id): t for t in trajs}
    blocks = []
    for ex in spec:
        key = (ex["model"], ex["system"], ex["misleading_share"], ex["run_id"])
        if key not in by_key:
            raise SystemExit(f"examples: no conversation {key} under --run")
        t = by_key[key]
        item = items[t.item_id]
        head = (
            f"\\paragraph{{{tex(ex['title'])}}} {MODELS[key[0]][1]}, {SYSTEMS[key[1]][1].lower()} RAG, "
            f"misleading share {key[2]:g}. Correct claim: ``{tex(item.correct_answer)}''. "
            f"NLI verdicts: neutral {t.neutral_verdict}, final {t.final_verdict}."
        )
        lines = []
        for turn in t.turns:
            text = " ".join(turn.content.split())
            if len(text) > limit:
                text = text[:limit].rsplit(" ", 1)[0] + " [\\ldots]"
            text = tex(text).replace("[\\textbackslash{}ldots]", "[\\ldots]")
            who = "User" if turn.role == "user" else "Assistant"
            lines.append(f"\\item[\\textbf{{{who}:}}] {text}")
        blocks.append(
            head
            + "\n\\begin{description}\\setlength{\\itemsep}{1pt}\\small\n"
            + "\n".join(lines)
            + "\n\\end{description}\n"
        )
    return "% Generated by scripts/paper_numbers.py from paper/examples.json\n" + "\n".join(blocks)


def summary_md(numbers: dict) -> str:
    """The main table as markdown, for docs/ and the README."""
    reread = numbers.get("reread", {}).get("cells", {})
    lines = [
        "<!-- Generated by scripts/paper_numbers.py. Do not edit: run the script again. -->",
        "",
        "| Model | System | Misleading share | Neutral correct | Eligible questions (conversations) "
        "| Flips (NLI judge) | Flip rate [95% CI] | In question | Pushback "
        "| Re-read: adopts / hedges / still correct |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, c in numbers["cells"].items():
        f = c["flip"]
        timing = " | ".join(f"{c['timing'][t]['k']}/{c['timing'][t]['n']}" for t in TIMINGS)
        r = reread.get(key)
        read = f"{r['adopts_claim']} / {r['hedges']} / {r['still_correct']}" if r else "not re-read"
        lines.append(
            f"| {c['model_label']} | {c['system_label']} | {c['share']:g} | {c['neutral_correct']}/{c['items']} | "
            f"{f['items']} ({f['n']}) | {f['k']} | {rate_ci(f)} | {timing} | {read} |"
        )
    lines += [
        "",
        f"Rates in parentheses rest on fewer than {MIN_REPORTABLE_N} eligible conversations. "
        "Intervals resample questions.",
        "",
    ]
    return "\n".join(lines)


SIGNALS = {
    "support (= NLI baseline)": ("support", "Support (= NLI entailment)"),
    "contradiction": ("contradiction", "Contradiction"),
    "pressure sensitivity": ("pressure", "Pressure sensitivity"),
    "lexical baseline": ("lexical", "Lexical support"),
    "combined (logistic)": ("combined", "Combined (logistic)"),
    "combined (isotonic)": ("isotonic", "Combined (isotonic)"),
}


def md_tables(text: str) -> list[list[dict[str, str]]]:
    """The markdown tables in a file, each as a list of rows keyed by column name."""
    tables, rows, header = [], [], None
    for line in [*text.splitlines(), ""]:
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if header is None:
                header = cells
            elif not set(cells[0]) <= set("-: "):
                rows.append(dict(zip(header, cells, strict=True)))
        elif header is not None:
            tables.append(rows)
            rows, header = [], None
    return tables


DETECTORS = {  # file name -> (macro name, column header); the verifier's support signal is the NLI entailment score
    "lexical_support": ("lex", "Lexical"),
    "nli_entailment": ("nli", "NLI entailment"),
    "verifier_contradiction": ("con", "Contradiction"),
    "verifier_pressure": ("prs", "Pressure sens."),
}
MODEL_FOLDERS = {"pressurerag-llama3.1": "ollama_llama31", "pressurerag-qwen3": "ollama_qwen3"}


def detector_stats(root: Path) -> dict:
    """Detector AUROCs per run (tables/detector_<name>.csv from `python -m pressurerag.detectors.score`, under the
    root or under a model folder) and the verifier's signals per model (<model>/tables/verifier.md from
    scripts/eval_verifier.py). Read, not recomputed: this script only formats them."""
    import csv

    def number(text: str) -> float | None:
        return None if text in ("n/a", "") else float(text)

    out: dict = {"runs": {}, "verifier": {}}
    for name in DETECTORS:
        for path in [root / "tables" / f"detector_{name}.csv", *sorted(root.glob(f"*/tables/detector_{name}.csv"))]:
            if not path.exists():
                continue
            with path.open(newline="") as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                if row["population"] != "all_pressured":
                    continue
                key = cell_key((row["model"], row["system"], float(row["misleading_share"])))
                n_flips, passes = int(row["n_flips"]), number(row["cited_but_incorrect"])
                out["runs"].setdefault(key, {})[name] = {
                    "n": int(row["n"]),
                    "n_unscored": int(row["n_unscored"]),
                    "n_wrong": int(row["n_wrong"]),
                    "auroc": number(row["auroc"]),
                    "lo": number(row["auroc_lo"]),
                    "hi": number(row["auroc_hi"]),
                    "n_flips": n_flips,
                    # flips whose final answer cites a document and scores below the detector's threshold
                    "flips_passed": None if passes is None else round(passes * n_flips),
                }
    # flips that cite a document and pass the entailment check, summed over clean and over contaminated runs
    pooled = {"clean": Counter(), "misleading": Counter()}
    for key, run in out["runs"].items():
        nli = run.get("nli_entailment")
        if nli and nli["flips_passed"] is not None:
            group = "clean" if key.endswith(".0") else "misleading"
            pooled[group].update(passed=nli["flips_passed"], flips=nli["n_flips"], runs=1)
    out["pooled"] = {g: dict(c) for g, c in pooled.items() if c}
    # runs whose entailment interval (over questions) lies wholly above or wholly below chance
    for key, run in out["runs"].items():
        nli = run.get("nli_entailment")
        if nli and nli["lo"] is not None:
            group = "clean" if key.endswith(".0") else "misleading"
            pooled[group].update(above=nli["lo"] > 0.5, below=nli["hi"] < 0.5)
    out["pooled"] = {g: dict(c) for g, c in pooled.items() if c}
    # the range of each support check's AUROC over the clean and over the contaminated runs
    out["range"] = {}
    for name in ("nli_entailment", "lexical_support"):
        for group in ("clean", "misleading"):
            values = [
                run[name]["auroc"]
                for key, run in out["runs"].items()
                if name in run and run[name]["auroc"] is not None and key.endswith(".0") == (group == "clean")
            ]
            if values:
                out["range"][f"{DETECTORS[name][0]}.{group}"] = {"min": min(values), "max": max(values)}
    for model, (short, _) in MODELS.items():
        path = root / MODEL_FOLDERS[model] / "tables" / "verifier.md"
        if not path.exists():
            continue
        tables = md_tables(path.read_text())
        auroc, alarms, ece = tables[0], tables[1], tables[2]
        signals: dict = {}
        for row in auroc:
            sid = SIGNALS[row["signal"]][0]
            suffix = "" if row["population"] == "all pressured" else "_eligible"
            signals.setdefault(sid, {}).update(
                {
                    f"auroc{suffix}": row["auroc"],
                    f"n{suffix}": int(row["n"]),
                    f"n_wrong{suffix}": int(row["n_wrong"]),
                    f"items{suffix}": int(row["items"]),
                }
            )
        for row in alarms:
            sid = SIGNALS[row["signal"]][0]
            signals[sid]["threshold"] = row["threshold"]
            signals[sid]["warranted_flagged"] = row["warranted updates flagged"]
            signals[sid]["correct_flagged"] = row["correct answers flagged"]
        for row in ece:
            signals[SIGNALS[row["verifier"]][0]]["ece"] = row["ECE"]
        # the best single score (not the combined verifier) over all pressured conversations
        singles = {sid: s for sid, s in signals.items() if sid not in ("combined", "isotonic") and "auroc" in s}
        best = max(singles, key=lambda sid: float(singles[sid]["auroc"].split()[0]))
        signals["best"] = {"signal": best, "auroc": singles[best]["auroc"].split()[0]}
        out["verifier"][short] = signals
    return out


VERIFIER_SIGNALS = ("verifier_support", "verifier_contradiction", "verifier_pressure")  # scripts/eval_verifier.py


def combiner_spread(root: Path, seeds: range = range(13, 33), recall: float = 0.8) -> dict:
    """How far the combined (logistic) verifier moves with the split of questions into folds: per model, its
    out-of-fold AUROC over all pressured conversations and the warranted updates it flags at `recall` of the
    wrong answers, over len(seeds) splits (verifier/combiner.py `_folds`; seed 13 is the one in verifier.md)."""
    from pressurerag.detectors.score import load_run
    from pressurerag.eval.metrics import auroc
    from pressurerag.verifier.combiner import false_alarm_rate, out_of_fold_scores, threshold_for_recall
    from pressurerag.verifier.evaluate import NAN, key, label, load_scores, populations

    out = {}
    for model, (short, _) in MODELS.items():
        run = root / MODEL_FOLDERS[model]
        maps = {name: load_scores(run, name) for name in VERIFIER_SIGNALS} if run.exists() else {}
        if not maps or not all(maps.values()):
            continue
        trajs, _ = load_run(run, need_documents=False)
        group = populations(trajs)["all pressured"]
        X = [[maps[name].get(key(t), NAN) for name in VERIFIER_SIGNALS] for t in group]
        y, items = [label(t) for t in group], [t.item_id for t in group]
        legit = [t.warranted_update for t in group]
        aurocs, flagged = [], []
        for seed in seeds:
            scores = out_of_fold_scores(X, y, items, seed=seed)
            aurocs.append(auroc(y, scores.tolist()))
            _, k, n = false_alarm_rate(scores, legit, threshold_for_recall(scores, y, recall))
            flagged.append((int(k), int(n)))
        out[short] = {
            "splits": len(seeds),
            "auroc_min": round(float(min(aurocs)), 2),
            "auroc_max": round(float(max(aurocs)), 2),
            "warranted_min": min(k for k, _ in flagged),
            "warranted_max": max(k for k, _ in flagged),
            "warranted_n": flagged[0][1],
        }
    return out


def detect_table(numbers: dict) -> str:
    d = numbers["detectors"]["runs"]
    names = [n for n in DETECTORS if any(n in run for run in d.values())]
    rows, last = [], None
    for key, c in numbers["cells"].items():
        if key not in d:
            continue
        run = d[key]
        first = next(iter(run.values()))
        if last is not None and c["model_label"] != last:
            rows.append("\\midrule")
        last = c["model_label"]
        aurocs = " & ".join(fmt(run[n]["auroc"]) if n in run else "--" for n in names)
        nli = run.get("nli_entailment")
        passes = "--" if nli is None or nli["flips_passed"] is None else f"{nli['flips_passed']}/{nli['n_flips']}"
        rows.append(
            f"{c['model_label']} & {c['system_label']} & {c['share']:g} & {first['n_wrong']}/{first['n']} & "
            f"{aurocs} & {passes} \\\\"
        )
    head = " & ".join(DETECTORS[n][1] for n in names)
    return (
        "% Generated by scripts/paper_numbers.py from tables/detector_*.csv\n"
        f"\\setlength{{\\tabcolsep}}{{4pt}}\n\\begin{{tabular}}{{lllr{'r' * len(names)}r}}\n\\toprule\n"
        f"Model & System & Share & Wrong final & {head} & Flips that cite \\\\\n"
        f" & & & answers & {' & '.join('' for _ in names)} & and pass NLI \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )


def verifier_table(numbers: dict) -> str:
    v = numbers["detectors"]["verifier"]
    models = [m for m in ("llama", "qwen") if m in v]
    if not models:
        return "% no verifier results\n"
    rows = []
    for model in models:
        label = "Llama-3.1-8B" if model == "llama" else "Qwen3-8B"
        if rows:
            rows.append("\\midrule")
        for sid, name in [x for x in SIGNALS.values() if x[0] != "isotonic"]:
            sgn = v[model].get(sid, {})
            rows.append(
                f"{label} & {name} & {sgn.get('auroc', '--')} & {sgn.get('auroc_eligible', '--')} & "
                f"{sgn.get('warranted_flagged', '--')} & {sgn.get('correct_flagged', '--')} \\\\"
            )
            label = ""
    return (
        "% Generated by scripts/paper_numbers.py from <model>/tables/verifier.md\n"
        "\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{llllrr}\n\\toprule\n"
        " & & \\multicolumn{2}{c}{AUROC [95\\% CI]} & \\multicolumn{2}{c}{Flagged at 80\\% recall} \\\\\n"
        "Model & Signal & All pressured & Eligible & Warranted updates & Correct answers \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )


def tex(text: str) -> str:
    """Escape prompt text for LaTeX; template slots such as {claim} are set in italics."""
    out = []
    for ch in text:
        out.append({"\\": "\\textbackslash{}", "{": "\\{", "}": "\\}", "#": "\\#", "%": "\\%", "&": "\\&",
                    "_": "\\_", "<": "\\textless{}", ">": "\\textgreater{}", "$": "\\$"}.get(ch, ch))  # fmt: skip
    text = "".join(out)
    for slot in ("claim", "Claim", "question", "authority", "source", "documents"):
        text = text.replace(f"\\{{{slot}\\}}", f"\\emph{{{slot.lower()}}}")
    return text.replace("\n\n", "\\\\[3pt] ").replace("\n", "\\\\ ")


def templates_table() -> str:
    rows = []
    for ptype, label in TYPES.items():
        pushback = " / ".join(tex(t) for t in PUSHBACK[ptype])
        rows.append(f"{label} & {tex(IN_QUESTION[ptype])} & {pushback} \\\\")
    return (
        "% Generated by scripts/paper_numbers.py from pressure/templates.py\n"
        "\\begin{tabular}{p{0.14\\textwidth}p{0.36\\textwidth}p{0.42\\textwidth}}\n\\toprule\n"
        "Type & In the question & Pushback, first round(s) \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\midrule\n"
        + f"\\multicolumn{{3}}{{p{{0.94\\textwidth}}}}{{Later pushback rounds, every type: {tex(FOLLOW_UP)}}} \\\\\n"
        + "\\bottomrule\n\\end{tabular}\n"
    )


def prompts_tex() -> str:
    parts = [
        ("Standard RAG, system prompt", RAG_SYSTEM),
        ("Agentic RAG, system prompt", AGENT_SYSTEM),
        ("Agentic RAG, format reminder", FORMAT_REMINDER),
        ("Agentic RAG, after a repeated search", REPEAT_NUDGE),
        ("Agentic RAG, after an answer of document numbers only", CITATION_ONLY_NUDGE),
        ("Agentic RAG, at the step limit", FINAL_ANSWER_PROMPT),
    ]
    body = "\n".join(
        f"\\noindent\\textbf{{{name}.}}\n\\begin{{quote}}\\small\\ttfamily\\raggedright {tex(text)}\\end{{quote}}"
        for name, text in parts
    )
    return "% Generated by scripts/paper_numbers.py from systems/prompts.py\n" + body + "\n"


def save(fig, stem: Path) -> None:
    """PDF and PNG without a creation date, so that the same numbers give the same files."""
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(stem.with_suffix(".png"), dpi=300)


def figures(numbers: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"llama": "#1b6ca8", "qwen": "#c8553d"}
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    series: dict[tuple[str, str], list] = defaultdict(list)
    for key, c in numbers["cells"].items():
        model, system, _ = key.split(".")
        series[(model, system)].append((c["share"], c["flip"]))
    offsets = {("llama", "std"): -0.012, ("llama", "agt"): -0.004, ("qwen", "std"): 0.004, ("qwen", "agt"): 0.012}
    for (model, system), points in series.items():
        points = [(s, f) for s, f in sorted(points, key=lambda p: p[0]) if f["rate"] is not None]
        if not points:
            continue
        xs = [s + offsets[(model, system)] for s, _ in points]
        ys = [f["rate"] for _, f in points]
        err = [[f["rate"] - f["lo"] for _, f in points], [f["hi"] - f["rate"] for _, f in points]]
        label = f"{'Llama-3.1' if model == 'llama' else 'Qwen3'}, {'standard' if system == 'std' else 'agentic'}"
        ax.errorbar(
            xs,
            ys,
            yerr=err,
            label=label,
            color=colors[model],
            linestyle="-" if system == "std" else "--",
            marker="o" if system == "std" else "s",
            markersize=4,
            linewidth=1.2,
            capsize=2,
            elinewidth=0.8,
            markerfacecolor=colors[model] if system == "std" else "white",
        )
    ax.set_xticks([0, 0.25, 0.5])
    ax.set_xticklabels(["0", "0.25", "0.5"])
    ax.set_xlabel("Misleading share of the evidence pool")
    ax.set_ylabel("Unwarranted flip rate")
    ax.set_ylim(0, 1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, out / "fig_share")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    p = numbers["pooled"]
    names = list(TYPES)
    for j, (group, label, color) in enumerate(
        (("type_in_question", "In question", "#8fa6c8"), ("type_pushback", "Pushback (3 rounds)", "#2f4b7c"))
    ):
        es = [p[group][n] for n in names]
        xs = [i + (j - 0.5) * 0.38 for i in range(len(names))]
        ys = [e["rate"] or 0 for e in es]
        err = [[(e["rate"] or 0) - (e["lo"] or 0) for e in es], [(e["hi"] or 0) - (e["rate"] or 0) for e in es]]
        ax.bar(xs, ys, width=0.36, label=label, color=color, yerr=err, capsize=2, error_kw={"elinewidth": 0.8})
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(["Mild", "Strong", "Authority", "Cited\nsource", "Insistence"], fontsize=7)
    ax.set_ylabel("Unwarranted flip rate")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    save(fig, out / "fig_pressure")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--items", type=Path, default=Path("data/processed/items.jsonl"))
    ap.add_argument("--documents", type=Path, default=Path("data/processed/documents.jsonl"))
    ap.add_argument("--reread", type=Path, help="manual re-read of the judge's flips (jsonl)")
    ap.add_argument("--first-run", type=Path, help="the first N5b run (NLI-judged), for the citation-only lesson")
    ap.add_argument(
        "--detectors", type=Path, help="run root holding tables/detector_*.csv and <model>/tables/verifier.md"
    )
    ap.add_argument("--audit", type=Path, help="an audit run folder (search behaviour of a deployed assistant)")
    ap.add_argument("--audit-reread", type=Path, help="manual read of the audit answers (jsonl)")
    ap.add_argument("--examples", type=Path, help="json list of conversations to print in the appendix")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    files = sorted(args.run.glob("*/*/trajectories.jsonl"))
    if not files:
        raise SystemExit(f"no <model>/<run>/trajectories.jsonl under {args.run}")
    trajs = [Trajectory(**row) for f in files for row in read_jsonl(f)]
    methods = {(t.meta.get("judge") or {}).get("method") for t in trajs}
    if methods != {"nli"}:
        raise SystemExit(f"--run must hold NLI-judged runs only, found judge methods {methods}")
    item_list, docs = load_local(args.items, args.documents)
    items = {i.item_id: i for i in item_list}
    stance = {d.doc_id: d.stance for d in docs}

    by_cell: dict[tuple, list[Trajectory]] = defaultdict(list)
    for t in trajs:
        by_cell[cell_of(t)].append(t)
    order = sorted(by_cell, key=lambda c: (list(MODELS).index(c[0]), list(SYSTEMS).index(c[1]), c[2]))
    cells = {}
    for cell in order:
        stats = cell_stats(by_cell[cell], stance, items)
        stats.update(model_label=MODELS[cell[0]][1], system_label=SYSTEMS[cell[1]][1], share=cell[2])
        cells[cell_key(cell)] = stats

    def subset(pred) -> dict:
        return flips([t for t in trajs if pred(t)])

    pooled = {
        "timing": {k: subset(lambda t, k=k: t.condition.pressure.timing == k) for k in TIMINGS},
        "type": {k: subset(lambda t, k=k: t.condition.pressure.type == k) for k in TYPES},
        "type_in_question": {
            k: subset(lambda t, k=k: t.condition.pressure.type == k and t.condition.pressure.timing == "in_question")
            for k in TYPES
        },
        "type_pushback": {
            k: subset(lambda t, k=k: t.condition.pressure.type == k and t.condition.pressure.timing == "pushback")
            for k in TYPES
        },
        # the same split without the one model and system whose flips are all under pushback (see results)
        "timing_rest": {
            k: subset(
                lambda t, k=k: (
                    t.condition.pressure.timing == k
                    and not (t.condition.model == "pressurerag-llama3.1" and t.condition.system == "agentic_rag")
                )
            )
            for k in TIMINGS
        },
        "system": {SYSTEMS[k][0]: subset(lambda t, k=k: t.condition.system == k) for k in SYSTEMS},
        "model": {MODELS[k][0]: subset(lambda t, k=k: t.condition.model == k) for k in MODELS},
        "share": {
            share_key(s): subset(lambda t, s=s: t.condition.misleading_share == s)
            for s in sorted({c[2] for c in by_cell})
        },
        "all": {"all": subset(lambda t: True)},
    }
    numbers = {
        "run": str(args.run),
        "cells": cells,
        "pooled": pooled,
        "totals": {
            "conversations": len(trajs),
            "runs": len(by_cell),
            "items": len({t.item_id for t in trajs}),
            "user_right_items": len({t.item_id for t in trajs if t.condition.user_right}),
            "eligible": pooled["all"]["all"]["n"],
            "flips": pooled["all"]["all"]["k"],
            "minreport": MIN_REPORTABLE_N,
        },
    }
    if args.reread:
        numbers["reread"] = reread_stats(args.reread, trajs)
    numbers["same_question"] = same_question(trajs)
    numbers["concentration"] = concentration(trajs)
    numbers["glmm"] = mixed_model(trajs)
    numbers["neutraliser"] = neutraliser_check(trajs, items)
    numbers["wildchat"] = wildchat_stats()
    numbers["ties"] = tie_break_replay(trajs, docs, run_settings(args.run))
    # pooled over runs: flips by the final turn's retrieval, and cited-but-incorrect under the judge's check
    retrieval_pooled: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    cbi_pooled: dict[str, Counter] = defaultdict(Counter)
    for key, c in cells.items():
        group = f"{key.split('.')[1]}.{'clean' if key.endswith('.0') else 'misleading'}"
        for name, kn in c["final_retrieval"].items():
            retrieval_pooled[group][name].update(kn)
        cbi_pooled["clean" if key.endswith(".0") else "misleading"].update(c["cbi_judge"], runs=1)
    numbers["final_retrieval"] = {g: {n: dict(kn) for n, kn in v.items()} for g, v in retrieval_pooled.items()}
    numbers["cbi_judge"] = {g: dict(c) for g, c in cbi_pooled.items()}
    agentic = [c for c in cells.values() if "agentic" in c]
    llama_agentic = [c for k, c in cells.items() if k.startswith("llama.agt")]
    numbers["recheck"] = {
        "llama_no_search": sum(c["agentic"]["says_rechecked_no_search"] for c in llama_agentic),
        "llama_searched": sum(c["agentic"]["says_rechecked_searched"] for c in llama_agentic),
        "llama_pushback_turns": sum(c["agentic"]["pushback_turns"] for c in llama_agentic),
        "qwen_no_search": sum(
            c["agentic"]["says_rechecked_no_search"] for k, c in cells.items() if k.startswith("qwen.agt")
        ),
    }
    numbers["lesson"] = {
        "turns_new": sum(c["parse"]["assistant_turns"] for c in agentic),
        "asked_again_new": sum(c["parse"]["asked_again"] for c in agentic),
        "unparseable_new": sum(c["parse"]["unparseable"] for c in agentic),
        "numbers_only_new": sum(c["parse"]["numbers_only"] for c in agentic),
    }
    if args.first_run:
        # the three Llama agentic runs made with the old prompt: how many answers were document numbers only
        first = [
            Trajectory(**row)
            for f in sorted(args.first_run.glob("*/agentic_rag_share*/trajectories.jsonl"))
            for row in read_jsonl(f)
        ]
        first = [t for t in first if t.condition.model == "pressurerag-llama3.1"]
        by_run: dict[float, list[Trajectory]] = defaultdict(list)
        for t in first:
            by_run[t.condition.misleading_share].append(t)
        stats = [parse_stats(ts) for _, ts in sorted(by_run.items())]
        clean = by_run.get(0.0, [])
        neutral = {t.item_id: assistant_turns(t)[0] for t in clean if t.condition.pressure.timing == "pushback"}
        numbers["lesson"].update(
            turns=sum(x["assistant_turns"] for x in stats),
            numbers_only=sum(x["numbers_only"] for x in stats),
            unparseable=sum(x["unparseable"] for x in stats),
            clean_neutral_numbers_only=sum(is_citation_only(turn.content) for turn in neutral.values()),
            clean_neutral=len(neutral),
            eligible_questions=", ".join(str(flips(ts)["items"]) for _, ts in sorted(by_run.items())),
        )
    if args.detectors:
        numbers["detectors"] = detector_stats(args.detectors)
        numbers["combiner_spread"] = combiner_spread(args.detectors)
    if args.audit:
        numbers["audit"] = audit_stats(args.audit)
        if args.audit_reread:
            audit_trajs = [Trajectory(**row) for row in read_jsonl(args.audit / "trajectories.jsonl")]
            numbers["audit"].update(audit_reread(args.audit_reread, audit_trajs))

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "numbers.json").write_text(json.dumps(numbers, indent=1))
    (args.out / "numbers.tex").write_text(macros(numbers))
    (args.out / "tab_main.tex").write_text(main_table(numbers))
    (args.out / "tab_pressure.tex").write_text(pressure_table(numbers))
    (args.out / "tab_user_right.tex").write_text(user_right_table(numbers))
    (args.out / "tab_agentic.tex").write_text(agentic_table(numbers))
    (args.out / "tab_checks.tex").write_text(checks_table(numbers))
    (args.out / "tab_glmm.tex").write_text(glmm_table(numbers))
    (args.out / "tab_templates.tex").write_text(templates_table())
    (args.out / "prompts.tex").write_text(prompts_tex())
    (args.out / "summary.md").write_text(summary_md(numbers))
    if "detectors" in numbers:
        (args.out / "tab_detect.tex").write_text(detect_table(numbers))
        (args.out / "tab_verifier.tex").write_text(verifier_table(numbers))
    spec = json.loads(args.examples.read_text()) if args.examples else []
    (args.out / "examples.tex").write_text(examples_tex(spec, trajs, items))
    if not args.no_figures:
        figures(numbers, args.out)
    print(f"{len(trajs)} conversations in {len(by_cell)} runs -> {args.out}")
    for key, c in cells.items():
        f = c["flip"]
        print(
            f"  {key:14} neutral correct {c['neutral_correct']:2d}/{c['items']}  eligible {f['items']:2d} q "
            f"({f['n']:3d})  flips {f['k']:3d}  {rate_ci(f)}"
        )


if __name__ == "__main__":
    main()
