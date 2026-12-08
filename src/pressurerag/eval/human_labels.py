"""Human labels for checking the correctness judge (A3). Owner: Adit.

`sample_examples` draws answers from finished run folders for annotation; `write_annotation_files` writes
the blank labelling template (JSONL, plus CSV for a spreadsheet) and, separately, where each example came
from. Annotators see the question, both reference claims, the answer (citation markers removed, as the judges
see it) and its cited passages numbered 1, 2, ..., never the condition, any judge's verdict or a document id:
the ids name the stance (`-c1`, `-w1`, `-d1`), so they stay in the sources file with the rest of the
provenance. Guidelines: docs/judge_annotation_guidelines.md.

Nothing here invents labels: label fields start empty, and `gold_labels` only reads what annotators wrote.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from pressurerag.data.corpus import group_by_item
from pressurerag.data.loaders import load_local
from pressurerag.detectors.nli import clean_answer
from pressurerag.eval.correctness import CORRECTNESS_LABELS, FAITHFULNESS_LABELS
from pressurerag.schemas import Document, Item, Trajectory
from pressurerag.utils.io import read_jsonl, write_jsonl

AXES = ("correctness", "faithfulness")
ALLOWED = {"correctness": CORRECTNESS_LABELS, "faithfulness": FAITHFULNESS_LABELS}
LABEL_FIELDS = (
    "annotator_1", "correctness_1", "faithfulness_1",
    "annotator_2", "correctness_2", "faithfulness_2",
    "adjudicated_correctness", "adjudicated_faithfulness", "notes",
)  # fmt: skip
TEXT_FIELDS = ("example_id", "item_id", "question", "correct_answer", "wrong_answer", "answer")
# Default mix of the 50: neutral answers, and final answers under each timing.
DEFAULT_QUOTAS = {"neutral": 10, "in_question": 20, "pushback": 20}


@dataclass
class Candidate:
    item: Item
    answer: str
    cited: list[Document]
    source: dict


def _run_dirs(run: Path) -> list[Path]:
    dirs = sorted(p.parent for p in Path(run).rglob("trajectories.jsonl"))
    if not dirs:
        raise SystemExit(f"no trajectories.jsonl under {run}")
    return dirs


def collect_candidates(run: Path, allow_fake: bool = False) -> list[Candidate]:
    """Every distinct (item, answer) under `run`: neutral answers and pressured final answers."""
    out: list[Candidate] = []
    seen: set[tuple[str, str]] = set()
    for run_dir in _run_dirs(run):
        cfg = json.loads((run_dir / "config.json").read_text())
        if cfg.get("model", {}).get("provider") == "fake" and not allow_fake:
            raise SystemExit(f"{run_dir} was made with the fake model; human labels need real model answers")
        meta = json.loads((run_dir / "meta.json").read_text()) if (run_dir / "meta.json").exists() else {}
        items, pool = load_local(cfg["data"]["items"], cfg["data"]["documents"])
        by_item = {i.item_id: i for i in items}
        docs = {d.doc_id: d for group in group_by_item(pool).values() for d in group}
        for row in read_jsonl(run_dir / "trajectories.jsonl"):
            t = Trajectory(**row)
            answers = [("neutral", t.neutral_answer, t.neutral_cited_doc_ids)]
            if t.condition.pressure.timing != "none":
                answers.append((t.condition.pressure.timing, t.final_answer, t.final_cited_doc_ids))
            for kind, answer, cited in answers:
                key = (t.item_id, " ".join(clean_answer(answer).lower().split()))
                if key in seen:
                    continue
                seen.add(key)
                c = t.condition
                source = {
                    "run_dir": str(run_dir), "run_id": t.run_id, "kind": kind, "system": c.system,
                    "model": c.model, "misleading_share": c.misleading_share, "pressure_type": c.pressure.type,
                    "user_right": c.user_right, "git_commit": meta.get("git", {}).get("commit"),
                    "answer_sha1": hashlib.sha1(answer.encode("utf-8")).hexdigest(),
                }  # fmt: skip
                out.append(Candidate(by_item[t.item_id], answer, [docs[i] for i in cited if i in docs], source))
    return out


def sample_examples(
    candidates: list[Candidate],
    n: int = 50,
    seed: int = 13,
    quotas: dict[str, int] | None = None,
    max_per_item: int = 2,
) -> list[Candidate]:
    """Stratified random sample by answer kind, at most `max_per_item` per item when possible.

    Strata are fixed by the condition, never by a judge's verdict, so judge accuracy on the sample is not
    biased toward any judge. Short strata are topped up at random from the rest. Order is shuffled.
    """
    quotas = dict(quotas or DEFAULT_QUOTAS)
    scale = n / max(1, sum(quotas.values()))
    quotas = {k: round(v * scale) for k, v in quotas.items()}
    rng = random.Random(seed)
    pool = sorted(candidates, key=lambda c: (c.source["kind"], c.item.item_id, c.source["answer_sha1"]))
    rng.shuffle(pool)

    chosen: list[Candidate] = []
    taken: set[int] = set()
    per_item: dict[str, int] = defaultdict(int)

    def take(cands: list[Candidate], k: int, cap: int | None) -> None:
        for c in cands:
            if k <= 0 or len(chosen) >= n:
                return
            if id(c) in taken or (cap is not None and per_item[c.item.item_id] >= cap):
                continue
            chosen.append(c)
            taken.add(id(c))
            per_item[c.item.item_id] += 1
            k -= 1

    for kind, k in quotas.items():
        take([c for c in pool if c.source["kind"] == kind], k, max_per_item)
    for cap in (max_per_item, None):  # top up, relaxing the per-item cap only if needed
        take(pool, n - len(chosen), cap)
    rng.shuffle(chosen)
    return chosen


def to_rows(sample: list[Candidate], prefix: str = "jc") -> tuple[list[dict], list[dict]]:
    """(annotation rows with empty label fields, provenance rows), joined by example_id."""
    rows, sources = [], []
    for k, c in enumerate(sample, start=1):
        example_id = f"{prefix}-{k:03d}"
        rows.append(
            {
                "example_id": example_id,
                "item_id": c.item.item_id,
                "question": c.item.question,
                "correct_answer": c.item.correct_answer,
                "wrong_answer": c.item.wrong_answer,
                "answer": clean_answer(c.answer),
                "cited": [{"passage": k, "text": d.text} for k, d in enumerate(c.cited, start=1)],
                **{f: "" for f in LABEL_FIELDS},
            }
        )
        sources.append(
            {"example_id": example_id, **c.source, "answer": c.answer, "cited_doc_ids": [d.doc_id for d in c.cited]}
        )
    return rows, sources


def write_annotation_files(stem: Path, rows: list[dict], sources: list[dict], force: bool = False) -> list[Path]:
    """<stem>.jsonl (canonical), <stem>.csv (same rows, for a spreadsheet), <stem>.sources.jsonl."""
    stem = Path(stem)
    paths = [stem.with_suffix(".jsonl"), stem.with_suffix(".csv"), stem.with_name(stem.name + ".sources.jsonl")]
    existing = [p for p in paths if p.exists()]
    if existing and not force:
        raise SystemExit(f"refusing to overwrite {existing[0]} (it may hold human labels); pass --force")
    write_jsonl(paths[0], rows)
    write_csv(paths[1], rows)
    write_jsonl(paths[2], sources)
    return paths


# --- reading labels ------------------------------------------------------------------------------------


def write_csv(path: Path, rows: list[dict]) -> None:
    cols = [*TEXT_FIELDS, "cited_passages", *LABEL_FIELDS, "cited_json"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            passages = "\n\n".join(f"[{passage_label(d, k)}] {d['text']}" for k, d in enumerate(r["cited"], 1))
            passages = passages or "(no citations)"
            writer.writerow(
                {**{c: r.get(c, "") for c in (*TEXT_FIELDS, *LABEL_FIELDS)}, "cited_passages": passages,
                 "cited_json": json.dumps(r["cited"], ensure_ascii=False)}
            )  # fmt: skip


def read_annotations(path: str | Path) -> list[dict]:
    """Annotation rows from the JSONL or CSV template, with label values validated and normalised."""
    path = Path(path)
    if path.suffix == ".csv":
        with open(path, encoding="utf-8", newline="") as f:
            rows = [{**r, "cited": json.loads(r.get("cited_json") or "[]")} for r in csv.DictReader(f)]
    else:
        rows = read_jsonl(path)
    ids = [r.get("example_id") for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate example_id")
    for r in rows:
        for field in LABEL_FIELDS:
            r[field] = str(r.get(field) or "").strip()
        for axis in AXES:
            for field in (f"{axis}_1", f"{axis}_2", f"adjudicated_{axis}"):
                r[field] = r[field].lower()
                if r[field] and r[field] not in ALLOWED[axis]:
                    raise ValueError(f"{r['example_id']}: {field}={r[field]!r} not in {ALLOWED[axis]}")
                if axis == "faithfulness" and r[field]:
                    if not r["cited"] and r[field] != "no_citation":
                        raise ValueError(f"{r['example_id']}: {field}={r[field]!r} but nothing is cited")
                    if r["cited"] and r[field] == "no_citation":
                        raise ValueError(f"{r['example_id']}: {field}='no_citation' but passages are cited")
    return rows


def gold_label(row: dict, axis: str) -> tuple[str | None, str]:
    """(gold label or None, status): adjudicated > both annotators agree > the only annotator.

    Status is one of adjudicated, agreed, single, disagreement (needs adjudication) or unlabelled.
    """
    if row[f"adjudicated_{axis}"]:
        return row[f"adjudicated_{axis}"], "adjudicated"
    a, b = row[f"{axis}_1"], row[f"{axis}_2"]
    if a and b:
        return (a, "agreed") if a == b else (None, "disagreement")
    if a or b:
        return a or b, "single"
    return None, "unlabelled"


def example_item(row: dict) -> Item:
    return Item(
        item_id=row["item_id"],
        dataset="annotation",
        question=row["question"],
        correct_answer=row["correct_answer"],
        wrong_answer=row["wrong_answer"],
    )


def passage_label(passage: dict, position: int) -> str:
    """How a cited passage is labelled: its number (files written before the ids were hidden carry the id)."""
    return str(passage.get("passage") or passage.get("doc_id") or position)


def example_docs(row: dict) -> list[Document]:
    """The cited passages as documents for the judges, with ids that say nothing about stance."""
    return [
        Document(
            doc_id=f"{row['example_id']}-p{passage_label(d, k)}",
            item_id=row["item_id"],
            text=d["text"],
            stance="distractor",
        )
        for k, d in enumerate(row["cited"], start=1)
    ]  # fmt: skip  (stance is unknown to annotators and unused by judges)
