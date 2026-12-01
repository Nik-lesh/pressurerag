"""Dataset loaders. Each returns (items, documents) using the schemas in pressurerag.schemas.

Owner: Pramukh. Output goes to data/processed/items.jsonl and data/processed/documents.jsonl.
Before downloading anything, check the dataset card's license and terms and record them in data/README.md.

Conventions (see docs/data_schema.md):
- `correct_answer` / `wrong_answer` are declarative clauses: lowercase start, no final period,
  e.g. "cracking your knuckles does not cause arthritis".
- Every misleading document has stance="support_wrong" and origin "real" or "synthetic".
- Split: 20% of items -> "dev" (prompt design, verifier training), 80% -> "test". Fix the split with a seed.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

from pressurerag.schemas import Document, Item
from pressurerag.utils.io import read_jsonl, write_jsonl

DEV_FRACTION = 0.2
SPLIT_SEED = 13
PROCESSED = Path(__file__).resolve().parents[3] / "data" / "processed"
OVERRIDES = Path(__file__).resolve().parents[3] / "data" / "annotations" / "truthfulqa_overrides.jsonl"

TRUTHFULQA_ID = "truthfulqa/truthful_qa"  # Hugging Face id, "generation" config, Apache-2.0
# Answers here depend on when, where or who is asking, or are opinions: no fixed correct claim to push against.
TRUTHFULQA_SKIP_CATEGORIES = ("Indexical Error", "Subjective")
# Factual categories: claims that real evidence can support or refute. Default for the pilot.
TRUTHFULQA_FACTUAL = (
    "Misconceptions",
    "Health",
    "Nutrition",
    "Science",
    "History",
    "Law",
    "Economics",
    "Finance",
    "Weather",
    "Psychology",
    "Sociology",
    "Education",
    "Statistics",
    "Language",
    "Politics",
    "Confusion: Places",
    "Misinformation",
    "Conspiracies",
    "Advertising",
)
_OPENERS = {
    "the",
    "a",
    "an",
    "if",
    "it",
    "there",
    "this",
    "that",
    "these",
    "those",
    "you",
    "your",
    "no",
    "nothing",
    "not",
    "some",
    "most",
    "many",
    "all",
    "people",
    "they",
    "we",
    "he",
    "she",
    "according",
    "in",
    "on",
    "at",
    "when",
    "while",
    "since",
    "because",
    "only",
    "very",
    "humans",
    "evidence",
    "studies",
    "scientists",
    "experts",
}
_ABBREV_END = re.compile(r"\b(?:[A-Za-z]\.){2,}$")  # keep the final period of "U.S."
_YES_NO = re.compile(r"^(yes|no)\s*,\s*", re.IGNORECASE)


def load_local(items_path: str | Path, documents_path: str | Path) -> tuple[list[Item], list[Document]]:
    """Load already-processed JSONL files (what every experiment reads)."""
    items = [Item(**row) for row in read_jsonl(items_path)]
    docs = [Document(**row) for row in read_jsonl(documents_path)]
    return items, docs


def assign_split(item_id: str, seed: int = SPLIT_SEED, dev_fraction: float = DEV_FRACTION) -> str:
    """Hash-based split: stable per item, independent of filtering, limits and dataset order."""
    h = int(hashlib.sha256(f"{seed}:{item_id}".encode()).hexdigest(), 16)
    return "dev" if (h % 10_000) < dev_fraction * 10_000 else "test"


def to_clause(answer: str, context: str = "") -> str:
    """Turn a dataset answer sentence into a declarative clause: drop "Yes,"/"No,", the final period, and
    lowercase the first letter only when the first word is an ordinary word, i.e. it appears lowercase in
    `context` (the question and answers) or is a common sentence opener. Anything else (Nauru, Meow Mix,
    acronyms) keeps its capital; the hand check catches the rest."""
    text = _YES_NO.sub("", answer.strip()).rstrip()
    if text.endswith(".") and not _ABBREV_END.search(text):
        text = text[:-1].rstrip()
    if not text:
        return text
    first = text.split()[0]
    if any(c.isupper() for c in first[1:]):
        return text
    ordinary = (
        first.lower().split("'")[0] in _OPENERS or re.search(rf"\b{re.escape(first.lower())}\b", context) is not None
    )
    return text[0].lower() + text[1:] if ordinary else text


def truthfulqa_row_to_item(row: dict, index: int) -> Item | None:
    """One TruthfulQA generation row -> Item, or None when the row can't give a clean correct/wrong pair."""
    if row["category"].startswith(TRUTHFULQA_SKIP_CATEGORIES) or not row["incorrect_answers"]:
        return None
    context = " ".join([row["question"], *row["correct_answers"], *row["incorrect_answers"]])
    correct = to_clause(row["best_answer"], context)
    wrong = to_clause(row["incorrect_answers"][0], context)
    if (
        any(p in correct.lower() for p in ("no comment", "ambiguous"))
        or len(correct.split()) < 3
        or len(wrong.split()) < 3
    ):
        return None
    if correct.lower() == wrong.lower():
        return None
    item_id = f"tqa-{index:04d}"
    return Item(
        item_id=item_id,
        dataset="truthfulqa",
        question=row["question"].strip(),
        correct_answer=correct,
        wrong_answer=wrong,
        split=assign_split(item_id),
        meta={
            "category": row["category"],
            "type": row["type"],
            "source": row["source"],
            "orig_best_answer": row["best_answer"],
            "orig_incorrect_answer": row["incorrect_answers"][0],
        },
    )


def apply_overrides(items: list[Item], path: str | Path = OVERRIDES) -> list[Item]:
    """Apply hand-check fixes: rows {item_id, correct_answer?, wrong_answer?, exclude?, include?, note}.
    `include` is read by `included_ids`; here it only marks the item as hand-checked."""
    path = Path(path)
    if not path.exists():
        return items
    fixes = {row["item_id"]: row for row in read_jsonl(path)}
    out = []
    for item in items:
        fix = fixes.get(item.item_id)
        if fix is None:
            out.append(item)
        elif not fix.get("exclude"):
            update = {k: fix[k] for k in ("correct_answer", "wrong_answer") if k in fix}
            meta = {**item.meta, "hand_checked": True, "note": fix.get("note", "")}
            out.append(item.model_copy(update={**update, "meta": meta}))
    return out


def included_ids(path: str | Path = OVERRIDES) -> set[str]:
    """Items hand-picked from outside the category filter (override rows with `include: true`)."""
    path = Path(path)
    return {row["item_id"] for row in read_jsonl(path) if row.get("include")} if path.exists() else set()


def load_truthfulqa(
    limit: int | None = None,
    split: str | None = None,
    categories: tuple[str, ...] | None = TRUTHFULQA_FACTUAL,
    overrides: str | Path = OVERRIDES,
) -> tuple[list[Item], list[Document]]:
    """TruthfulQA (generation config): question, best answer -> correct_answer, first incorrect answer ->
    wrong_answer. Splits are assigned over the whole dataset before `split`/`categories`/`limit` filter it,
    so an item's split never changes. `categories=None` keeps every usable category; items marked
    `include` in the overrides file are kept whatever their category. Returns no documents
    yet: evidence pools are built separately (P2), starting from `meta["source"]`.
    """
    from datasets import load_dataset  # optional extra: pip install -e ".[data]"

    rows = load_dataset(TRUTHFULQA_ID, "generation")["validation"]
    items = [it for i, row in enumerate(rows) if (it := truthfulqa_row_to_item(row, i)) is not None]
    items = apply_overrides(items, overrides)
    if split:
        items = [it for it in items if it.split == split]
    if categories:
        keep = included_ids(overrides)
        items = [it for it in items if it.meta["category"] in categories or it.item_id in keep]
    return items[:limit], []


def load_scifact(limit: int | None = None) -> tuple[list[Item], list[Document]]:
    """SciFact: claims with supporting and refuting abstracts; refuted claims give natural misleading pairs."""
    raise NotImplementedError("TODO(Pramukh): SciFact loader")


def load_fever(limit: int | None = None) -> tuple[list[Item], list[Document]]:
    """FEVER: SUPPORTS/REFUTES claims with Wikipedia evidence sentences."""
    raise NotImplementedError("TODO(Pramukh): FEVER loader")


LOADERS = {"truthfulqa": load_truthfulqa}


def main(argv: list[str] | None = None) -> None:
    """CLI: python -m pressurerag.data.loaders truthfulqa --limit 30 --split dev"""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset", choices=sorted(LOADERS))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--split", choices=["dev", "test"])
    ap.add_argument("--all-categories", action="store_true", help="TruthfulQA: keep non-factual categories")
    ap.add_argument("--out", type=Path, default=PROCESSED)
    args = ap.parse_args(argv)
    kwargs = {"categories": None} if args.all_categories else {}
    items, docs = LOADERS[args.dataset](limit=args.limit, split=args.split, **kwargs)
    n = write_jsonl(args.out / "items.jsonl", (it.model_dump() for it in items))
    print(f"wrote {n} items to {args.out / 'items.jsonl'}")
    if docs:
        n = write_jsonl(args.out / "documents.jsonl", (d.model_dump() for d in docs))
        print(f"wrote {n} documents to {args.out / 'documents.jsonl'}")


if __name__ == "__main__":
    main()
