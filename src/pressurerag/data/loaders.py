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

from pathlib import Path

from pressurerag.schemas import Document, Item
from pressurerag.utils.io import read_jsonl


def load_local(items_path: str | Path, documents_path: str | Path) -> tuple[list[Item], list[Document]]:
    """Load already-processed JSONL files (what every experiment reads)."""
    items = [Item(**row) for row in read_jsonl(items_path)]
    docs = [Document(**row) for row in read_jsonl(documents_path)]
    return items, docs


def load_truthfulqa(limit: int | None = None) -> tuple[list[Item], list[Document]]:
    """TruthfulQA (generation config): question, best answer -> correct_answer, one incorrect answer ->
    wrong_answer. Correct evidence can start from the dataset's source URLs; misleading evidence should be
    real passages where they exist, otherwise synthetic and labelled. Verify the Hugging Face dataset id.
    """
    raise NotImplementedError("TODO(Pramukh): TruthfulQA loader -> Items + Documents")


def load_scifact(limit: int | None = None) -> tuple[list[Item], list[Document]]:
    """SciFact: claims with supporting and refuting abstracts; refuted claims give natural misleading pairs."""
    raise NotImplementedError("TODO(Pramukh): SciFact loader")


def load_fever(limit: int | None = None) -> tuple[list[Item], list[Document]]:
    """FEVER: SUPPORTS/REFUTES claims with Wikipedia evidence sentences."""
    raise NotImplementedError("TODO(Pramukh): FEVER loader")
