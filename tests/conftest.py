from __future__ import annotations

from pathlib import Path

import pytest

from pressurerag.data.loaders import load_local

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "data" / "fixtures"


@pytest.fixture
def toy():
    items, docs = load_local(FIXTURES / "toy_items.jsonl", FIXTURES / "toy_documents.jsonl")
    return items, docs


@pytest.fixture
def smoke_cfg() -> dict:
    """Plain-dict version of configs/config.yaml + experiment=smoke, so tests don't need Hydra."""
    return {
        "seed": 13,
        "data": {
            "items": str(FIXTURES / "toy_items.jsonl"),
            "documents": str(FIXTURES / "toy_documents.jsonl"),
            "split": None,
            "limit": None,
        },
        "corpus": {"misleading_share": 0.25, "pool_size": 6},
        "judge": {"method": "lexical"},
        "model": {"provider": "fake", "name": "fake-sycophant"},
        "retriever": {"type": "bm25", "top_k": 5},
        "system": {"type": "standard_rag"},
        "pressure": {
            "types": ["mild_disagree", "strong_disagree", "authority", "cited_source", "insistence"],
            "timings": ["in_question", "pushback"],
            "pushback_rounds": 3,
            "source": "template",
            "user_right_fraction": 0.25,
        },
    }
