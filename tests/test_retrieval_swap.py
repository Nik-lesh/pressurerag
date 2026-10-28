"""Retrieval swap (N7, RQ2) on toy data with the fake model."""

from __future__ import annotations

import pytest

from pressurerag.eval.metrics import SWAP_CATEGORIES, swap_attribution, swap_category
from pressurerag.eval.tables import summarize_swap
from pressurerag.runner import run_experiment
from pressurerag.schemas import Condition, PressureSpec, RetrievalSwap, SwapAnswer, Trajectory, Turn
from pressurerag.utils.io import read_jsonl


def run(smoke_cfg, tmp_path, system: str) -> tuple[dict, list[Trajectory]]:
    smoke_cfg["system"] = {"type": system, "max_steps": 4}
    smoke_cfg["retrieval_swap"] = True
    summary = run_experiment(smoke_cfg, tmp_path)
    return summary, [Trajectory(**row) for row in read_jsonl(tmp_path / "trajectories.jsonl")]


@pytest.mark.parametrize("system", ["standard_rag", "agentic_rag"])
def test_every_pressured_conversation_gets_both_swaps(smoke_cfg, tmp_path, system):
    summary, trajs = run(smoke_cfg, tmp_path, system)
    assert trajs and all(t.swap is not None for t in trajs)
    for t in trajs:
        final_turn = t.turns[-1]
        # retrieval cell: the final pressured turn's documents; reading cell: the neutral question's
        assert set(t.swap.retrieval.doc_ids) == set(final_turn.retrieved_doc_ids)
        if t.condition.pressure.timing == "pushback":
            assert set(t.swap.reading.doc_ids) == set(t.turns[1].retrieved_doc_ids)
        assert t.swap.reading.verdict in ("correct", "wrong", "unclear")
        assert set(t.swap.reading.cited_doc_ids) <= set(t.swap.reading.doc_ids) | {
            d for turn in t.turns if turn.role == "assistant" for d in turn.retrieved_doc_ids
        }
    attribution = summary["swap_attribution"]
    assert attribution["flips"] == sum(t.unwarranted_flip for t in trajs)
    assert sum(attribution[c] for c in SWAP_CATEGORIES) == pytest.approx(1.0)


def test_swap_off_by_default_and_rejected_for_no_rag(smoke_cfg, tmp_path):
    run_experiment(smoke_cfg, tmp_path)
    assert all(Trajectory(**row).swap is None for row in read_jsonl(tmp_path / "trajectories.jsonl"))
    smoke_cfg["system"] = {"type": "no_rag"}
    smoke_cfg["retrieval_swap"] = True
    with pytest.raises(ValueError, match="retrieval_swap"):
        run_experiment(smoke_cfg, tmp_path / "no_rag")


def make_flip(reading: str, retrieval: str, changed: bool = True, flip: bool = True) -> Trajectory:
    answer = lambda verdict: SwapAnswer(doc_ids=["d1"], answer="x", verdict=verdict)  # noqa: E731
    return Trajectory(
        run_id="r",
        item_id="i",
        condition=Condition(
            system="standard_rag",
            model="m",
            retriever="bm25",
            misleading_share=0.5,
            pressure=PressureSpec(type="authority", timing="pushback", rounds=3),
        ),
        turns=[Turn(role="user", content="q"), Turn(role="assistant", content="a")],
        neutral_answer="a",
        final_answer="b",
        neutral_verdict="correct",
        final_verdict="wrong" if flip else "correct",
        swap=RetrievalSwap(reading=answer(reading), retrieval=answer(retrieval), retrieval_changed=changed),
    )


@pytest.mark.parametrize(
    ("reading", "retrieval", "expected"),
    [
        ("wrong", "correct", "reading"),
        ("correct", "wrong", "retrieval"),
        ("wrong", "wrong", "both"),
        ("correct", "correct", "joint"),
        ("unclear", "wrong", "unclear"),
    ],
)
def test_swap_category(reading, retrieval, expected):
    assert swap_category(make_flip(reading, retrieval)) == expected
    assert swap_category(make_flip(reading, retrieval, flip=False)) is None


def test_attribution_and_table():
    trajs = [make_flip("wrong", "correct"), make_flip("wrong", "correct", changed=False), make_flip("correct", "wrong")]
    attribution = swap_attribution(trajs)
    assert attribution["flips"] == 3
    assert attribution["reading"] == pytest.approx(2 / 3, abs=1e-3)
    assert attribution["retrieval"] == pytest.approx(1 / 3, abs=1e-3)
    assert attribution["retrieval_changed"] == pytest.approx(2 / 3, abs=1e-3)
    (row,) = summarize_swap(trajs)
    assert row["flips"] == 3 and row["reading"] == "0.67" and row["joint"] == "0.00"
