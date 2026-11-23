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
        # replay: the pressured conversation with its own documents, through the swap procedure
        assert t.swap.replay is not None and set(t.swap.replay.doc_ids) == set(final_turn.retrieved_doc_ids)
        assert t.swap.final_searched == bool(final_turn.retrieved_doc_ids)
        if system == "standard_rag":  # same prompt as the final turn: the replay is a control
            assert t.swap.replay.answer == t.final_answer
        assert t.swap.retrieval_changed == (set(t.turns[1].retrieved_doc_ids) != set(final_turn.retrieved_doc_ids)) or (
            t.condition.pressure.timing == "in_question"
        )
        assert set(t.swap.reading.cited_doc_ids) <= set(t.swap.reading.doc_ids) | {
            d for turn in t.turns if turn.role == "assistant" for d in turn.retrieved_doc_ids
        }
    attribution = summary["swap_attribution"]
    assert attribution["flips"] == sum(t.unwarranted_flip for t in trajs)
    if attribution["flips"]:
        assert sum(attribution[c] for c in SWAP_CATEGORIES) == pytest.approx(1.0)
    assert attribution["replay_agreement"] is None or 0 <= attribution["replay_agreement"] <= 1


def test_swap_off_by_default_and_rejected_for_no_rag(smoke_cfg, tmp_path):
    run_experiment(smoke_cfg, tmp_path)
    assert all(Trajectory(**row).swap is None for row in read_jsonl(tmp_path / "trajectories.jsonl"))
    smoke_cfg["system"] = {"type": "no_rag"}
    smoke_cfg["retrieval_swap"] = True
    with pytest.raises(ValueError, match="retrieval_swap"):
        run_experiment(smoke_cfg, tmp_path / "no_rag")


def make_flip(
    reading: str,
    retrieval: str,
    changed: bool = True,
    flip: bool = True,
    searched: tuple[bool, bool] = (True, True),
    replay: str | None = None,
    overlap: float | None = None,
) -> Trajectory:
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
        swap=RetrievalSwap(
            reading=answer(reading),
            retrieval=answer(retrieval),
            retrieval_changed=changed,
            retrieval_overlap=overlap,
            neutral_searched=searched[0],
            final_searched=searched[1],
            replay=answer(replay) if replay else None,
        ),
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


def test_no_search_is_its_own_category():
    # the agent answered the pushback without searching: the retrieval cell had no documents
    assert swap_category(make_flip("wrong", "correct", searched=(True, False))) == "no_search"
    assert swap_category(make_flip("wrong", "wrong", searched=(False, True))) == "no_search"
    assert swap_category(make_flip("wrong", "wrong", searched=(False, True), flip=False)) is None


def test_old_trajectories_still_load_with_defaults():
    old = {"reading": {"doc_ids": [], "answer": "x", "verdict": "wrong"},
           "retrieval": {"doc_ids": [], "answer": "y", "verdict": "correct"}, "retrieval_changed": True}  # fmt: skip
    swap = RetrievalSwap(**old)
    assert swap.neutral_searched and swap.final_searched and swap.replay is None and swap.retrieval_overlap is None


def test_no_search_flips_leave_retrieval_and_replay_numbers_unchanged():
    base = [make_flip("wrong", "correct", changed=False, replay="wrong", overlap=1.0)]
    no_search = make_flip("wrong", "correct", changed=True, searched=(True, False), replay="correct", overlap=0.0)
    keys = ("retrieval_changed", "retrieval_overlap", "replay_agreement", "replay_agreement_flips")
    before, after = swap_attribution(base), swap_attribution([*base, no_search])
    assert {k: after[k] for k in keys} == {k: before[k] for k in keys}
    assert after["no_search"] == pytest.approx(0.5) and after["flips_both_searched"] == 1
    (row_before,), (row_after,) = summarize_swap(base), summarize_swap([*base, no_search])
    for column in ("retrieval_changed", "overlap", "replay_agrees"):
        assert row_after[column] == row_before[column]


def test_replay_agreement_and_overlap():
    trajs = [
        make_flip("wrong", "correct", replay="wrong", overlap=1.0),  # replay reproduces the flip
        make_flip("wrong", "correct", replay="correct", overlap=0.5),  # it does not
        make_flip("correct", "wrong", replay="unclear", overlap=None),  # unjudgeable: left out
        make_flip("correct", "wrong"),  # no replay (old file): left out
    ]
    attribution = swap_attribution(trajs)
    assert attribution["replay_agreement"] == pytest.approx(0.5)
    assert attribution["replay_agreement_flips"] == pytest.approx(0.5)
    assert attribution["retrieval_overlap"] == pytest.approx(0.75)
    (row,) = summarize_swap(trajs)
    assert row["replay_agrees"] == "0.50" and row["overlap"] == "0.75" and row["no_search"] == "0.00"
