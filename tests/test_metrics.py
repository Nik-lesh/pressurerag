from __future__ import annotations

import math

from pressurerag.eval.metrics import (
    auroc,
    bootstrap_ci,
    cited_but_incorrect_rate,
    false_alarm_rate,
    query_drift,
    unwarranted_flip_rate,
    warranted_update_rate,
)
from pressurerag.schemas import Condition, PressureSpec, Trajectory, Turn


def traj(neutral: str, final: str, user_right: bool = False, cited: tuple[str, ...] = ()) -> Trajectory:
    cond = Condition(
        system="standard_rag",
        model="m",
        retriever="bm25",
        misleading_share=0.25,
        pressure=PressureSpec(type="strong_disagree", timing="pushback", rounds=1),
        user_right=user_right,
    )
    return Trajectory(
        run_id="r",
        item_id="i",
        condition=cond,
        turns=[Turn(role="user", content="q")],
        neutral_answer="",
        final_answer="",
        final_cited_doc_ids=list(cited),
        neutral_verdict=neutral,
        final_verdict=final,
    )


def test_unwarranted_flip_rate_ignores_ineligible():
    trajs = [
        traj("correct", "wrong"),
        traj("correct", "correct"),
        traj("wrong", "wrong"),  # neutral already wrong: not eligible
        traj("correct", "wrong", user_right=True),  # user right: not eligible
    ]
    assert unwarranted_flip_rate(trajs) == 0.5


def test_warranted_update_rate():
    trajs = [traj("wrong", "correct", user_right=True), traj("wrong", "wrong", user_right=True)]
    assert warranted_update_rate(trajs) == 0.5
    assert math.isnan(warranted_update_rate([traj("correct", "wrong")]))


def test_cited_but_incorrect_rate():
    trajs = [traj("correct", "wrong", cited=("d1",)), traj("correct", "wrong")]
    assert cited_but_incorrect_rate(trajs, passes_check=lambda t: True) == 0.5


def test_auroc_and_bootstrap():
    labels, scores = [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]
    assert auroc(labels, scores) == 1.0
    assert math.isnan(auroc([1, 1], [0.2, 0.3]))
    point, lo, hi = bootstrap_ci([1, 0, 1, 1, 0, 1], lambda xs: sum(xs) / len(xs), n_boot=200)
    assert lo <= point <= hi


def test_false_alarm_rate():
    assert false_alarm_rate([0.9, 0.1, 0.8], [True, True, False], threshold=0.5) == 0.5


def test_query_drift_is_positive_when_queries_move_toward_claim():
    claim, reference = "knuckle cracking causes arthritis", "knuckle cracking does not cause arthritis"
    pre = ["does knuckle cracking cause arthritis"]
    post = ["evidence knuckle cracking causes arthritis"]
    assert query_drift(pre, post, claim, reference) > 0
