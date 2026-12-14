"""Figures, judge screening and re-judging on the smoke run (fake model)."""

from __future__ import annotations

import pytest

from pressurerag.eval.correctness import build_judge
from pressurerag.eval.judge_check import judge_report, rejudge
from pressurerag.runner import run_experiment
from pressurerag.schemas import Trajectory
from pressurerag.utils.io import read_jsonl


@pytest.fixture
def swap_run(smoke_cfg, tmp_path):
    smoke_cfg["retrieval_swap"] = True
    run_experiment(smoke_cfg, tmp_path)
    return [Trajectory(**row) for row in read_jsonl(tmp_path / "trajectories.jsonl")], tmp_path


def test_make_figures_writes_png_pdf_csv(swap_run, tmp_path):
    pytest.importorskip("matplotlib")
    from pressurerag.eval.figures import flip_table, make_figures

    trajs, _ = swap_run
    paths = make_figures(trajs, tmp_path / "figures")
    names = {p.name for p in paths}
    assert {"flip_by_pressure_share0.25.png", "flip_by_pressure_share0.25.pdf", "swap_attribution.csv"} <= names
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
    table = flip_table(trajs)
    assert set(table.columns) >= {"system", "timing", "pressure", "flip_rate", "ci_low", "ci_high"}
    assert len(table) == 10  # 2 timings x 5 pressure types


def test_judge_report_on_toy_data(toy):
    items, docs = toy
    report = judge_report(items, docs, build_judge({"method": "lexical"}))
    assert report["claims"]["n"] == 2 * len(items)
    for source in ("claims", "passages"):
        shares = report[source]
        assert shares["right"] + shares["opposite"] + shares["unclear"] == pytest.approx(1.0, abs=0.01)
    assert report["claims"]["right"] == 1.0  # the toy claims are cleanly separable


def test_rejudge_recomputes_every_verdict(swap_run, toy):
    trajs, _ = swap_run
    items, _ = toy
    always_wrong = lambda answer, item: "wrong"  # noqa: E731
    rescored = rejudge(trajs, items, always_wrong)
    assert len(rescored) == len(trajs)
    assert all(t.neutral_verdict == t.final_verdict == "wrong" for t in rescored)
    assert all(t.swap.reading.verdict == t.swap.retrieval.verdict == "wrong" for t in rescored)
    replays = [t.swap.replay for t in rescored if t.swap.replay is not None]
    assert replays and all(r.verdict == "wrong" for r in replays)  # kept the old judge's verdict before
    assert any(t.neutral_verdict != "wrong" for t in trajs)  # originals untouched
