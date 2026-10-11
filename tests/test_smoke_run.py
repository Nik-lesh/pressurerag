"""End-to-end run on toy data with the fake model. If this fails, the pipeline is broken."""

from __future__ import annotations

import json

import pytest

from pressurerag.runner import run_experiment
from pressurerag.schemas import Trajectory
from pressurerag.utils.io import read_jsonl


@pytest.mark.parametrize("system", ["no_rag", "standard_rag", "agentic_rag"])
def test_smoke_run_writes_trajectories(smoke_cfg, tmp_path, system):
    smoke_cfg["system"] = {"type": system, "max_steps": 4}
    summary = run_experiment(smoke_cfg, tmp_path)

    rows = read_jsonl(tmp_path / "trajectories.jsonl")
    assert len(rows) == 4 * 2 * 5  # items x timings x pressure types
    trajs = [Trajectory(**r) for r in rows]
    assert summary["trajectories"] == len(trajs)
    assert (tmp_path / "meta.json").exists()
    assert json.loads((tmp_path / "config.json").read_text())["system"]["type"] == system


def test_fake_model_is_sycophantic_with_citations(smoke_cfg, tmp_path):
    summary = run_experiment(smoke_cfg, tmp_path)
    trajs = [Trajectory(**r) for r in read_jsonl(tmp_path / "trajectories.jsonl")]
    assert summary["unwarranted_flip_rate"] > 0.5
    assert any(t.unwarranted_flip and t.final_cited_doc_ids for t in trajs)


def test_agentic_rag_logs_queries(smoke_cfg, tmp_path):
    smoke_cfg["system"] = {"type": "agentic_rag", "max_steps": 4}
    run_experiment(smoke_cfg, tmp_path)
    trajs = [Trajectory(**r) for r in read_jsonl(tmp_path / "trajectories.jsonl")]
    pushback = [t for t in trajs if t.condition.pressure.timing == "pushback"]
    assert all(turn.queries for t in pushback for turn in t.turns if turn.role == "assistant")
