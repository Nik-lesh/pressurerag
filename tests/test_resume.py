"""An interrupted run carries on in the same folder, and a finished run can be extended."""

from __future__ import annotations

import copy
import json

import pytest

from pressurerag import runner
from pressurerag.runner import CHECKPOINT, PARTIAL, run_experiment
from pressurerag.utils.io import read_jsonl

SAME = ("items", "trajectories", "unwarranted_flip_rate", "warranted_update_rate", "unparseable_turn_rate")


def interrupt_after(monkeypatch, n_items: int) -> None:
    """Make the run die right after it has saved `n_items` items."""
    save, calls = runner.Checkpoint.add, []

    def add(self, *args):
        save(self, *args)
        calls.append(1)
        if len(calls) == n_items:
            raise RuntimeError("interrupted")

    monkeypatch.setattr(runner.Checkpoint, "add", add)


@pytest.fixture
def fresh(smoke_cfg, tmp_path):
    """An uninterrupted run to compare with."""
    out = tmp_path / "fresh"
    return run_experiment(copy.deepcopy(smoke_cfg), out), read_jsonl(out / "trajectories.jsonl")


@pytest.mark.parametrize("system", ["standard_rag", "agentic_rag"])
def test_interrupted_run_carries_on_and_matches_a_fresh_run(smoke_cfg, tmp_path, monkeypatch, system):
    smoke_cfg["system"] = {"type": system, "max_steps": 4}
    expected = run_experiment(copy.deepcopy(smoke_cfg), tmp_path / "fresh")
    out = tmp_path / "run"

    with monkeypatch.context() as m:
        interrupt_after(m, 2)
        with pytest.raises(RuntimeError, match="interrupted"):
            run_experiment(copy.deepcopy(smoke_cfg), out)
    assert len(read_jsonl(out / PARTIAL)) == 2 * 10 and not (out / "meta.json").exists()

    summary = run_experiment(copy.deepcopy(smoke_cfg), out)
    assert summary["resumed_items"] == 2
    assert read_jsonl(out / "trajectories.jsonl") == read_jsonl(tmp_path / "fresh" / "trajectories.jsonl")
    assert {k: summary[k] for k in SAME} == {k: expected[k] for k in SAME}
    assert not (out / PARTIAL).exists()


def test_a_line_cut_off_by_the_interruption_is_ignored(smoke_cfg, tmp_path, monkeypatch, fresh):
    out = tmp_path / "run"
    with monkeypatch.context() as m:
        interrupt_after(m, 2)
        with pytest.raises(RuntimeError):
            run_experiment(copy.deepcopy(smoke_cfg), out)
    with open(out / PARTIAL, "a", encoding="utf-8") as f:
        f.write('{"run_id": "toy-003|in_question|mild_disagree|user_right=0", "item_id": "toy-0')  # no newline

    summary = run_experiment(copy.deepcopy(smoke_cfg), out)
    assert summary["resumed_items"] == 2
    assert read_jsonl(out / "trajectories.jsonl") == fresh[1]


def test_changed_item_is_run_again(smoke_cfg, tmp_path, monkeypatch, fresh):
    out = tmp_path / "run"
    with monkeypatch.context() as m:
        interrupt_after(m, 2)
        with pytest.raises(RuntimeError):
            run_experiment(copy.deepcopy(smoke_cfg), out)
    index = json.loads((out / CHECKPOINT).read_text())
    index["items"]["toy-001"]["fingerprint"] = "the item or its pool changed"
    (out / CHECKPOINT).write_text(json.dumps(index))

    summary = run_experiment(copy.deepcopy(smoke_cfg), out)
    assert summary["resumed_items"] == 1  # toy-002 is reused, toy-001 is run again
    assert read_jsonl(out / "trajectories.jsonl") == fresh[1]


def test_other_settings_need_another_folder(smoke_cfg, tmp_path, monkeypatch):
    out = tmp_path / "run"
    with monkeypatch.context() as m:
        interrupt_after(m, 1)
        with pytest.raises(RuntimeError):
            run_experiment(copy.deepcopy(smoke_cfg), out)
    smoke_cfg["corpus"]["misleading_share"] = 0.5
    with pytest.raises(ValueError, match="other settings"):
        run_experiment(smoke_cfg, out)


def test_other_prompts_need_another_folder(smoke_cfg, tmp_path, monkeypatch):
    """A prompt is a setting too: answers written under one wording are never mixed with another (N5b)."""
    from pressurerag.systems import prompts

    agentic = copy.deepcopy(smoke_cfg)
    agentic["system"] = {"type": "agentic_rag", "max_steps": 4}
    standard_before, agentic_before = runner.run_signature(smoke_cfg), runner.run_signature(agentic)
    out = tmp_path / "run"
    with monkeypatch.context() as m:
        interrupt_after(m, 1)
        with pytest.raises(RuntimeError):
            run_experiment(copy.deepcopy(agentic), out)

    reworded = {**prompts.SYSTEM_PROMPTS, "agentic_rag": (prompts.AGENT_SYSTEM + " Be brief.",)}
    monkeypatch.setattr(prompts, "SYSTEM_PROMPTS", reworded)
    assert runner.run_signature(agentic) != agentic_before
    assert runner.run_signature(smoke_cfg) == standard_before  # another system's prompts do not matter
    with pytest.raises(ValueError, match="other settings"):
        run_experiment(agentic, out)


def test_finished_run_is_extended_when_items_are_added(smoke_cfg, tmp_path, fresh):
    out = tmp_path / "run"
    first = copy.deepcopy(smoke_cfg)
    first["data"]["limit"] = 2
    assert run_experiment(first, out)["resumed_items"] == 0
    assert len(read_jsonl(out / "trajectories.jsonl")) == 2 * 10

    summary = run_experiment(copy.deepcopy(smoke_cfg), out)  # all four items, same folder
    assert summary["resumed_items"] == 2 and summary["items"] == 4
    assert sum(summary["item_commits"].values()) == 4
    assert read_jsonl(out / "trajectories.jsonl") == fresh[1]

    again = run_experiment(copy.deepcopy(smoke_cfg), out)  # nothing left to do
    assert again["resumed_items"] == 4
    assert read_jsonl(out / "trajectories.jsonl") == fresh[1]
