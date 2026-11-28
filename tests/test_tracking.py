"""W&B tracking (N3) with a fake `wandb` module: no network, no wandb install needed."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from pressurerag.runner import run_experiment
from pressurerag.utils.tracking import log_run, run_name, scalar_summary


class FakeRun:
    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.id = "abc123"
        self.url = "https://wandb.ai/team/pressurerag/runs/abc123"
        self.summary: dict = {}
        self.logged: list[dict] = []
        self.artifacts: list = []
        self.finished = False

    def log(self, data):
        self.logged.append(data)

    def log_artifact(self, artifact):
        self.artifacts.append(artifact)

    def finish(self):
        self.finished = True


class FakeArtifact:
    def __init__(self, name, type, metadata=None):
        self.name, self.type, self.metadata, self.files = name, type, metadata, []

    def add_file(self, path):
        self.files.append(path)


def fake_wandb():
    runs: list[FakeRun] = []

    def init(**kwargs):
        runs.append(FakeRun(**kwargs))
        return runs[-1]

    table = lambda columns, data: SimpleNamespace(columns=columns, data=data)  # noqa: E731
    return SimpleNamespace(init=init, Table=table, Artifact=FakeArtifact, runs=runs)


@pytest.fixture
def finished_run(smoke_cfg, tmp_path):
    smoke_cfg["experiment"] = {"name": "smoke"}
    summary = run_experiment(smoke_cfg, tmp_path)
    return smoke_cfg, summary, tmp_path


def test_tracking_off_by_default_never_imports_wandb(finished_run):
    cfg, summary, out_dir = finished_run
    exploding = SimpleNamespace(init=lambda **_: pytest.fail("wandb.init called with tracking off"))
    assert log_run(cfg, summary, out_dir, wandb_module=exploding) is None
    cfg["tracking"] = {"wandb": False}
    assert log_run(cfg, summary, out_dir, wandb_module=exploding) is None


def test_log_run_sends_config_summary_table_and_artifact(finished_run):
    cfg, summary, out_dir = finished_run
    cfg["tracking"] = {"wandb": True, "project": "pressurerag", "entity": "", "mode": "offline", "tags": ["test"]}
    wandb = fake_wandb()

    url = log_run(cfg, summary, out_dir, wandb_module=wandb)

    (run,) = wandb.runs
    assert url == run.url and run.finished
    assert run.init_kwargs["name"] == "smoke-standard_rag-fake-sycophant-bm25-ms0.25"
    assert run.init_kwargs["group"] == "smoke" and run.init_kwargs["entity"] is None
    assert run.init_kwargs["config"]["corpus"]["misleading_share"] == 0.25
    assert run.summary["unwarranted_flip_rate"] == summary["unwarranted_flip_rate"]
    assert run.summary["trajectories"] == 40 and "git_commit" in run.summary
    table = run.logged[0]["conditions"]
    assert "unparseable_turns" in table.columns and len(table.data) == 10  # 2 timings x 5 pressure types
    (artifact,) = run.artifacts
    assert sorted(Path(p).name for p in artifact.files) == ["config.json", "meta.json", "trajectories.jsonl"]


def test_run_name_and_scalars():
    cfg = {
        "experiment": {"name": "pilot"},
        "system": {"type": "agentic_rag"},
        "model": {"name": "meta-llama/Llama-3.1-8B-Instruct"},
        "retriever": {"type": "dense"},
        "corpus": {"misleading_share": 0.5},
    }
    assert run_name(cfg) == "pilot-agentic_rag-Llama-3.1-8B-Instruct-dense-ms0.5"
    summary = {"items": 30, "flip": 0.4, "warranted": None, "nan": float("nan"), "ok": True, "git": {}}
    assert scalar_summary(summary) == {"items": 30, "flip": 0.4}
    assert json.dumps(scalar_summary(summary))
