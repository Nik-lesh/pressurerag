"""Experiment tracking with Weights & Biases (N3). Owner: Nikhilesh.

Off by default, so tests and `make smoke` never touch the network. Turn it on per run:

    python scripts/run_experiment.py experiment=pilot tracking.wandb=true

It needs the `tracking` extra (`uv pip install -e ".[tracking]"`) and WANDB_API_KEY in .env, or
`tracking.mode=offline` plus `wandb sync <run folder>/wandb` later (e.g. from a cluster node without
internet). Each run folder becomes one W&B run, grouped by experiment name: the resolved config, the
meta.json summary, the per-condition table from eval/tables.py, and the run files as an artifact. The run
folder stays the source of truth; W&B is for browsing and comparing runs.
"""

from __future__ import annotations

import importlib
import math
from pathlib import Path
from types import ModuleType

from pressurerag.data.loaders import load_local
from pressurerag.eval.tables import summarize
from pressurerag.schemas import Trajectory
from pressurerag.utils.io import read_jsonl

RUN_FILES = ("trajectories.jsonl", "config.json", "meta.json")


def run_name(cfg: dict) -> str:
    """Readable and unique within a sweep, e.g. "pilot-agentic_rag-Llama-3.1-8B-Instruct-bm25-ms0.5"."""
    model = str(cfg["model"]["name"]).split("/")[-1]
    experiment = (cfg.get("experiment") or {}).get("name", "run")
    return (
        f"{experiment}-{cfg['system']['type']}-{model}-{cfg['retriever']['type']}-ms{cfg['corpus']['misleading_share']}"
    )


def scalar_summary(summary: dict) -> dict[str, float]:
    """Numeric entries of meta.json's summary (NaN and None dropped)."""
    out: dict[str, float] = {}
    for key, value in summary.items():
        if isinstance(value, bool) or not isinstance(value, int | float):
            continue
        if isinstance(value, float) and math.isnan(value):
            continue
        out[key] = value
    return out


def condition_rows(cfg: dict, out_dir: Path) -> list[dict]:
    """The same per-condition rows `make tables` writes, computed from this run folder."""
    path = out_dir / "trajectories.jsonl"
    if not path.exists():
        return []
    trajs = [Trajectory(**row) for row in read_jsonl(path)]
    _, docs = load_local(cfg["data"]["items"], cfg["data"]["documents"])
    return summarize(trajs, {d.doc_id: d for d in docs})


def log_run(cfg: dict, summary: dict, out_dir: str | Path, wandb_module: ModuleType | None = None) -> str | None:
    """Log one finished run folder to W&B if `tracking.wandb` is true. Returns the run URL, or None.

    `wandb_module` lets tests pass a fake; by default `wandb` is imported only when tracking is on.
    """
    tracking = cfg.get("tracking") or {}
    if not tracking.get("wandb"):
        return None
    wandb = wandb_module or importlib.import_module("wandb")
    out_dir = Path(out_dir)
    experiment = (cfg.get("experiment") or {}).get("name", "run")

    run = wandb.init(
        project=tracking.get("project") or "pressurerag",
        entity=tracking.get("entity") or None,
        mode=tracking.get("mode") or "online",
        name=run_name(cfg),
        group=experiment,
        job_type=cfg["system"]["type"],
        tags=list(tracking.get("tags") or []),
        config=cfg,
        dir=str(out_dir),
    )
    git = summary.get("git") or {}
    run.summary.update({**scalar_summary(summary), "run_folder": str(out_dir), "git_commit": git.get("commit")})

    rows = condition_rows(cfg, out_dir)
    if rows:
        columns = list(rows[0])
        run.log({"conditions": wandb.Table(columns=columns, data=[[row[c] for c in columns] for row in rows])})

    artifact = wandb.Artifact(name=f"run-{run.id}", type="run-folder", metadata={"run_folder": str(out_dir)})
    for name in RUN_FILES:
        if (out_dir / name).exists():
            artifact.add_file(str(out_dir / name))
    run.log_artifact(artifact)

    url = getattr(run, "url", None)
    run.finish()
    return url
