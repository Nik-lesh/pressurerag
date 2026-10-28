"""Run one experiment (or a sweep) from the Hydra configs in configs/. Run from the repo root.

Examples:
    python scripts/run_experiment.py                                  # smoke test on toy data
    python scripts/run_experiment.py experiment=pilot system=agentic_rag
    python scripts/run_experiment.py experiment=pilot model=qwen3_8b corpus.misleading_share=0.5
    python scripts/run_experiment.py -m experiment=pilot system=standard_rag,agentic_rag \
        corpus.misleading_share=0,0.25,0.5                            # sweep (one run folder per cell)
    python scripts/run_experiment.py experiment=pilot tracking.wandb=true  # also log to Weights & Biases
"""

from __future__ import annotations

import json
from pathlib import Path

import hydra
from dotenv import load_dotenv
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from pressurerag.runner import run_experiment
from pressurerag.utils.tracking import log_run


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    load_dotenv()
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    config = OmegaConf.to_container(cfg, resolve=True)
    summary = run_experiment(config, out_dir)
    url = log_run(config, summary, out_dir)
    if url:
        summary["wandb_url"] = url
        (out_dir / "meta.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
