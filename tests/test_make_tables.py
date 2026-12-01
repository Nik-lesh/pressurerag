"""make tables on runs without a document pool, such as the deployed-assistant audit (AN3, #29)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from pressurerag.runner import run_experiment

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("drop", ["documents", "data"])
def test_make_tables_without_documents(smoke_cfg, tmp_path, drop):
    run = tmp_path / "audit"
    run_experiment(smoke_cfg, run)
    config_file = run / "config.json"
    assert config_file.exists()
    config = json.loads(config_file.read_text())
    if drop == "data":
        config.pop("data")
    else:
        config["data"].pop("documents")
    config_file.write_text(json.dumps(config))
    cmd = [sys.executable, str(ROOT / "scripts" / "make_tables.py"), "--run", str(run), "--no-stats"]
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stderr
    assert (run / "tables" / "summary.csv").exists()
