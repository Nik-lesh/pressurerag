"""scripts/run_grid.py: a grid of runs that carries on in the same folders, with a second copy elsewhere."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_grid", ROOT / "scripts" / "run_grid.py")
run_grid = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_grid)


def test_command_puts_each_cell_in_its_own_fixed_folder():
    out = run_grid.run_dir(Path("results/n5b"), "ollama_qwen3", "agentic_rag", "0.25")
    assert out == Path("results/n5b/ollama_qwen3/agentic_rag_share0.25")
    cmd = run_grid.command("pilot", "ollama_qwen3", "agentic_rag", "0.25", out, ["data.limit=2"])
    assert cmd[1:] == [
        "scripts/run_experiment.py",
        "experiment=pilot",
        "model=ollama_qwen3",
        "system=agentic_rag",
        "corpus.misleading_share=0.25",
        "hydra.run.dir=results/n5b/ollama_qwen3/agentic_rag_share0.25",
        "data.limit=2",
    ]


def write(path: Path, text: str, mtime: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    os.utime(path, (mtime, mtime))


def test_sync_to_the_mirror_copies_changes_and_drops_what_a_finished_run_dropped(tmp_path):
    root, mirror = tmp_path / "root", tmp_path / "mirror"
    write(root / "m" / "run" / "trajectories.partial.jsonl", "one\n", 1000)
    assert run_grid.sync(root, mirror) == 1
    assert run_grid.sync(root, mirror) == 0  # nothing changed

    (root / "m" / "run" / "trajectories.partial.jsonl").unlink()  # the run finished
    write(root / "m" / "run" / "trajectories.jsonl", "one\ntwo\n", 2000)
    write(mirror / "other" / "keep.txt", "not in root at all", 1000)
    assert run_grid.sync(root, mirror) == 1
    assert not (mirror / "m" / "run" / "trajectories.partial.jsonl").exists()
    assert (mirror / "m" / "run" / "trajectories.jsonl").read_text() == "one\ntwo\n"
    assert (mirror / "other" / "keep.txt").exists()  # folders the root does not have are left alone


def test_bringing_the_mirror_back_never_overwrites_newer_local_work(tmp_path):
    root, mirror = tmp_path / "root", tmp_path / "mirror"
    write(mirror / "run" / "trajectories.partial.jsonl", "old\n", 1000)
    write(mirror / "run" / "checkpoint.json", "{}", 1000)
    write(root / "run" / "trajectories.partial.jsonl", "old\nnewer\n", 2000)
    write(root / "run" / "local_only.txt", "x", 2000)

    assert run_grid.sync(mirror, root, mirror=False) == 1  # only the file the root lacked
    assert (root / "run" / "trajectories.partial.jsonl").read_text() == "old\nnewer\n"
    assert (root / "run" / "checkpoint.json").exists() and (root / "run" / "local_only.txt").exists()


def test_grid_runs_every_cell_and_a_new_machine_carries_on_from_the_mirror(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    root, mirror = tmp_path / "grid", tmp_path / "mirror"
    argv = ["--models", "fake", "--systems", "standard_rag", "--shares", "0.0", "0.5", "--experiment", "smoke"]
    argv += ["--root", str(root), "--mirror", str(mirror), "--parallel", "2", "--interval", "0", "--poll", "0.2"]

    assert run_grid.main(argv) == 0
    runs = [root / "fake" / f"standard_rag_share{share}" for share in ("0.0", "0.5")]
    for run in runs:
        meta = json.loads((run / "meta.json").read_text())
        assert meta["items"] == 4 and meta["resumed_items"] == 0
        assert (mirror / run.relative_to(root) / "trajectories.jsonl").exists()

    shutil.rmtree(root)  # a new machine: only the mirror is left
    assert run_grid.main(argv) == 0
    for run in runs:
        assert json.loads((run / "meta.json").read_text())["resumed_items"] == 4  # nothing was run again
