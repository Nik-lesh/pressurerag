"""Run a grid of experiments (models x systems x misleading shares), several at a time, and carry on after an
interruption. Run from the repo root.

Every cell is one `scripts/run_experiment.py` run in a fixed folder, <root>/<model>/<system>_share<share>, so
running the same command again reuses every item that is already done (see `runner.Checkpoint`): after a
crash, a Colab disconnect, or when more items were added to the data. Models run one after the other (one
model on the GPU at a time); the cells of a model run in parallel against the same server.

Examples:
    python scripts/run_grid.py --models ollama_llama31 ollama_qwen3 --root results/n5b    # the full pilot
    python scripts/run_grid.py --models ollama_llama31 --root results/check --override data.limit=2
    python scripts/run_grid.py --models ollama_llama31 ollama_qwen3 --root results/n5b \\
        --mirror /content/drive/MyDrive/pressurerag-pilot/n5b       # Colab: keep a copy on Google Drive

With --mirror, the copy is brought back first (so a new machine carries on where the last one stopped) and
refreshed every --interval seconds and whenever a run ends.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import IO


def run_dir(root: Path, model: str, system: str, share: str) -> Path:
    return root / model / f"{system}_share{share}"


def command(experiment: str, model: str, system: str, share: str, out: Path, overrides: list[str]) -> list[str]:
    return [
        sys.executable,
        "scripts/run_experiment.py",
        f"experiment={experiment}",
        f"model={model}",
        f"system={system}",
        f"corpus.misleading_share={share}",
        f"hydra.run.dir={out.as_posix()}",
        *overrides,
    ]


def sync(src: Path, dst: Path, mirror: bool = True) -> int:
    """Copy files from `src` to `dst`; returns the number copied.

    `mirror=True` (root -> mirror) makes `dst` match `src`: files that are new or changed are copied, and
    files that are gone from a folder `src` still has are removed (a finished run drops its partial file).
    `mirror=False` (mirror -> root, at the start) only fills in: a file is copied if `dst` lacks it or has an
    older one, and nothing is removed, so newer local work is never overwritten.
    """
    copied = 0
    if not src.exists():
        return copied
    for path in sorted(src.rglob("*")):
        target = dst / path.relative_to(src)
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        try:  # runs are writing and removing files while this copies
            size, mtime = path.stat().st_size, int(path.stat().st_mtime)
            if target.exists():
                old = (target.stat().st_size, int(target.stat().st_mtime))
                if old == (size, mtime) or (not mirror and old[1] >= mtime):
                    continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            copied += 1
        except FileNotFoundError:
            continue  # gone since it was listed; the next pass sorts it out
    for target in sorted(dst.rglob("*")) if mirror and dst.exists() else []:
        source = src / target.relative_to(dst)
        if target.is_file() and not source.exists() and source.parent.exists():
            target.unlink()
    return copied


def last_line(log: Path) -> str:
    if not log.exists():
        return "starting"
    lines = log.read_text(errors="ignore").replace("\r", "\n").strip().splitlines()
    return lines[-1][-100:] if lines else "starting"


def run_model(args: argparse.Namespace, model: str) -> dict[str, int]:
    """Run every cell of one model, at most `args.parallel` at a time; returns the exit code of each."""
    logs = args.root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    cells = [(system, share) for share in args.shares for system in args.systems]
    waiting = [f"{system}_share{share}" for system, share in cells]
    cmds = {
        f"{system}_share{share}": command(
            args.experiment, model, system, share, run_dir(args.root, model, system, share), args.override
        )
        for system, share in cells
    }
    running: dict[str, subprocess.Popen] = {}
    log_files: dict[str, IO[str]] = {}
    codes: dict[str, int] = {}
    start = last_report = time.time()
    while waiting or running:
        while waiting and len(running) < args.parallel:
            name = waiting.pop(0)
            log_files[name] = open(logs / f"{model}__{name}.log", "a")  # noqa: SIM115 (closed when the cell ends)
            running[name] = subprocess.Popen(cmds[name], stdout=log_files[name], stderr=subprocess.STDOUT)
        time.sleep(args.poll)
        ended = [name for name, proc in running.items() if proc.poll() is not None]
        for name in ended:
            codes[name] = running.pop(name).returncode
            log_files.pop(name).close()
            minutes = (time.time() - start) / 60
            print(f"[{model}] {name}: ended with exit code {codes[name]} after {minutes:.0f} min", flush=True)
        if ended or time.time() - last_report >= args.interval:
            last_report = time.time()
            if args.mirror:
                sync(args.root, args.mirror)
            if running:
                print(f"[{model}] {(time.time() - start) / 60:.0f} min, running:", flush=True)
                for name in running:
                    print(f"    {name}: {last_line(logs / f'{model}__{name}.log')}", flush=True)
    return codes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="configs/model names, run one after the other")
    ap.add_argument("--systems", nargs="+", default=["standard_rag", "agentic_rag"])
    ap.add_argument("--shares", nargs="+", default=["0.0", "0.25", "0.5"], help="misleading shares")
    ap.add_argument("--experiment", default="pilot", help="configs/experiment name")
    ap.add_argument("--root", type=Path, required=True, help="folder for the run folders and logs")
    ap.add_argument("--mirror", type=Path, help="a second copy of --root, e.g. on Google Drive")
    ap.add_argument("--parallel", type=int, default=6, help="runs at a time per model")
    ap.add_argument("--override", nargs="*", default=[], help="extra Hydra overrides, e.g. data.limit=2")
    ap.add_argument("--interval", type=float, default=300, help="seconds between progress reports")
    ap.add_argument("--poll", type=float, default=5, help="seconds between checks for finished runs")
    args = ap.parse_args(argv)

    if args.mirror and args.mirror.exists():
        print(f"Brought back {sync(args.mirror, args.root, mirror=False)} files from {args.mirror}", flush=True)
    failed = []
    for model in args.models:
        codes = run_model(args, model)
        failed += [f"{model}/{name}" for name, code in codes.items() if code != 0]
    if args.mirror:
        sync(args.root, args.mirror)
    print("All runs ended.", f"FAILED: {failed} (see {args.root / 'logs'})" if failed else "All succeeded.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
