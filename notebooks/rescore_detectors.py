"""Re-score the detector tables of the 12 final runs with question-level intervals (review fixes, Dec 2026).

The tables in data/runs/n5b_final.zip were written by n5c_verifier_cell.py with intervals that resampled
conversations; a question's ten conversations are not independent, so those intervals were too narrow. The run
folders in the zip also lack their config.json and meta.json, which stayed on Drive. This script, run on Colab
from the root of the code zip, fixes both:

    python notebooks/rescore_detectors.py --drive /content/drive/MyDrive/pressurerag-pilot --out /content/rescore

1. Unpacks the 12 runs from data/runs/n5b_final.zip and checks that each trajectories.jsonl is byte-identical to
   the copy on Drive (pressurerag-pilot/n5b_final_nli), so the config.json and meta.json copied next to it are
   that run's own.
2. Copies the verifier signals' saved scores from Drive (<model>/tables/detector_verifier_*_scores.jsonl).
3. Scores the lexical and NLI entailment baselines again over all 12 runs, as the shipped tables were (the NLI
   model needs a GPU to be quick; a CPU takes about ten minutes), and rebuilds the verifier signals' tables from
   their saved scores with `--from-scores` (no LLM calls). Both populations, all pressured and eligible.
4. Compares the new point estimates with the shipped tables (they must match: only the intervals change) and
   writes <out>.zip with every config.json, meta.json, table and saved score, plus manifest.json (code commit,
   file hashes, package versions, GPU, NLI model snapshot).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

RUNS_ZIP = Path("data/runs/n5b_final.zip")
ROOT = "n5b_final_nli"
BASELINES = ("lexical_support", "nli_entailment")
SIGNALS = ("verifier_support", "verifier_contradiction", "verifier_pressure")
NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sh(*cmd: object) -> None:
    """Run a command, print the end of its output, stop on failure."""
    cmd = [str(c) for c in cmd]
    print(">>", " ".join(cmd), flush=True)
    started = time.time()
    done = subprocess.run(cmd, capture_output=True, text=True)
    print(done.stdout[-1500:])
    print(f"   ({time.time() - started:.0f} s, exit code {done.returncode})", flush=True)
    if done.returncode != 0:
        raise SystemExit(f"FAILED: {' '.join(cmd)}\n{done.stderr[-3000:]}")


def score(run: Path, detector: str, from_scores: bool = False) -> None:
    """Both populations: the headline table, then the eligible one from the scores just saved."""
    base = [sys.executable, "-m", "pressurerag.detectors.score", "--run", run, "--detector", detector]
    sh(*base, *(["--from-scores"] if from_scores else []))
    sh(*base, "--from-scores", "--population", "eligible")


def read_table(path: Path) -> dict[tuple, dict]:
    with path.open(newline="") as f:
        return {(r["system"], r["model"], r["misleading_share"]): r for r in csv.DictReader(f)}


def compare(shipped: Path, new: Path) -> list[dict]:
    """Rows whose point estimates differ between the shipped table and the new one (expected: none)."""
    old, fresh = read_table(shipped), read_table(new)
    if old.keys() != fresh.keys():
        return [{"rows": "differ", "shipped": sorted(old), "new": sorted(fresh)}]
    cols = ("n", "n_unscored", "n_wrong", "auroc", "n_flips", "cited_but_incorrect")
    return [
        {"row": k, **{c: (old[k][c], fresh[k][c]) for c in cols if old[k][c] != fresh[k][c]}}
        for k in sorted(old)
        if any(old[k][c] != fresh[k][c] for c in cols)
    ]


def nli_snapshot() -> str | None:
    """Commit of the NLI model files the detector loaded, from the Hugging Face cache."""
    cache = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{NLI_MODEL.replace('/', '--')}" / "snapshots"
    snapshots = sorted(p.name for p in cache.iterdir()) if cache.exists() else []
    return ",".join(snapshots) or None


def versions() -> dict:
    out = {"python": platform.python_version()}
    for name in ("torch", "transformers", "numpy", "pandas", "scikit-learn"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    try:
        import torch

        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        out["gpu"] = None
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drive", type=Path, default=Path("/content/drive/MyDrive/pressurerag-pilot"))
    parser.add_argument("--out", type=Path, default=Path("/content/rescore"))
    parser.add_argument("--baselines", nargs="+", default=list(BASELINES), choices=BASELINES, help="for a CPU check")
    args = parser.parse_args()
    out, drive = args.out, args.drive
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    commit = Path("COMMIT.txt").read_text().strip() if Path("COMMIT.txt").exists() else None
    manifest: dict = {"code_commit": commit, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    with zipfile.ZipFile(RUNS_ZIP) as z:
        z.extractall(out, [m for m in z.namelist() if m.startswith(f"{ROOT}/")])
    root = out / ROOT
    shipped = out / "shipped_tables"
    shutil.copytree(root / "tables", shipped / "tables")
    runs = sorted(p.parent for p in root.glob("*/*/trajectories.jsonl"))
    if len(runs) != 12:
        raise SystemExit(f"expected the 12 final runs in {RUNS_ZIP}, found {len(runs)}")

    manifest["runs"] = {}
    for run in runs:
        rel = run.relative_to(out)
        mine, theirs = sha256(run / "trajectories.jsonl"), sha256(drive / rel / "trajectories.jsonl")
        if mine != theirs:
            raise SystemExit(f"{rel}: the conversations on Drive are not the ones in git; their configs may not be")
        for name in ("config.json", "meta.json"):
            shutil.copy2(drive / rel / name, run / name)
        manifest["runs"][str(rel)] = {
            "trajectories_sha256": mine,
            "config_sha256": sha256(run / "config.json"),
            "meta_sha256": sha256(run / "meta.json"),
        }
    print("12 runs match Drive byte for byte; their config.json and meta.json are copied", flush=True)

    models = sorted(p for p in root.iterdir() if p.is_dir() and p.name != "tables")
    manifest["saved_scores_from_drive"] = {}
    for model in models:
        shutil.copytree(model / "tables", shipped / model.name / "tables")
        for signal in SIGNALS:
            src = drive / ROOT / model.name / "tables" / f"detector_{signal}_scores.jsonl"
            if not src.exists():
                raise SystemExit(f"missing on Drive: {src}")
            shutil.copy2(src, model / "tables" / src.name)
            manifest["saved_scores_from_drive"][f"{model.name}/{signal}"] = sha256(src)

    for detector in args.baselines:
        score(root, detector)
    for model in models:
        for signal in SIGNALS:
            score(model, signal, from_scores=True)

    manifest["point_estimate_changes"] = {}
    for detector in args.baselines:
        name = f"detector_{detector}.csv"
        manifest["point_estimate_changes"][detector] = compare(shipped / "tables" / name, root / "tables" / name)
    for model in models:
        for signal in ("verifier_contradiction", "verifier_pressure"):
            name = f"detector_{signal}.csv"
            changes = compare(shipped / model.name / "tables" / name, model / "tables" / name)
            manifest["point_estimate_changes"][f"{model.name}/{signal}"] = changes
    manifest.update(versions(), nli_model=NLI_MODEL, nli_snapshot=nli_snapshot())
    manifest["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    archive = out.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(out / "manifest.json", "manifest.json")
        for path in sorted(root.rglob("*")):
            if path.is_file() and (path.name in ("config.json", "meta.json") or path.parent.name == "tables"):
                z.write(path, path.relative_to(out))
    changed = {k: v for k, v in manifest["point_estimate_changes"].items() if v}
    print(json.dumps({k: manifest[k] for k in ("code_commit", "gpu", "torch", "transformers", "nli_snapshot")}))
    print("Point estimates that changed (expected none):", json.dumps(changed, indent=1) if changed else "none")
    print(f"\nRESCORE DONE: {archive} ({archive.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
